"""LLaMA: Open and Efficient Foundation Language Models (Touvron et al., 2023).

Papers:
  - LLaMA:   https://arxiv.org/abs/2302.13971
  - LLaMA 2: https://arxiv.org/abs/2307.09288 (adds grouped-query attention)
  - RoPE:    https://arxiv.org/abs/2104.09864 (Su et al., 2021)
  - GQA:     https://arxiv.org/abs/2305.13245 (Ainslie et al., 2023)

The four architectural changes vs. GPT-2, all implemented here:
  1. RMSNorm instead of LayerNorm (no mean subtraction, no bias) — cheaper,
     equally effective (Zhang & Sennrich, 2019).
  2. Rotary position embeddings (RoPE): positions enter by ROTATING q and k
     in 2D sub-planes, so attention scores depend only on relative offsets.
     No positional embedding table at all.
  3. SwiGLU feed-forward: FFN(x) = W2(silu(W1 x) * W3 x) — a gated unit
     (Shazeer, 2020) instead of the ReLU/GELU MLP.
  4. Grouped-query attention: n_kv_heads < n_heads; several query heads share
     one K/V head, shrinking the KV cache with little quality loss.
  Plus: no biases anywhere, and weight tying is NOT used (per the paper).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LlamaConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 8
    n_kv_head: int = 2       # GQA: 8 query heads share 2 KV heads (4x smaller cache)
    n_embd: int = 128
    ffn_mult: float = 2.6667  # hidden = mult * n_embd, as in the paper's 2/3*4d


class RMSNorm(nn.Module):
    """x * rsqrt(mean(x^2) + eps) * g  — no mean subtraction, no bias."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope(head_dim, max_len, base=10000.0, device=None):
    """Returns (cos, sin) of shape (max_len, head_dim/2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)           # (max_len, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of channels by position-dependent angles.

    x: (B, heads, T, head_dim); cos/sin: (T, head_dim/2).
    """
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # GQA: each KV head serves n_head/n_kv_head query heads.
        repeat = self.n_head // self.n_kv_head
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        mask = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """FFN(x) = W2( silu(W1 x) * W3 x )   (Shazeer 2020, "GLU Variants")."""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # up
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.n_embd)
        self.ffn = SwiGLU(config.n_embd, int(config.ffn_mult * config.n_embd))

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.ffn(self.ffn_norm(x))


class Llama(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList(LlamaBlock(config) for _ in range(config.n_layer))
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        head_dim = config.n_embd // config.n_head
        cos, sin = precompute_rope(head_dim, config.block_size)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, idx, targets=None):
        t = idx.size(1)
        cos, sin = self.rope_cos[:t], self.rope_sin[:t]
        x = self.token_embedding(idx)           # note: no position table — RoPE only
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.block_size:])
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                cutoff = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            next_token = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
