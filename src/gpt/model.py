"""GPT: decoder-only Transformer language model.

Papers:
  - Improving Language Understanding by Generative Pre-Training (Radford et al., 2018)
  - Language Models are Unsupervised Multitask Learners (GPT-2, Radford et al., 2019)
    https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

GPT-2 style details implemented here:
  - Pre-LayerNorm blocks (LN before attention/MLP, residual outside) — this is
    the GPT-2 change that makes deep stacks train without warmup tricks.
  - Learned positional embeddings.
  - Causal self-attention only (no encoder, no cross-attention).
  - Weight tying between token embedding and output head.
  - KV cache for O(T) incremental generation instead of O(T^2) re-encoding.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256      # max context length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, kv_cache=None):
        """x: (B, T, C). kv_cache: optional (k, v) from previous steps.

        Returns (output, new_kv_cache)."""
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=2)
        shape = (b, t, self.n_head, self.head_dim)
        q = q.view(shape).transpose(1, 2)      # (B, h, T, d)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        # Causal mask only needed when attending within the new chunk; with a
        # cache of length P, new position i may see all P + i past keys.
        past_len = k.size(2) - t
        mask = torch.ones(t, k.size(2), dtype=torch.bool, device=x.device)
        mask = torch.tril(mask, diagonal=past_len)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~mask, float("-inf"))
        att = self.dropout(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out), (k, v)


class Block(nn.Module):
    """Pre-LN transformer block (GPT-2 ordering)."""

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd), nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd), nn.Dropout(config.dropout))

    def forward(self, x, kv_cache=None):
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # weight tying
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, kv_caches=None, past_len=0):
        """idx: (B, T). Returns (logits, loss, new_kv_caches)."""
        b, t = idx.shape
        positions = torch.arange(past_len, past_len + t, device=idx.device)
        x = self.dropout(self.token_embedding(idx) + self.position_embedding(positions))
        new_caches = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, kv_caches[i] if kv_caches is not None else None)
            new_caches.append(cache)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 use_kv_cache=True, generator=None):
        """Autoregressive sampling, with incremental decoding via the KV cache."""
        self.eval()
        kv_caches = None
        input_chunk = idx
        for _ in range(max_new_tokens):
            if not use_kv_cache:
                input_chunk = idx[:, -self.config.block_size:]
                logits, _, _ = self(input_chunk)
            else:
                past_len = 0 if kv_caches is None else kv_caches[0][0].size(2)
                if past_len + input_chunk.size(1) > self.config.block_size:
                    # Context window full: rebuild the cache from the last
                    # block_size-1 tokens (positions restart at 0).
                    kv_caches = None
                    input_chunk = idx[:, -(self.config.block_size - 1):]
                    past_len = 0
                logits, _, kv_caches = self(input_chunk, kv_caches=kv_caches,
                                            past_len=past_len)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                cutoff = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1, generator=generator)
            idx = torch.cat([idx, next_token], dim=1)
            input_chunk = next_token                 # only the new token next time
        return idx
