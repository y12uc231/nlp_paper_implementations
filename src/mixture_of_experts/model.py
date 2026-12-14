"""Sparse Mixture-of-Experts transformer.

Papers:
  - Switch Transformer (Fedus, Zoph & Shazeer, 2021): https://arxiv.org/abs/2101.03961
  - Mixtral of Experts (Jiang et al., 2024):          https://arxiv.org/abs/2401.04088
  (lineage: Outrageously Large Neural Networks, Shazeer et al., 2017)

The idea: replace the transformer block's dense feed-forward with E expert
FFNs and a router. Each token is processed by only the top-k experts
(k=1 in Switch, k=2 in Mixtral), so parameter count grows ~E-fold while
per-token compute stays ~constant.

    router logits:  r = W_g x                 (B*T, E)
    gates:          softmax over the top-k entries, zeros elsewhere
    output:         sum_e gate_e * FFN_e(x)

Load-balancing auxiliary loss (Switch eq. 4): with f_e the fraction of tokens
whose top choice is expert e, and P_e the mean router probability for e,
    L_aux = E * sum_e f_e * P_e
is minimized when routing is uniform; it keeps experts from collapsing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertFFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)


class MoELayer(nn.Module):
    def __init__(self, dim, hidden, num_experts=4, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList(ExpertFFN(dim, hidden) for _ in range(num_experts))
        # Filled in on every forward; summed into the training loss by the caller.
        self.aux_loss = torch.tensor(0.0)
        self.last_expert_counts = None

    def forward(self, x):
        b, t, d = x.shape
        tokens = x.reshape(-1, d)                        # (N, D), N = B*T
        logits = self.router(tokens)                     # (N, E)
        probs = F.softmax(logits, dim=-1)
        top_probs, top_idx = probs.topk(self.top_k, dim=-1)
        gates = top_probs / top_probs.sum(dim=-1, keepdim=True)  # renormalize

        out = torch.zeros_like(tokens)
        for e in range(self.num_experts):
            # Which (token, slot) pairs routed to expert e?
            token_mask, slot = (top_idx == e).nonzero(as_tuple=True)
            if token_mask.numel() == 0:
                continue
            expert_out = self.experts[e](tokens[token_mask])
            out.index_add_(0, token_mask,
                           expert_out * gates[token_mask, slot].unsqueeze(1))

        # Switch load-balancing loss: E * sum_e f_e * P_e.
        top1 = probs.argmax(dim=-1)
        f = torch.bincount(top1, minlength=self.num_experts).float() / tokens.size(0)
        p = probs.mean(dim=0)
        self.aux_loss = self.num_experts * (f * p).sum()
        self.last_expert_counts = torch.bincount(top_idx.flatten(),
                                                 minlength=self.num_experts)
        return out.view(b, t, d)


class MoEBlock(nn.Module):
    """Pre-LN transformer block with the dense FFN swapped for an MoE layer."""

    def __init__(self, dim, n_head, hidden, num_experts, top_k, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_head, dropout=dropout,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.moe = MoELayer(dim, hidden, num_experts, top_k)

    def forward(self, x):
        h = self.ln1(x)
        causal = nn.Transformer.generate_square_subsequent_mask(x.size(1), x.device)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + attn_out
        return x + self.moe(self.ln2(x))


class MoELM(nn.Module):
    def __init__(self, vocab_size, block_size=64, n_layer=2, n_head=4, dim=128,
                 num_experts=4, top_k=2, aux_weight=0.01):
        super().__init__()
        self.block_size = block_size
        self.aux_weight = aux_weight
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.position_embedding = nn.Embedding(block_size, dim)
        self.blocks = nn.ModuleList(
            MoEBlock(dim, n_head, 4 * dim, num_experts, top_k) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        t = idx.size(1)
        pos = torch.arange(t, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                      targets.reshape(-1))
            aux = sum(block.moe.aux_loss for block in self.blocks)
            loss = lm_loss + self.aux_weight * aux
        return logits, loss

    def expert_counts(self):
        return [block.moe.last_expert_counts for block in self.blocks]
