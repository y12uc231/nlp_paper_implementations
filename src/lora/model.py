"""LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021).

Paper: https://arxiv.org/abs/2106.09685

Fine-tuning updates a weight matrix W by some delta. LoRA's hypothesis: that
delta has low intrinsic rank, so parameterize it as B @ A with A: (r, in),
B: (out, r), r << min(in, out):

    h = W x + (alpha / r) * B A x,    W frozen, only A and B trained.

A is init'd Gaussian, B zero — so training starts EXACTLY at the pretrained
model. After training, B A can be merged into W for zero inference overhead.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear, freezing it and adding a low-rank update."""

    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x):
        out = self.base(x)
        if not self.merged:
            out = out + self.dropout(x) @ (self.lora_b @ self.lora_a).T * self.scaling
        return out

    @torch.no_grad()
    def merge(self):
        """Fold B A into the frozen weight (inference-time: zero extra cost)."""
        if not self.merged:
            self.base.weight += (self.lora_b @ self.lora_a) * self.scaling
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= (self.lora_b @ self.lora_a) * self.scaling
            self.merged = False


def apply_lora(model, target_names=("qkv", "proj"), r=8, alpha=16):
    """Replace every nn.Linear whose attribute name is in target_names with a
    LoRALinear wrapper (the paper adapts the attention projections), and
    freeze everything else. Returns the list of LoRALinear modules."""
    for p in model.parameters():
        p.requires_grad = False
    wrapped = []
    for module in model.modules():
        for name, child in module.named_children():
            if isinstance(child, nn.Linear) and name in target_names:
                lora = LoRALinear(child, r=r, alpha=alpha)
                setattr(module, name, lora)
                wrapped.append(lora)
    return wrapped


def trainable_breakdown(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
