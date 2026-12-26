"""Encoder-decoder Transformer from Vaswani et al. (2017), sections 3.1–3.5."""

import math

import torch
from torch import nn

from .common import Seq2Seq, masked_softmax


def sinusoidal_positions(length, d_model):
    positions = torch.arange(length)[:, None]
    frequencies = 10000.0 ** (-torch.arange(0, d_model, 2) / d_model)
    angles = positions * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :d_model]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        if num_heads < 1 or d_model % num_heads:
            raise ValueError("d_model must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x):
        # [batch, time, model] -> [batch, heads, time, head_dim]
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    def forward(self, query, memory, mask):
        """mask is True for visible keys, broadcastable to [B, H, T_query, T_key]."""
        q = self._split(self.query(query))
        k = self._split(self.key(memory))
        v = self._split(self.value(memory))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        heads = self.dropout(masked_softmax(scores, mask)) @ v
        return self.output(heads.transpose(1, 2).flatten(2))


class EncoderLayer(nn.Module):
    """Post-norm encoder block. BERT uses GELU in place of the original ReLU."""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, activation="relu"):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            {"relu": nn.ReLU, "gelu": nn.GELU}[activation](),
            nn.Linear(d_ff, d_model),
        )
        self.attention_norm = nn.LayerNorm(d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.attention_norm(x + self.dropout(self.attention(x, x, mask)))
        return self.output_norm(x + self.dropout(self.feed_forward(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model)
        )
        self.self_norm = nn.LayerNorm(d_model)
        self.cross_norm = nn.LayerNorm(d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, src_mask):
        x = self.self_norm(x + self.dropout(self.self_attention(x, x, tgt_mask)))
        x = self.cross_norm(x + self.dropout(self.cross_attention(x, memory, src_mask)))
        return self.output_norm(x + self.dropout(self.feed_forward(x)))


class Transformer(Seq2Seq):
    """Set share_embeddings=True if source and target use the same token IDs."""

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=32,
        num_heads=4,
        d_ff=128,
        num_layers=2,
        dropout=0.1,
        max_len=512,
        share_embeddings=False,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("At least one encoder and decoder layer is required")
        if share_embeddings and src_vocab_size != tgt_vocab_size:
            raise ValueError("A shared vocabulary requires equal vocabulary sizes")
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embedding = (
            self.src_embedding
            if share_embeddings
            else nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        )
        self.register_buffer("positions", sinusoidal_positions(max_len, d_model))
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.decoder = nn.ModuleList(
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.output = nn.Linear(d_model, tgt_vocab_size, bias=False)
        self.output.weight = self.tgt_embedding.weight
        for param in self.parameters():
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)

    def _embed(self, ids, embedding):
        if ids.size(1) > self.positions.size(0):
            raise ValueError("Sequence longer than max_len")
        tokens = embedding(ids) * math.sqrt(embedding.embedding_dim)
        return self.dropout(tokens + self.positions[: ids.size(1)])

    def encode(self, src):
        src_mask = src[:, None, None, :] != 0
        x = self._embed(src, self.src_embedding)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt_input, state):
        memory, src_mask = state
        length = tgt_input.size(1)
        causal = torch.ones(
            length, length, device=tgt_input.device, dtype=torch.bool
        ).tril()
        tgt_mask = (tgt_input[:, None, None, :] != 0) & causal
        x = self._embed(tgt_input, self.tgt_embedding)
        for layer in self.decoder:
            x = layer(x, memory, tgt_mask, src_mask)
        return self.output(x)

    def decode_step(self, prefix, state):
        # Reuse encoder states and recompute decoder activations for this prefix.
        return self.decode(prefix, state)[:, -1], state

    def forward(self, src, tgt_input):
        return self.decode(tgt_input, self.encode(src))
