"""Attention Is All You Need (Vaswani et al., 2017).

Paper: https://arxiv.org/abs/1706.03762

A from-scratch encoder-decoder Transformer, following the paper:
  - Scaled dot-product attention: softmax(Q K^T / sqrt(d_k)) V
  - Multi-head attention with learned projections per head.
  - Sinusoidal positional encodings added to scaled embeddings.
  - Position-wise feed-forward (two linear layers, ReLU).
  - Residual connections + LayerNorm (post-LN, as in the original paper).
  - Decoder uses causal self-attention plus cross-attention to the encoder.
  - Embedding weights shared with the output projection (sec. 3.4).

train.py adds the label smoothing (0.1) and the Noam warmup schedule from
sec. 5.3/5.4.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None):
    """q,k,v: (B, heads, T, d_k). mask: broadcastable to (B, heads, Tq, Tk); True = keep."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return attn @ v, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x):
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        out = out.transpose(1, 2).contiguous().view(query.size(0), query.size(1), -1)
        return self.dropout(self.w_o(out))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model),
                                 nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.self_attn(x, x, x, src_mask))
        return self.norm2(x + self.ff(x))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, memory, tgt_mask, src_mask):
        x = self.norm1(x + self.self_attn(x, x, x, tgt_mask))
        x = self.norm2(x + self.cross_attn(x, memory, memory, src_mask))
        return self.norm3(x + self.ff(x))


def make_causal_mask(size, device):
    """(1, 1, T, T) lower-triangular True mask."""
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))[None, None]


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=128, num_heads=4,
                 num_layers=2, d_ff=512, dropout=0.1, pad_idx=0, max_len=512):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        # Init embeddings with std d_model^-0.5 (as in tensor2tensor): after the
        # * sqrt(d_model) scaling they are ~unit-scale, matching the positional
        # encodings. PyTorch's default N(0,1) would drown the position signal.
        for emb in (self.src_embedding, self.tgt_embedding):
            nn.init.normal_(emb.weight, mean=0.0, std=d_model ** -0.5)
            emb.weight.data[pad_idx].zero_()
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.encoder = nn.ModuleList(EncoderLayer(d_model, num_heads, d_ff, dropout)
                                     for _ in range(num_layers))
        self.decoder = nn.ModuleList(DecoderLayer(d_model, num_heads, d_ff, dropout)
                                     for _ in range(num_layers))
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self.generator.weight = self.tgt_embedding.weight  # weight tying (sec. 3.4)

    def encode(self, src):
        src_mask = (src != self.pad_idx)[:, None, None, :]      # (B,1,1,Tx)
        x = self.pos_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt_in, memory, src_mask):
        tgt_mask = make_causal_mask(tgt_in.size(1), tgt_in.device) \
            & (tgt_in != self.pad_idx)[:, None, None, :]
        x = self.pos_encoding(self.tgt_embedding(tgt_in) * math.sqrt(self.d_model))
        for layer in self.decoder:
            x = layer(x, memory, tgt_mask, src_mask)
        return self.generator(x)

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_idx, eos_idx, max_len=30):
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
        for _ in range(max_len):
            logits = self.decode(ys, memory, src_mask)
            next_token = logits[:, -1].argmax(1, keepdim=True)
            ys = torch.cat([ys, next_token], dim=1)
            if (next_token == eos_idx).all():
                break
        return ys[:, 1:]
