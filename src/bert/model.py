"""BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018).

Paper: https://arxiv.org/abs/1810.04805

A scaled-down but structurally faithful BERT:
  - Input embeddings = token + learned position + segment (A/B), then
    LayerNorm + dropout (sec. 3 / fig. 2).
  - A stack of Transformer ENCODER layers (bidirectional self-attention —
    no causal mask; this is the whole point vs. GPT).
  - Pre-training heads:
      * Masked LM: 15% of tokens are chosen; of those 80% -> [MASK],
        10% -> random token, 10% -> unchanged (sec. 3.1, "masking procedure").
        The MLM head shares weights with the token embedding.
      * Next Sentence Prediction: binary classifier on the [CLS] vector
        passed through the tanh pooler.

The encoder layers reuse this repo's Transformer building blocks
(src/transformer/model.py) — BERT *is* that encoder.
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from transformer.model import EncoderLayer


class BertEmbeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=128, num_segments=2,
                 dropout=0.1, pad_idx=0):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.position = nn.Embedding(max_len, d_model)   # learned, not sinusoidal
        self.segment = nn.Embedding(num_segments, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids, segment_ids):
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        x = (self.token(token_ids) + self.position(positions)[None]
             + self.segment(segment_ids))
        return self.dropout(self.norm(x))


class BertModel(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_layers=4, num_heads=4,
                 d_ff=512, max_len=128, dropout=0.1, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embeddings = BertEmbeddings(vocab_size, d_model, max_len,
                                         dropout=dropout, pad_idx=pad_idx)
        self.layers = nn.ModuleList(EncoderLayer(d_model, num_heads, d_ff, dropout)
                                    for _ in range(num_layers))
        self.pooler = nn.Linear(d_model, d_model)

    def forward(self, token_ids, segment_ids):
        """Returns (sequence_output (B,T,D), pooled [CLS] output (B,D))."""
        attn_mask = (token_ids != self.pad_idx)[:, None, None, :]  # bidirectional
        x = self.embeddings(token_ids, segment_ids)
        for layer in self.layers:
            x = layer(x, attn_mask)
        pooled = torch.tanh(self.pooler(x[:, 0]))                  # [CLS]
        return x, pooled


class BertForPreTraining(nn.Module):
    def __init__(self, vocab_size, d_model=128, **kwargs):
        super().__init__()
        self.bert = BertModel(vocab_size, d_model=d_model, **kwargs)
        self.mlm_transform = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                           nn.LayerNorm(d_model))
        self.mlm_decoder = nn.Linear(d_model, vocab_size, bias=False)
        self.mlm_decoder.weight = self.bert.embeddings.token.weight  # weight tying
        self.mlm_bias = nn.Parameter(torch.zeros(vocab_size))
        self.nsp = nn.Linear(d_model, 2)

    def forward(self, token_ids, segment_ids):
        sequence, pooled = self.bert(token_ids, segment_ids)
        mlm_logits = self.mlm_decoder(self.mlm_transform(sequence)) + self.mlm_bias
        return mlm_logits, self.nsp(pooled)


def mask_tokens(token_ids, vocab_size, mask_idx, special_ids, generator=None,
                mlm_prob=0.15):
    """BERT masking (sec. 3.1). Returns (masked input, labels with -100 = ignore)."""
    labels = token_ids.clone()
    masked = token_ids.clone()
    special = torch.zeros_like(token_ids, dtype=torch.bool)
    for s in special_ids:
        special |= token_ids == s
    probs = torch.rand(token_ids.shape, generator=generator, device=token_ids.device)
    chosen = (probs < mlm_prob) & ~special
    labels[~chosen] = -100

    decide = torch.rand(token_ids.shape, generator=generator, device=token_ids.device)
    to_mask = chosen & (decide < 0.8)                       # 80% -> [MASK]
    to_random = chosen & (decide >= 0.8) & (decide < 0.9)   # 10% -> random token
    masked[to_mask] = mask_idx                              # 10% -> unchanged
    if to_random.any():
        random_tokens = torch.randint(len(special_ids), vocab_size,
                                      token_ids.shape, generator=generator,
                                      device=token_ids.device)
        masked[to_random] = random_tokens[to_random]
    return masked, labels
