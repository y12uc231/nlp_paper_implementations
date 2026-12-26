"""Bidirectional Transformer pretraining and classification (Devlin et al., 2019)."""

import torch
from torch import nn
from torch.nn import functional as F

from ..seq2seq import EncoderLayer
from .data import PAD


def _initialize(module):
    if isinstance(module, (nn.Embedding, nn.Linear)):
        nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


class BertEncoder(nn.Module):
    """Learned word, position and segment embeddings with full self-attention."""

    def __init__(self, vocab_size, d_model, num_heads, num_layers, max_len, dropout):
        super().__init__()
        if num_layers < 1:
            raise ValueError("BERT requires at least one encoder layer")
        self.words = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.positions = nn.Embedding(max_len, d_model)
        self.segments = nn.Embedding(2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, num_heads, 4 * d_model, dropout, activation="gelu")
            for _ in range(num_layers)
        )

    def forward(self, ids, segments=None):
        if ids.size(1) > self.positions.num_embeddings:
            raise ValueError("Sequence exceeds maximum learned position")
        if segments is None:
            segments = torch.zeros_like(ids)
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.words(ids) + self.positions(positions) + self.segments(segments)
        x = self.dropout(self.norm(x))
        valid = ids.ne(PAD)
        # Every query can attend to all non-padding keys in *both* segments.
        for layer in self.layers:
            x = layer(x, valid[:, None, None, :])
        return x.masked_fill(~valid.unsqueeze(-1), 0)


class BERT(nn.Module):
    """Joint masked-language and next-sentence prediction with a tied decoder."""

    def __init__(
        self,
        vocab_size,
        d_model=32,
        num_heads=4,
        num_layers=2,
        max_len=128,
        dropout=0.1,
    ):
        super().__init__()
        self.encoder = BertEncoder(
            vocab_size, d_model, num_heads, num_layers, max_len, dropout
        )
        self.transform = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))
        self.pooler = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh())
        self.nsp = nn.Linear(d_model, 2)
        self.apply(_initialize)
        with torch.no_grad():
            self.encoder.words.weight[PAD].zero_()

    def sentence_embedding(self, ids, segments=None):
        """Final contextual state of [CLS], before the NSP pooler."""
        return self.encoder(ids, segments)[:, 0]

    def forward(self, ids, segments=None):
        """Return raw MLM [batch, length, vocab] and NSP [batch, 2] logits."""
        states = self.encoder(ids, segments)
        mlm = F.linear(
            self.transform(states), self.encoder.words.weight, self.vocab_bias
        )
        nsp = self.nsp(self.pooler(states[:, 0]))
        return mlm, nsp


class BertClassifier(nn.Module):
    """Fine-tune the encoder and pooler of a BERT with a fresh output head."""

    def __init__(self, bert, num_classes, dropout=0.1):
        super().__init__()
        self.encoder = bert.encoder
        self.pooler = bert.pooler
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(self.encoder.words.embedding_dim, num_classes)
        self.output.apply(_initialize)

    def forward(self, ids, segments=None):
        pooled = self.pooler(self.encoder(ids, segments)[:, 0])
        return self.output(self.dropout(pooled))
