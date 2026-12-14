"""Character-Aware Neural Language Models (Kim, Jernite, Sontag & Rush, 2015).

Paper: https://arxiv.org/abs/1508.06615

A word-level language model whose word representations come purely from
characters:

    chars of word -> char embeddings -> 1D convs of several widths
        -> max-over-time pooling -> highway network -> word vector
    word vectors -> multi-layer LSTM -> softmax over next word

The highway layers (Srivastava et al., 2015) let the network adaptively mix
the raw CNN features with a transformed version:
    z = t * relu(W_H y + b_H) + (1 - t) * y,   t = sigmoid(W_T y + b_T)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Highway(nn.Module):
    def __init__(self, dim, num_layers=1):
        super().__init__()
        self.transforms = nn.ModuleList(nn.Linear(dim, dim) for _ in range(num_layers))
        self.gates = nn.ModuleList(nn.Linear(dim, dim) for _ in range(num_layers))
        for gate in self.gates:
            # Negative gate bias -> start by carrying the input through (paper sec. 3).
            nn.init.constant_(gate.bias, -2.0)

    def forward(self, y):
        for transform, gate in zip(self.transforms, self.gates):
            t = torch.sigmoid(gate(y))
            y = t * F.relu(transform(y)) + (1.0 - t) * y
        return y


class CharCNNEmbedder(nn.Module):
    """chars of a word -> fixed-size word vector (CNN + max-over-time + highway)."""

    def __init__(self, char_vocab_size, char_dim=15,
                 filter_widths=(1, 2, 3, 4, 5, 6), filters_per_width=25,
                 highway_layers=1, pad_idx=0):
        super().__init__()
        self.char_embedding = nn.Embedding(char_vocab_size, char_dim, padding_idx=pad_idx)
        # Paper uses min(200, 50*w) filters of width w; we scale as 25*w by default.
        self.convs = nn.ModuleList(
            nn.Conv1d(char_dim, filters_per_width * w, kernel_size=w)
            for w in filter_widths
        )
        self.output_dim = sum(filters_per_width * w for w in filter_widths)
        self.highway = Highway(self.output_dim, highway_layers)

    def forward(self, char_ids):
        """char_ids: (batch, word_len) -> (batch, output_dim)."""
        emb = self.char_embedding(char_ids).transpose(1, 2)   # (B, char_dim, word_len)
        pooled = [conv(emb).max(dim=2).values for conv in self.convs]
        y = torch.tanh(torch.cat(pooled, dim=1))
        return self.highway(y)


class CharAwareLM(nn.Module):
    def __init__(self, char_vocab_size, word_vocab_size, char_dim=15,
                 filter_widths=(1, 2, 3, 4, 5, 6), filters_per_width=25,
                 hidden_size=300, num_layers=2, dropout=0.5, char_pad_idx=0):
        super().__init__()
        self.embedder = CharCNNEmbedder(char_vocab_size, char_dim, filter_widths,
                                        filters_per_width, pad_idx=char_pad_idx)
        self.lstm = nn.LSTM(self.embedder.output_dim, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(hidden_size, word_vocab_size)

    def forward(self, char_ids, state=None):
        """char_ids: (batch, seq_len, word_len) -> (batch, seq_len, word_vocab) logits."""
        batch, seq_len, word_len = char_ids.shape
        word_vecs = self.embedder(char_ids.reshape(batch * seq_len, word_len))
        word_vecs = word_vecs.view(batch, seq_len, -1)
        output, state = self.lstm(word_vecs, state)
        return self.decoder(self.dropout(output)), state
