"""Character-aware *word* language model (Kim et al., 2016)."""

import torch
from torch import nn
from torch.nn import functional as F

from src.lstm_LM.model import RecurrentStack


class Highway(nn.Module):
    """Learn how much of each input feature to preserve."""

    def __init__(self, size):
        super().__init__()
        self.gate = nn.Linear(size, size)
        self.transform = nn.Linear(size, size)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, x):
        t = self.gate(x).sigmoid()
        return t * self.transform(x).relu() + (1 - t) * x


class CharacterCNN(nn.Module):
    """Pool character n-grams separately within each word.

    Supply [batch, words, characters] IDs, with right padding 0 for both
    words and characters. Start/end word markers may be included as IDs.
    """

    def __init__(
        self,
        char_vocab_size,
        char_size=8,
        widths=(1, 2, 3, 4),
        channels=8,
        highway_layers=2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(char_vocab_size, char_size, padding_idx=0)
        self.widths = tuple(widths)
        # A convolution is one affine map shared across all windows of a given width.
        self.filters = nn.ModuleList(
            nn.Linear(w * char_size, channels) for w in self.widths
        )
        self.output_size = len(self.widths) * channels
        self.highway = nn.Sequential(
            *(Highway(self.output_size) for _ in range(highway_layers))
        )

    def forward(self, chars):
        batch, time, width = chars.shape
        words = chars.reshape(batch * time, width)
        lengths = words.ne(0).sum(-1, keepdim=True)
        if width < max(self.widths):
            words = F.pad(words, (0, max(self.widths) - width))
        x = self.embedding(words)
        pooled = []
        for w, kernel in zip(self.widths, self.filters):
            windows = x.unfold(1, w, 1).transpose(-1, -2).flatten(2)
            scores = kernel(windows).tanh()
            # For a word shorter than w keep exactly one zero-extended window.
            counts = (lengths - w + 1).clamp_min(1)
            invalid = torch.arange(scores.size(1), device=x.device) >= counts
            pooled.append(scores.masked_fill(invalid.unsqueeze(-1), -torch.inf).amax(1))
        features = self.highway(torch.cat(pooled, dim=-1))
        features = features.masked_fill(lengths.eq(0), 0.0)
        return features.reshape(batch, time, self.output_size)


class CharacterLanguageModel(nn.Module):
    """Character CNN and highway network feeding stacked word-level LSTMs."""

    def __init__(
        self, vocab_size, char_vocab_size, hidden_size=32, num_layers=2, **cnn_options
    ):
        super().__init__()
        self.encoder = CharacterCNN(char_vocab_size, **cnn_options)
        self.recurrent = RecurrentStack(
            self.encoder.output_size, hidden_size, num_layers
        )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, chars, prev_state=None):
        mask = chars.ne(0).any(dim=-1)
        layers, state = self.recurrent(self.encoder(chars), mask, prev_state)
        return self.fc(layers[-1]), state
