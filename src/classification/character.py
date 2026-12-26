"""Zhang, Zhao and LeCun (2015) character-level text classifier."""

import string

import torch
from torch import nn
from torch.nn import functional as F

# Distinguish straight and curly apostrophes. Unknowns and spaces map to zero.
ALPHABET = string.ascii_lowercase + string.digits + string.punctuation + "’\n"


ALPHABET_SIZE = len(ALPHABET)


def encode_characters(texts, length=1014, alphabet=ALPHABET):
    """Quantize the most recent characters first. Reserve ID 0 for blanks."""
    lookup = {c: i for i, c in enumerate(alphabet, 1)}
    if len(lookup) != len(alphabet) or length <= 0:
        raise ValueError("Use distinct characters and a positive input length")
    ids = torch.zeros(len(texts), length, dtype=torch.long)
    for i, text in enumerate(texts):
        row = [lookup.get(c, 0) for c in text.lower()[: -length - 1 : -1]]
        ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
    return ids


class CharacterCNN(nn.Module):
    """Six convolutional stages and a three-layer classifier.

    Defaults are the paper's small model. Change channels to 1024, hidden
    to 2048 and init_std to 0.02 for the large model. For tiny demos use
    narrower layers and length >= 123 without changing the topology.
    Optional batch normalization is an experimental extension.
    """

    def __init__(
        self,
        num_classes,
        length=1014,
        alphabet_size=ALPHABET_SIZE,
        channels=256,
        hidden=1024,
        dropout=0.5,
        init_std=0.05,
        batch_norm=False,
    ):
        super().__init__()
        self.alphabet_size = alphabet_size
        self.length = length
        layers = []
        in_channels = alphabet_size
        for stage, kernel in enumerate((7, 7, 3, 3, 3, 3), 1):
            layers.append(nn.Conv1d(in_channels, channels, kernel))
            if batch_norm:
                layers.append(nn.BatchNorm1d(channels))
            layers.append(nn.ReLU())
            in_channels = channels
            length -= kernel - 1
            if stage in (1, 2, 6):
                layers.append(nn.MaxPool1d(3))
                length //= 3
        if length < 1:
            raise ValueError("Input length must be at least 123 characters")
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(channels * length, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        if init_std is not None:
            for layer in self.modules():
                if isinstance(layer, (nn.Linear, nn.Conv1d)):
                    nn.init.normal_(layer.weight, std=init_std)
                    nn.init.zeros_(layer.bias)

    def forward(self, ids):
        if ids.ndim != 2 or ids.size(1) != self.length:
            raise ValueError(f"Expected [batch, {self.length}] character IDs")
        encoded = F.one_hot(ids, self.alphabet_size + 1)[:, :, 1:]
        x = encoded.transpose(1, 2).to(self.features[0].weight.dtype)
        return self.classifier(self.features(x).flatten(1))
