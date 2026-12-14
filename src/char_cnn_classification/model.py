"""Character-level Convolutional Networks for Text Classification (Zhang, Zhao & LeCun, 2015).

Paper: https://arxiv.org/abs/1509.01626

The model reads text as a sequence of one-hot encoded characters (70-symbol
alphabet in the paper), applies 6 temporal (1D) convolution layers with
max-pooling after layers 1, 2 and 6, then 3 fully-connected layers with
dropout. The paper's "small" variant uses 256 conv channels and 1024 FC
units with input length 1014; the defaults here are scaled down so the demo
trains quickly on CPU, but the layer structure is exactly the paper's.
"""
import torch
import torch.nn as nn

# The paper's 70-character alphabet (sec. 2.2): 26 letters, 10 digits,
# 33 punctuation marks and the newline.
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}\n"


class CharCNN(nn.Module):
    def __init__(self, num_classes, alphabet_size=len(ALPHABET), max_length=256,
                 channels=128, fc_dim=256, dropout=0.5):
        super().__init__()
        self.alphabet_size = alphabet_size
        self.max_length = max_length
        self.conv = nn.Sequential(
            nn.Conv1d(alphabet_size, channels, kernel_size=7), nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Conv1d(channels, channels, kernel_size=7), nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Conv1d(channels, channels, kernel_size=3), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3), nn.ReLU(),
            nn.MaxPool1d(3),
        )
        # Infer the flattened size once with a dummy pass (depends on max_length).
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, alphabet_size, max_length)).numel()
        self.classifier = nn.Sequential(
            nn.Linear(flat, fc_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc_dim, fc_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc_dim, num_classes),
        )

    def forward(self, x):
        """x: (batch, alphabet_size, max_length) one-hot chars -> (batch, classes) logits."""
        h = self.conv(x)
        return self.classifier(h.flatten(1))


def quantize(text, max_length=256, alphabet=ALPHABET):
    """One-hot encode a string: (alphabet_size, max_length).

    Characters outside the alphabet become all-zero columns, as in the paper.
    """
    char_to_idx = {c: i for i, c in enumerate(alphabet)}
    out = torch.zeros(len(alphabet), max_length)
    for pos, ch in enumerate(text.lower()[:max_length]):
        idx = char_to_idx.get(ch)
        if idx is not None:
            out[idx, pos] = 1.0
    return out
