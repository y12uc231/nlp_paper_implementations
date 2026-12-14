"""Convolutional Neural Networks for Sentence Classification (Kim, 2014).

Paper: https://arxiv.org/abs/1408.5882

Architecture:
    - Words are embedded into dense vectors (one trainable "non-static"
      channel; optionally a second frozen "static" channel as in the paper's
      CNN-multichannel variant).
    - 1D convolutions with multiple window sizes (default 3, 4, 5) each
      producing `num_filters` feature maps.
    - Max-over-time pooling per feature map -> fixed-size sentence vector.
    - Dropout + fully-connected softmax layer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, num_classes=2,
                 kernel_sizes=(3, 4, 5), num_filters=100, dropout=0.5,
                 multichannel=False, padding_idx=0):
        super().__init__()
        self.padding_idx = padding_idx
        self.kernel_sizes = kernel_sizes
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.multichannel = multichannel
        if multichannel:
            # Static channel: same init, but never updated (paper sec. 2).
            self.static_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
            self.static_embedding.weight.data.copy_(self.embedding.weight.data)
            self.static_embedding.weight.requires_grad = False
        in_channels = 2 if multichannel else 1
        # Conv2d over (time, embedding) with kernel height k and full-width kernel.
        self.convs = nn.ModuleList(
            [nn.Conv2d(in_channels, num_filters, (k, embedding_dim)) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        """x: (batch, seq_len) int64 token ids -> (batch, num_classes) logits."""
        # Guarantee seq_len >= largest window by padding on the right.
        min_len = max(self.kernel_sizes)
        if x.size(1) < min_len:
            x = F.pad(x, (0, min_len - x.size(1)), value=self.padding_idx)

        emb = self.embedding(x).unsqueeze(1)                 # (B, 1, T, E)
        if self.multichannel:
            emb = torch.cat([emb, self.static_embedding(x).unsqueeze(1)], dim=1)

        feature_maps = [F.relu(conv(emb)).squeeze(3) for conv in self.convs]   # (B, F, T-k+1)
        pooled = [F.max_pool1d(fm, fm.size(2)).squeeze(2) for fm in feature_maps]  # (B, F)
        sentence_vec = torch.cat(pooled, dim=1)              # (B, F * len(kernel_sizes))
        return self.fc(self.dropout(sentence_vec))
