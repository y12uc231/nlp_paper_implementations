"""Kim (2014) sentence classifier with parallel temporal filters."""

import torch
from torch import nn
from torch.nn import functional as F


class TextCNN(nn.Module):
    """Input is [batch, time] of right-padded token IDs (padding = 0).

    Supply a vocabulary-aligned matrix for static, fine-tuned or two-channel
    experiments. In the latter case only the first copy receives gradients.
    """

    def __init__(
        self,
        vocab_size,
        num_classes,
        embedding_dim=64,
        widths=(3, 4, 5),
        filters=100,
        dropout=0.5,
        *,
        vectors=None,
        static=False,
        multichannel=False,
    ):
        super().__init__()
        if not widths or min(widths) < 1:
            raise ValueError("Expected at least one positive kernel width")
        if static and multichannel:
            raise ValueError("Multichannel requires a trainable channel")
        if vectors is not None:
            if vectors.ndim != 2 or len(vectors) != vocab_size:
                raise ValueError("Expected one embedding per vocabulary item")
            embedding_dim = vectors.size(1)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if vectors is not None:
            with torch.no_grad():
                self.embedding.weight.copy_(vectors)
                self.embedding.weight[0].zero_()
        self.embedding.requires_grad_(not static)
        self.frozen = None
        if multichannel:
            self.frozen = nn.Embedding.from_pretrained(
                self.embedding.weight.detach().clone(), freeze=True, padding_idx=0
            )

        self.convs = nn.ModuleList(nn.Conv1d(embedding_dim, filters, w) for w in widths)
        self.max_width = max(widths)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filters * len(widths), num_classes)

    def forward(self, ids):
        lengths = ids.ne(0).sum(dim=1, keepdim=True)
        ids = F.pad(ids, (0, max(0, self.max_width - ids.size(1))))
        x = self.embedding(ids)
        if self.frozen is not None:
            # The same linear filter is applied to both channels, with one bias.
            x = x + self.frozen(ids)
        x = x.transpose(1, 2)
        pooled = []
        for conv in self.convs:
            features = conv(x).relu()
            # Short sentences get one zero-extended window. Extra batch
            # padding must never compete with the real windows at max pooling.
            count = (lengths - conv.kernel_size[0] + 1).clamp_min(1)
            invalid = torch.arange(features.size(2), device=x.device) >= count
            pooled.append(features.masked_fill(invalid.unsqueeze(1), 0).amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))

    @torch.no_grad()
    def constrain_weights(self, max_norm=3.0):
        """Apply the paper's output weight norm constraint after an update."""
        self.classifier.weight.renorm_(p=2, dim=0, maxnorm=max_norm)
