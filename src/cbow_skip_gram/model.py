"""Word2vec with full softmax or negative sampling (Mikolov et al.)."""

from torch import nn
from torch.nn import functional as F


class _Word2Vec(nn.Module):
    def __init__(self, vocab_size, embedding_dims):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embedding_dims)
        self.fc = nn.Linear(embedding_dims, vocab_size, bias=False)

    def forward(self, words):
        return self.fc(self.encode(words))

    def negative_sampling_loss(self, words, targets, negatives):
        """One true context/center and K negative IDs per example, Eq. 4."""
        hidden = self.encode(words)
        output_table = self.fc.weight
        positive = (hidden * F.embedding(targets, output_table)).sum(-1)
        noise = (hidden[:, None, :] * F.embedding(negatives, output_table)).sum(-1)
        return -(F.logsigmoid(positive) + F.logsigmoid(-noise).sum(-1)).mean()


class CBOW(_Word2Vec):
    """Predict the center from a bag of context IDs. -1 pads edge windows."""

    def encode(self, words):
        valid = words.ne(-1)
        vectors = self.embeddings(words.masked_fill(~valid, 0))
        total = (vectors * valid.unsqueeze(-1)).sum(dim=1)
        return total / valid.sum(1, keepdim=True).clamp_min(1)


class SkipGram(_Word2Vec):
    """Predict a neighboring word given each center ID."""

    def encode(self, words):
        return self.embeddings(words.reshape(-1))
