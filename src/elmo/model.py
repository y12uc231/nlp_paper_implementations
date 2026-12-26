"""ELMo (Peters et al., 2018). Independent directional LMs, shared input and softmax."""

import torch
from torch import nn
from torch.nn import functional as F

from src.character_lm import CharacterCNN
from src.lstm_LM.model import RecurrentStack


class ELMo(nn.Module):
    """Pretrain with lm_loss, then use forward for downstream token features.

    chars is [batch, words, characters]. Zero pads words and characters.
    Word IDs are only needed for pretraining targets, so the character CNN
    can embed novel spellings at inference time.
    """

    def __init__(
        self,
        vocab_size,
        char_vocab_size,
        hidden_size=64,
        projection_size=16,
        num_layers=2,
        **cnn_options,
    ):
        super().__init__()
        self.encoder = CharacterCNN(char_vocab_size, **cnn_options)
        self.project = nn.Linear(self.encoder.output_size, projection_size)
        self.forward_lm = RecurrentStack(
            projection_size,
            hidden_size,
            num_layers,
            projection_size=projection_size,
            residual=True,
        )
        self.backward_lm = RecurrentStack(
            projection_size,
            hidden_size,
            num_layers,
            projection_size=projection_size,
            residual=True,
        )
        self.classifier = nn.Linear(projection_size, vocab_size)
        self.layer_weights = nn.Parameter(torch.zeros(num_layers + 1))
        self.gamma = nn.Parameter(torch.ones(()))

    def _encode(self, chars):
        mask = chars.ne(0).any(dim=-1)
        tokens = self.project(self.encoder(chars)).masked_fill(~mask.unsqueeze(-1), 0.0)
        # Keep directions separate at *every* layer to avoid target leakage.
        forward, _ = self.forward_lm(tokens, mask)
        backward, _ = self.backward_lm(tokens.flip(1), mask.flip(1))
        return tokens, forward, [layer.flip(1) for layer in backward]

    def lm_logits(self, chars):
        """Logits at t predict word t+1 and word t-1 respectively."""
        _, forward, backward = self._encode(chars)
        return self.classifier(forward[-1]), self.classifier(backward[-1])

    def lm_loss(self, chars, word_ids):
        """Mean cross-entropy over both directions and all adjacent real word pairs."""
        forward, backward = self.lm_logits(chars)
        left, right = word_ids[:, :-1], word_ids[:, 1:]
        valid = left.ne(0) & right.ne(0)
        next_loss = F.cross_entropy(
            forward[:, :-1].transpose(1, 2), right, reduction="none"
        )
        prev_loss = F.cross_entropy(
            backward[:, 1:].transpose(1, 2), left, reduction="none"
        )
        return ((next_loss + prev_loss) * valid).sum() / (2 * valid.sum().clamp_min(1))

    def layers(self, chars):
        """Token representation and both directions of each contextual layer."""
        tokens, forward, backward = self._encode(chars)
        layers = [torch.cat((tokens, tokens), dim=-1)]
        layers.extend(torch.cat((f, b), dim=-1) for f, b in zip(forward, backward))
        return layers

    def forward(self, chars):
        """Learn a task-specific scalar mixture, shape [batch, words, 2 * projection_size]."""
        weights = self.layer_weights.softmax(dim=0)
        return self.gamma * sum(
            w * layer for w, layer in zip(weights, self.layers(chars))
        )
