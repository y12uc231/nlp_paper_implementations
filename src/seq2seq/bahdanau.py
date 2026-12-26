"""RNNsearch from Bahdanau, Cho and Bengio (2015), Appendix A.2."""

import torch
from torch import nn

from .common import Seq2Seq, masked_softmax


class GRUCell(nn.Module):
    """Apply the reset gate before the recurrent matrix multiplication."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.gates = nn.Linear(input_size + hidden_size, 2 * hidden_size)
        self.candidate = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x, h):
        update, reset = self.gates(torch.cat((x, h), -1)).sigmoid().chunk(2, -1)
        proposed = self.candidate(torch.cat((x, reset * h), -1)).tanh()
        return (1 - update) * h + update * proposed


class BahdanauNMT(Seq2Seq):
    """Bidirectional GRU encoder, additive alignment and conditional GRU decoder."""

    def __init__(self, src_vocab_size, tgt_vocab_size, embed_size=16, hidden_size=32):
        super().__init__()
        self.hidden_size = hidden_size
        self.src_embedding = nn.Embedding(src_vocab_size, embed_size, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embed_size, padding_idx=0)
        self.forward_gru = GRUCell(embed_size, hidden_size)
        self.backward_gru = GRUCell(embed_size, hidden_size)
        self.initial_state = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.energy = nn.Linear(hidden_size, 1, bias=False)
        self.decoder = GRUCell(embed_size + 2 * hidden_size, hidden_size)
        self.readout = nn.Linear(embed_size + 3 * hidden_size, 2 * hidden_size)
        self.output = nn.Linear(hidden_size, tgt_vocab_size)

    def _scan(self, cell, x, mask):
        h = x.new_zeros(x.size(0), self.hidden_size)
        states = []
        for word, valid in zip(x.unbind(1), mask.unbind(1)):
            h = torch.where(valid[:, None], cell(word, h), h)
            states.append(h)
        return torch.stack(states, dim=1)

    def encode(self, src):
        x = self.src_embedding(src)
        mask = src.ne(0)
        forward = self._scan(self.forward_gru, x, mask)
        backward = self._scan(self.backward_gru, x.flip(1), mask.flip(1)).flip(1)
        annotations = torch.cat((forward, backward), dim=-1)
        h = self.initial_state(backward[:, 0]).tanh()
        # Only the query changes across output steps.
        return h, annotations, self.key(annotations), mask

    def _step(self, token, state):
        h, annotations, keys, mask = state
        scores = self.energy((keys + self.query(h)[:, None]).tanh()).squeeze(-1)
        weights = masked_softmax(scores, mask)
        context = (weights[:, None] @ annotations).squeeze(1)
        x = torch.cat((self.tgt_embedding(token), context), dim=-1)
        # The paper's deep output uses s_{i-1}, y_{i-1} and c_i.
        features = self.readout(torch.cat((h, x), dim=-1))
        maxout = features.unflatten(-1, (self.hidden_size, 2)).amax(dim=-1)
        next_state = self.decoder(x, h), annotations, keys, mask
        return self.output(maxout), next_state, weights

    def decode_step(self, prefix, state):
        logits, state, _ = self._step(prefix[:, -1], state)
        return logits, state

    def forward(self, src, tgt_input, return_attention=False):
        """Optionally return [batch, target time, source time] alignments too."""
        state = self.encode(src)
        outputs, alignments = [], []
        for token in tgt_input.unbind(1):
            logits, state, weights = self._step(token, state)
            outputs.append(logits)
            if return_attention:
                alignments.append(weights)
        logits = torch.stack(outputs, dim=1)
        if return_attention:
            return logits, torch.stack(alignments, dim=1)
        return logits
