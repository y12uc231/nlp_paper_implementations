"""Batch-first recurrent networks with explicit cell updates and state handling."""

import torch
from torch import nn


class RNNCell(nn.Module):
    """Elman cell, with the input and hidden transforms stored side by side."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.transition = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x, h):
        return torch.tanh(self.transition(torch.cat((x, h), dim=-1)))


class LSTMCell(nn.Module):
    """One LSTM step. Optional projection reduces the recurrent output, keeping c full size."""

    def __init__(self, input_size, hidden_size, projection_size=None):
        super().__init__()
        self.gates = nn.Linear(
            input_size + (projection_size or hidden_size), 4 * hidden_size
        )
        self.project = (
            nn.Identity()
            if projection_size is None
            else nn.Linear(hidden_size, projection_size, bias=False)
        )
        # Start with a slight preference for retaining memory.
        nn.init.constant_(self.gates.bias[hidden_size : 2 * hidden_size], 1.0)

    def forward(self, x, state):
        h, c = state
        gates = self.gates(torch.cat((x, h), dim=-1))
        write, forget, candidate, read = gates.chunk(4, dim=-1)
        c = forget.sigmoid() * c + write.sigmoid() * candidate.tanh()
        h = read.sigmoid() * c.tanh()
        return self.project(h), c


class RecurrentStack(nn.Module):
    """Return all layer outputs plus the final state of each layer.

    Each layer receives the previous layer's entire sequence. Masked time
    steps emit zeros and never advance the state, even in a reversed batch.
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        cell="lstm",
        projection_size=None,
        residual=False,
    ):
        super().__init__()
        if num_layers < 1 or cell not in {"rnn", "lstm"}:
            raise ValueError("Expected at least one layer and cell='rnn' or 'lstm'")
        if projection_size is not None and (cell != "lstm" or projection_size < 1):
            raise ValueError("Projection requires an LSTM and a positive output size")
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.output_size = projection_size or hidden_size
        self.is_lstm = cell == "lstm"
        self.residual = residual
        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            width = self.output_size if layer else input_size
            self.cells.append(
                LSTMCell(width, hidden_size, projection_size)
                if self.is_lstm
                else RNNCell(width, hidden_size)
            )

    def init_state(self, batch_size):
        """States have shape [layers, batch, features] on this module's device."""
        ref = next(self.parameters())
        h = ref.new_zeros(self.num_layers, batch_size, self.output_size)
        if self.is_lstm:
            return h, ref.new_zeros(self.num_layers, batch_size, self.hidden_size)
        return h

    def forward(self, x, mask, state=None):
        if state is None:
            state = self.init_state(x.size(0))
        layers, hidden, memory = [], [], []
        active = mask.unsqueeze(-1).unbind(1)
        for layer, cell in enumerate(self.cells):
            if self.is_lstm:
                h, c = state[0][layer], state[1][layer]
            else:
                h = state[layer]
            outputs = []
            for step, keep in zip(x.unbind(1), active):
                if self.is_lstm:
                    h_next, c_next = cell(step, (h, c))
                    c = torch.where(keep, c_next, c)
                else:
                    h_next = cell(step, h)
                h = torch.where(keep, h_next, h)
                outputs.append(h)
            hidden.append(h)
            if self.is_lstm:
                memory.append(c)
            y = torch.stack(outputs, dim=1)
            if layer and self.residual:
                y = y + x
            x = y.masked_fill(~mask.unsqueeze(-1), 0.0)
            layers.append(x)

        final = torch.stack(hidden)
        if self.is_lstm:
            final = (final, torch.stack(memory))
        return layers, final


class RNNLanguageModel(nn.Module):
    """Next-token model. Input [batch, time] uses padding ID 0."""

    def __init__(
        self, vocab_size, embed_size=16, hidden_size=32, num_layers=1, cell="lstm"
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.recurrent = RecurrentStack(embed_size, hidden_size, num_layers, cell)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def init_state(self, batch_size):
        return self.recurrent.init_state(batch_size)

    def forward(self, x, prev_state=None):
        layers, state = self.recurrent(self.embedding(x), x.ne(0), prev_state)
        return self.fc(layers[-1]), state
