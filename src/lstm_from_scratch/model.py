"""LSTM cell implemented from scratch (Hochreiter & Schmidhuber, 1997).

Reference walkthrough: https://colah.github.io/posts/2015-08-Understanding-LSTMs/

Both cells below are written with raw tensor ops (no nn.LSTM / nn.RNN) so the
gate equations are explicit:

    i_t = sigmoid(W_i [x_t, h_{t-1}] + b_i)      input gate
    f_t = sigmoid(W_f [x_t, h_{t-1}] + b_f)      forget gate
    g_t = tanh   (W_g [x_t, h_{t-1}] + b_g)      candidate cell state
    o_t = sigmoid(W_o [x_t, h_{t-1}] + b_o)      output gate
    c_t = f_t * c_{t-1} + i_t * g_t
    h_t = o_t * tanh(c_t)

The additive cell-state update `c_t = f_t * c_{t-1} + ...` is what lets
gradients flow across many timesteps; a vanilla RNN squashes the entire state
through tanh every step, so its gradients vanish (see train.py for a
demonstration on a long-range dependency task).
"""
import math

import torch
import torch.nn as nn


class ScratchLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # One matrix for all four gates, chunked in forward: [i, f, g, o].
        self.w_x = nn.Parameter(torch.empty(input_size, 4 * hidden_size))
        self.w_h = nn.Parameter(torch.empty(hidden_size, 4 * hidden_size))
        self.bias = nn.Parameter(torch.zeros(4 * hidden_size))
        std = 1.0 / math.sqrt(hidden_size)
        nn.init.uniform_(self.w_x, -std, std)
        nn.init.uniform_(self.w_h, -std, std)
        # Standard trick: init forget-gate bias to 1 so memory is kept early on.
        self.bias.data[hidden_size:2 * hidden_size] = 1.0

    def forward(self, x, state):
        h, c = state
        gates = x @ self.w_x + h @ self.w_h + self.bias
        i, f, g, o = gates.chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, (h, c)

    def init_state(self, batch_size, device):
        z = torch.zeros(batch_size, self.hidden_size, device=device)
        return (z, z.clone())


class ScratchRNNCell(nn.Module):
    """Vanilla (Elman) RNN cell: h_t = tanh(W_x x_t + W_h h_{t-1} + b)."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.w_x = nn.Parameter(torch.empty(input_size, hidden_size))
        self.w_h = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        std = 1.0 / math.sqrt(hidden_size)
        nn.init.uniform_(self.w_x, -std, std)
        nn.init.uniform_(self.w_h, -std, std)

    def forward(self, x, state):
        h = torch.tanh(x @ self.w_x + state @ self.w_h + self.bias)
        return h, h

    def init_state(self, batch_size, device):
        return torch.zeros(batch_size, self.hidden_size, device=device)


class RecurrentClassifier(nn.Module):
    """Unrolls a cell over time and classifies from the last hidden state."""

    def __init__(self, cell, hidden_size, num_classes):
        super().__init__()
        self.cell = cell
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """x: (batch, time, features) -> (batch, num_classes) logits."""
        state = self.cell.init_state(x.size(0), x.device)
        for t in range(x.size(1)):
            h, state = self.cell(x[:, t, :], state)
        return self.head(h)
