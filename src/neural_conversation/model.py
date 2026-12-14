"""A Neural Conversational Model (Vinyals & Le, 2015).

Paper: https://arxiv.org/abs/1506.05869

The paper's point was that the plain seq2seq recipe (Sutskever et al., 2014)
— encode the user's utterance with an LSTM, decode the reply with another
LSTM, no attention, no hand-written rules — already produces a usable
conversational agent when trained on dialog transcripts. This is that model:

    user tokens -> encoder LSTM -> (h, c) -> decoder LSTM -> reply tokens

As in the paper, the source sequence is fed in reverse order and decoding is
greedy.
"""
import torch
import torch.nn as nn


class ConversationModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_size=256,
                 num_layers=2, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.encoder = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, src, tgt_in):
        """Teacher-forced training. src: (B, Tx) reversed utterance; tgt_in: (B, Ty)."""
        _, state = self.encoder(self.embedding(src))
        decoded, _ = self.decoder(self.embedding(tgt_in), state)
        return self.output(decoded)

    @torch.no_grad()
    def reply(self, src, bos_idx, eos_idx, max_len=30):
        """Greedy decoding of a reply. src: (1, Tx) reversed utterance."""
        _, state = self.encoder(self.embedding(src))
        token = torch.tensor([[bos_idx]], device=src.device)
        out = []
        for _ in range(max_len):
            decoded, state = self.decoder(self.embedding(token), state)
            token = self.output(decoded[:, -1]).argmax(1, keepdim=True)
            if token.item() == eos_idx:
                break
            out.append(token.item())
        return out
