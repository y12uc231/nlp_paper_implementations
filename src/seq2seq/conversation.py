"""Context-to-reply LSTM from Vinyals and Le (2015)."""

from torch import nn

from ..lstm_LM.model import RecurrentStack
from .common import Seq2Seq


class ConversationModel(Seq2Seq):
    """Encode dialogue history and seed a separate reply LSTM with its (h, c)."""

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        embed_size=16,
        hidden_size=32,
        num_layers=1,
    ):
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, embed_size, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embed_size, padding_idx=0)
        self.encoder = RecurrentStack(embed_size, hidden_size, num_layers)
        self.decoder = RecurrentStack(embed_size, hidden_size, num_layers)
        self.output = nn.Linear(hidden_size, tgt_vocab_size)

    def encode(self, src):
        _, state = self.encoder(self.src_embedding(src), src.ne(0))
        return state

    def decode(self, ids, state):
        layers, state = self.decoder(self.tgt_embedding(ids), ids.ne(0), state)
        return self.output(layers[-1]), state

    def decode_step(self, prefix, state):
        logits, state = self.decode(prefix[:, -1:], state)
        return logits[:, 0], state

    def forward(self, src, tgt_input):
        logits, _ = self.decode(tgt_input, self.encode(src))
        return logits
