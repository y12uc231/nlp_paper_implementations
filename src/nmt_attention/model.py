"""Neural Machine Translation by Jointly Learning to Align and Translate
(Bahdanau, Cho & Bengio, 2014).

Paper: https://arxiv.org/abs/1409.0473

The first attention mechanism in NMT:
  - Encoder: bidirectional GRU produces annotations h_1..h_Tx (one per source
    token, each summarizing the sentence around that token).
  - Additive ("Bahdanau") attention: at each decoder step the alignment model
        e_tj = v_a^T tanh(W_a s_{t-1} + U_a h_j)
    scores every source annotation; softmax gives weights alpha_tj and the
    context vector c_t = sum_j alpha_tj h_j.
  - Decoder: GRU conditioned on [y_{t-1}; c_t], output layer sees the hidden
    state, the context and the previous embedding (the paper's deep-output
    maxout is simplified to a tanh layer here).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embedding_dim, hidden_size, bidirectional=True, batch_first=True)
        # s_0 = tanh(W_s * h1_backward)  (paper appendix A.2.2)
        self.init_decoder = nn.Linear(hidden_size, hidden_size)

    def forward(self, src):
        emb = self.embedding(src)
        annotations, final = self.gru(emb)          # (B, Tx, 2H), (2, B, H)
        s0 = torch.tanh(self.init_decoder(final[1]))  # backward direction's last state
        return annotations, s0


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size, attn_dim=None):
        super().__init__()
        attn_dim = attn_dim or hidden_size
        self.w_decoder = nn.Linear(hidden_size, attn_dim, bias=False)       # W_a s
        self.w_annotations = nn.Linear(2 * hidden_size, attn_dim, bias=False)  # U_a h_j
        self.v = nn.Linear(attn_dim, 1, bias=False)                          # v_a

    def forward(self, decoder_state, annotations, src_mask=None):
        """decoder_state: (B, H); annotations: (B, Tx, 2H) -> context (B, 2H), alpha (B, Tx)."""
        scores = self.v(torch.tanh(
            self.w_decoder(decoder_state).unsqueeze(1) + self.w_annotations(annotations)
        )).squeeze(2)                                    # (B, Tx)
        if src_mask is not None:
            scores = scores.masked_fill(~src_mask, float("-inf"))
        alpha = F.softmax(scores, dim=1)
        context = torch.bmm(alpha.unsqueeze(1), annotations).squeeze(1)
        return context, alpha


class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.attention = BahdanauAttention(hidden_size)
        self.gru_cell = nn.GRUCell(embedding_dim + 2 * hidden_size, hidden_size)
        self.pre_output = nn.Linear(hidden_size + 2 * hidden_size + embedding_dim, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def step(self, prev_token, state, annotations, src_mask=None):
        emb = self.embedding(prev_token)                           # (B, E)
        context, alpha = self.attention(state, annotations, src_mask)
        state = self.gru_cell(torch.cat([emb, context], dim=1), state)
        pre = torch.tanh(self.pre_output(torch.cat([state, context, emb], dim=1)))
        return self.output(pre), state, alpha


class Seq2SeqAttention(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, embedding_dim=64,
                 hidden_size=128, pad_idx=0):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, embedding_dim, hidden_size, pad_idx)
        self.decoder = Decoder(tgt_vocab_size, embedding_dim, hidden_size, pad_idx)
        self.pad_idx = pad_idx

    def forward(self, src, tgt_in):
        """Teacher-forced training. src: (B, Tx); tgt_in: (B, Ty) starting with <bos>."""
        annotations, state = self.encoder(src)
        src_mask = src != self.pad_idx
        logits = []
        for t in range(tgt_in.size(1)):
            step_logits, state, _ = self.decoder.step(tgt_in[:, t], state,
                                                      annotations, src_mask)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)            # (B, Ty, V)

    @torch.no_grad()
    def translate(self, src, bos_idx, eos_idx, max_len=30):
        """Greedy decoding. Returns token ids and the attention matrix (Ty, Tx)."""
        annotations, state = self.encoder(src)
        src_mask = src != self.pad_idx
        token = torch.full((src.size(0),), bos_idx, dtype=torch.long, device=src.device)
        out_tokens, alphas = [], []
        for _ in range(max_len):
            logits, state, alpha = self.decoder.step(token, state, annotations, src_mask)
            token = logits.argmax(1)
            out_tokens.append(token)
            alphas.append(alpha)
            if (token == eos_idx).all():
                break
        return torch.stack(out_tokens, dim=1), torch.stack(alphas, dim=1)
