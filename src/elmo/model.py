"""Deep contextualized word representations — ELMo (Peters et al., 2018).

Paper: https://arxiv.org/abs/1802.05365

Three pieces, as in the paper (dimensions scaled down):

1. A character-level CNN word encoder (so ELMo handles any word, no fixed
   word vocabulary for the inputs).
2. A bidirectional language model (biLM): L LSTM layers run forward over the
   sentence predicting the next word, and L layers run backward predicting
   the previous word. Both directions share the char-CNN encoder and the
   softmax, and are trained jointly on the summed log likelihoods (sec. 3.1).
3. ELMo embeddings for a downstream task: a learned, task-specific scalar mix
   over the biLM's layer activations,
        ELMo_k = gamma * sum_j s_j * h_{k,j},   s = softmax(w)   (eq. 1)
   where h_{k,0} is the context-independent char-CNN output and h_{k,j>0} is
   the concatenated forward/backward hidden state of LSTM layer j.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharWordEncoder(nn.Module):
    """chars -> word vector: char embeddings, multi-width convs, max-pool, projection."""

    def __init__(self, char_vocab_size, char_dim=16, filter_widths=(1, 2, 3, 4),
                 filters_per_width=32, output_dim=128, pad_idx=0):
        super().__init__()
        self.char_embedding = nn.Embedding(char_vocab_size, char_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            nn.Conv1d(char_dim, filters_per_width, kernel_size=w) for w in filter_widths
        )
        self.projection = nn.Linear(filters_per_width * len(filter_widths), output_dim)

    def forward(self, char_ids):
        """char_ids: (batch, seq_len, word_len) -> (batch, seq_len, output_dim)."""
        b, t, w = char_ids.shape
        emb = self.char_embedding(char_ids.reshape(b * t, w)).transpose(1, 2)
        pooled = torch.cat([F.relu(conv(emb)).max(dim=2).values for conv in self.convs], dim=1)
        return self.projection(pooled).view(b, t, -1)


class BiLM(nn.Module):
    """Bidirectional LM: separate forward and backward LSTM stacks over shared
    char-CNN word representations, with a shared softmax (sec. 3.1)."""

    def __init__(self, char_vocab_size, word_vocab_size, word_dim=128,
                 hidden_size=128, num_layers=2, char_pad_idx=0):
        super().__init__()
        self.num_layers = num_layers
        self.encoder = CharWordEncoder(char_vocab_size, output_dim=word_dim,
                                       pad_idx=char_pad_idx)
        self.forward_lstms = nn.ModuleList(
            nn.LSTM(word_dim if i == 0 else hidden_size, hidden_size, batch_first=True)
            for i in range(num_layers))
        self.backward_lstms = nn.ModuleList(
            nn.LSTM(word_dim if i == 0 else hidden_size, hidden_size, batch_first=True)
            for i in range(num_layers))
        # Project LSTM states to word_dim so all mixed layers share a size.
        self.forward_proj = nn.ModuleList(nn.Linear(hidden_size, word_dim)
                                          for _ in range(num_layers))
        self.backward_proj = nn.ModuleList(nn.Linear(hidden_size, word_dim)
                                           for _ in range(num_layers))
        self.decoder = nn.Linear(word_dim, word_vocab_size)  # shared softmax

    def _run_stack(self, lstms, projs, x):
        """Returns the projected output of every layer: list of (B, T, word_dim)."""
        outputs = []
        h = x
        for lstm, proj in zip(lstms, projs):
            h, _ = lstm(h)          # raw LSTM output feeds the next layer
            outputs.append(proj(h))  # projected output is what gets mixed/decoded
        return outputs

    def forward(self, char_ids):
        """Returns (forward_logits, backward_logits, all_layer_states).

        forward_logits[t] predicts word t+1; backward_logits[t] predicts word t-1.
        """
        word_vecs = self.encoder(char_ids)                       # (B, T, D)
        fwd_layers = self._run_stack(self.forward_lstms, self.forward_proj, word_vecs)
        # Backward LM = forward LSTM over the time-reversed sequence, then un-reverse.
        rev = torch.flip(word_vecs, dims=[1])
        bwd_layers = [torch.flip(h, dims=[1])
                      for h in self._run_stack(self.backward_lstms, self.backward_proj, rev)]
        layers = [torch.cat([word_vecs, word_vecs], dim=2)]      # h_0: token layer
        layers += [torch.cat([f, b], dim=2) for f, b in zip(fwd_layers, bwd_layers)]
        return self.decoder(fwd_layers[-1]), self.decoder(bwd_layers[-1]), layers


class ScalarMix(nn.Module):
    """ELMo_k = gamma * sum_j softmax(w)_j * h_{k,j}   (paper eq. 1)."""

    def __init__(self, num_layers):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(num_layers))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, layers):
        s = torch.softmax(self.weights, dim=0)
        return self.gamma * sum(w * h for w, h in zip(s, layers))


class ElmoTagger(nn.Module):
    """Downstream model, used the way the paper uses ELMo on tagging tasks
    (POS/NER/SRL): frozen biLM, trainable scalar mix, per-token linear head."""

    def __init__(self, bilm, num_tags, word_dim=128):
        super().__init__()
        self.bilm = bilm
        for p in self.bilm.parameters():
            p.requires_grad = False
        self.scalar_mix = ScalarMix(bilm.num_layers + 1)
        self.head = nn.Linear(2 * word_dim, num_tags)

    def forward(self, char_ids):
        """char_ids: (B, T, word_len) -> per-token tag logits (B, T, num_tags)."""
        with torch.no_grad():
            _, _, layers = self.bilm(char_ids)
        elmo = self.scalar_mix([h.detach() for h in layers])   # (B, T, 2D)
        return self.head(elmo)
