"""Train the Character-Aware LM (Kim et al., 2015) on a built-in toy corpus.

Each word is encoded as characters (with start/end-of-word markers), embedded
by the char-CNN + highway network, and the word-level LSTM predicts the next
word. Reports word-level perplexity.

Usage (from repo root):
    python src/char_aware_lm/train.py --epochs 5
"""
import argparse
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from char_aware_lm.model import CharAwareLM
from utilities.toy_corpus import generate_sentences

CHAR_PAD, WORD_START, WORD_END = 0, 1, 2


def build_char_vocab(words):
    vocab = {"<pad>": CHAR_PAD, "{": WORD_START, "}": WORD_END}
    for word in words:
        for ch in word:
            vocab.setdefault(ch, len(vocab))
    return vocab


def word_to_char_ids(word, char_vocab, max_word_len):
    ids = [WORD_START] + [char_vocab.get(c, CHAR_PAD) for c in word[:max_word_len - 2]] + [WORD_END]
    return ids + [CHAR_PAD] * (max_word_len - len(ids))


def prepare_data(sentences, char_vocab, word_vocab, max_word_len, device):
    """Flatten the corpus into one long word stream encoded as chars + word ids."""
    words = [w for sent in sentences for w in sent]
    char_ids = torch.tensor([word_to_char_ids(w, char_vocab, max_word_len) for w in words])
    word_ids = torch.tensor([word_vocab[w] for w in words])
    return char_ids.to(device), word_ids.to(device)


def iterate_batches(char_ids, word_ids, batch_size, seq_len):
    """Contiguous LM batches: input chars of words [t..t+T), target word ids [t+1..t+T]."""
    n = (len(word_ids) - 1) // (batch_size * seq_len) * (batch_size * seq_len)
    x = char_ids[:n].view(batch_size, -1, char_ids.size(1))
    y = word_ids[1:n + 1].view(batch_size, -1)
    for t in range(0, x.size(1), seq_len):
        yield x[:, t:t + seq_len], y[:, t:t + seq_len]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--max_word_len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sentences = generate_sentences(n=800)
    words = sorted({w for sent in sentences for w in sent})
    char_vocab = build_char_vocab(words)
    word_vocab = {w: i for i, w in enumerate(words)}
    char_ids, word_ids = prepare_data(sentences, char_vocab, word_vocab,
                                      args.max_word_len, device)

    model = CharAwareLM(char_vocab_size=len(char_vocab), word_vocab_size=len(word_vocab),
                        hidden_size=args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    print(f"{len(word_vocab)} word types, {len(char_vocab)} characters, "
          f"{len(word_ids)} tokens")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_tokens = 0.0, 0
        for x, y in iterate_batches(char_ids, word_ids, args.batch_size, args.seq_len):
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        ppl = math.exp(total_loss / total_tokens)
        print(f"epoch {epoch} | loss {total_loss / total_tokens:.4f} | perplexity {ppl:.2f}")
    return ppl


if __name__ == "__main__":
    main()
