"""Train the Bahdanau attention seq2seq on a toy translation task.

Task: translate sequences of English digit words into Spanish digit words in
REVERSED order, e.g.  "two nine four" -> "cuatro nueve dos". The reversal
forces the decoder to attend to the right source position at every step, so
the learned attention matrix shows a clean anti-diagonal — printed at the end.

Usage (from repo root):
    python src/nmt_attention/train.py --steps 600
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from nmt_attention.model import Seq2SeqAttention

EN = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
ES = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]
PAD, BOS, EOS = 0, 1, 2


def make_vocab(words):
    vocab = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


def sample_batch(batch_size, src_vocab, tgt_vocab, device, rng,
                 min_len=3, max_len=7):
    length = rng.randint(min_len, max_len)
    src_rows, tgt_in_rows, tgt_out_rows = [], [], []
    for _ in range(batch_size):
        digits = [rng.randrange(10) for _ in range(length)]
        src = [src_vocab[EN[d]] for d in digits]
        tgt = [tgt_vocab[ES[d]] for d in reversed(digits)]
        src_rows.append(src)
        tgt_in_rows.append([BOS] + tgt)
        tgt_out_rows.append(tgt + [EOS])
    to_tensor = lambda rows: torch.tensor(rows, dtype=torch.long, device=device)
    return to_tensor(src_rows), to_tensor(tgt_in_rows), to_tensor(tgt_out_rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    src_vocab = make_vocab(EN)
    tgt_vocab = make_vocab(ES)
    inv_tgt = {i: w for w, i in tgt_vocab.items()}

    model = Seq2SeqAttention(len(src_vocab), len(tgt_vocab),
                             hidden_size=args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    for step in range(1, args.steps + 1):
        src, tgt_in, tgt_out = sample_batch(args.batch_size, src_vocab, tgt_vocab,
                                            device, rng)
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % max(1, args.steps // 6) == 0:
            acc = (logits.argmax(-1) == tgt_out).float().mean().item()
            print(f"step {step:4d} | loss {loss.item():.4f} | token acc {acc:.3f}")

    # Show one translation and its attention matrix.
    model.eval()
    digits = [2, 9, 4, 7, 1]
    src = torch.tensor([[src_vocab[EN[d]] for d in digits]], device=device)
    out, alphas = model.translate(src, BOS, EOS)
    words = [inv_tgt[int(t)] for t in out[0]]
    if "<eos>" in words:
        words = words[:words.index("<eos>")]
    print("\nsource    :", " ".join(EN[d] for d in digits))
    print("expected  :", " ".join(ES[d] for d in reversed(digits)))
    print("predicted :", " ".join(words))
    print("\nattention (rows = output steps, cols = source positions):")
    for t, word in enumerate(words):
        row = " ".join(f"{a:.2f}" for a in alphas[0, t, :].tolist())
        print(f"  {word:>7s} | {row}")
    return words


if __name__ == "__main__":
    main()
