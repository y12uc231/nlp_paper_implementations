"""LSTM vs vanilla RNN on a long-range memory task.

Task ("remember the first symbol"): the model sees one of `num_symbols`
one-hot symbols at t=0 followed by `seq_len - 1` blank steps, and must output
the class of that FIRST symbol at the end. Solving it requires carrying one
piece of information across the whole sequence.

Why the LSTM wins: its cell state is updated additively
(c_t = f_t * c_{t-1} + i_t * g_t), so gradients can flow back through many
steps roughly unattenuated when the forget gate stays open. A vanilla RNN
pushes its entire state through tanh(W_h h + ...) every step, so gradients
shrink geometrically (vanishing gradients) and the first symbol is forgotten.
With the defaults below the LSTM reaches ~100% accuracy while the RNN stays
at chance (1/num_symbols).

Usage (from repo root):
    python src/lstm_from_scratch/train.py --seq_len 50 --steps 500
"""
import argparse
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from lstm_from_scratch.model import RecurrentClassifier, ScratchLSTMCell, ScratchRNNCell


def memory_task_batch(batch_size, seq_len, num_symbols, device, generator):
    first = torch.randint(0, num_symbols, (batch_size,), generator=generator)
    # Symbol index `num_symbols` is the blank filler; only step 0 is informative.
    seq = torch.full((batch_size, seq_len), num_symbols, dtype=torch.long)
    seq[:, 0] = first
    x = torch.nn.functional.one_hot(seq, num_symbols + 1).float().to(device)
    y = first.to(device)  # label = the first symbol, seen seq_len steps ago
    return x, y


def train_model(name, model, args, device):
    generator = torch.Generator().manual_seed(42)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    final_acc = 0.0
    for step in range(1, args.steps + 1):
        x, y = memory_task_batch(args.batch_size, args.seq_len, args.num_symbols,
                                 device, generator)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_acc = (logits.argmax(1) == y).float().mean().item()
        if step % max(1, args.steps // 5) == 0:
            print(f"  [{name}] step {step:4d} | loss {loss.item():.4f} | acc {final_acc:.3f}")
    return final_acc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq_len", type=int, default=50)
    parser.add_argument("--num_symbols", type=int, default=8)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chance = 1.0 / args.num_symbols
    print(f"remember-the-first-symbol task: seq_len={args.seq_len}, "
          f"{args.num_symbols} symbols (chance accuracy = {chance:.3f}, "
          f"chance loss = {math.log(args.num_symbols):.3f})\n")

    results = {}
    for name, cell_cls in [("RNN ", ScratchRNNCell), ("LSTM", ScratchLSTMCell)]:
        torch.manual_seed(0)
        model = RecurrentClassifier(cell_cls(args.num_symbols + 1, args.hidden_size),
                                    args.hidden_size, args.num_symbols).to(device)
        print(f"training {name.strip()} ...")
        results[name] = train_model(name, model, args, device)
        print()

    print("final accuracy over the last training batch (higher is better):")
    for name, acc in results.items():
        verdict = "remembers across the sequence" if acc > 0.9 else "stuck near chance"
        print(f"  {name}: {acc:.3f}  ({verdict})")
    return results


if __name__ == "__main__":
    main()
