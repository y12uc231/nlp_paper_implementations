"""Train the Transformer (Vaswani et al., 2017) on a toy sequence task,
with the paper's label smoothing and Noam warmup schedule.

Task: "translate" a sequence of digit words into the same digits reversed and
shifted by one (e.g. "two nine four" -> "five zero three" reversed =
"five zero three"[::-1]...). Concretely: output[i] = (input[len-1-i] + 1) % 10.
The mapping forces the decoder to use cross-attention (reversal) and the
output embedding (shift), so getting ~100% accuracy requires every part of
the architecture to work.

Usage (from repo root):
    python src/transformer/train.py --steps 1500
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from transformer.model import Transformer

DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
PAD, BOS, EOS = 0, 1, 2
VOCAB = {w: i + 3 for i, w in enumerate(DIGITS)}
VOCAB_SIZE = len(VOCAB) + 3
INV_VOCAB = {i: w for w, i in VOCAB.items()}


class NoamSchedule:
    """lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)   (paper sec. 5.3)."""

    def __init__(self, optimizer, d_model, warmup=400, factor=1.0):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup = warmup
        self.factor = factor
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.factor * self.d_model ** -0.5 * min(
            self.step_num ** -0.5, self.step_num * self.warmup ** -1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        return lr


class LabelSmoothingLoss(nn.Module):
    """Cross entropy against a smoothed target distribution (paper sec. 5.4)."""

    def __init__(self, vocab_size, pad_idx, smoothing=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.smoothing = smoothing

    def forward(self, logits, target):
        """logits: (N, V), target: (N,)."""
        log_probs = torch.log_softmax(logits, dim=-1)
        true_dist = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 2))
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        true_dist[:, self.pad_idx] = 0.0
        mask = target != self.pad_idx
        loss = -(true_dist * log_probs).sum(dim=1)
        return loss[mask].mean()


def sample_batch(batch_size, device, rng, min_len=3, max_len=8):
    length = rng.randint(min_len, max_len)
    digits = [[rng.randrange(10) for _ in range(length)] for _ in range(batch_size)]
    src = torch.tensor([[VOCAB[DIGITS[d]] for d in row] for row in digits], device=device)
    out_digits = [[(d + 1) % 10 for d in reversed(row)] for row in digits]
    tgt = [[VOCAB[DIGITS[d]] for d in row] for row in out_digits]
    tgt_in = torch.tensor([[BOS] + row for row in tgt], device=device)
    tgt_out = torch.tensor([row + [EOS] for row in tgt], device=device)
    return src, tgt_in, tgt_out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=200)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Transformer(VOCAB_SIZE, VOCAB_SIZE, d_model=args.d_model,
                        num_heads=args.num_heads, num_layers=args.num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    schedule = NoamSchedule(optimizer, args.d_model, warmup=args.warmup)
    criterion = LabelSmoothingLoss(VOCAB_SIZE, PAD)

    model.train()
    for step in range(1, args.steps + 1):
        src, tgt_in, tgt_out = sample_batch(args.batch_size, device, rng)
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        lr = schedule.step()
        if step % max(1, args.steps // 8) == 0:
            acc = (logits.argmax(-1) == tgt_out).float().mean().item()
            print(f"step {step:4d} | loss {loss.item():.4f} | token acc {acc:.3f} | lr {lr:.5f}")

    # Evaluate exact-sequence accuracy with greedy decoding.
    model.eval()
    correct, total = 0, 0
    for _ in range(20):
        src, _, tgt_out = sample_batch(16, device, rng)
        pred = model.greedy_decode(src, BOS, EOS, max_len=tgt_out.size(1))
        want = tgt_out[:, :-1]  # drop EOS
        if pred.size(1) >= want.size(1):
            correct += (pred[:, :want.size(1)] == want).all(dim=1).sum().item()
        total += src.size(0)
    print(f"\ngreedy decode exact-match accuracy: {correct / total:.3f}")

    src, _, _ = sample_batch(1, device, rng)
    pred = model.greedy_decode(src, BOS, EOS)
    print("source    :", " ".join(INV_VOCAB[int(t)] for t in src[0]))
    print("predicted :", " ".join(INV_VOCAB.get(int(t), "<eos>") for t in pred[0]))
    return correct / total


if __name__ == "__main__":
    main()
