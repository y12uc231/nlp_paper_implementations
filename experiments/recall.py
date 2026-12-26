"""A paired, delayed-recall experiment for the vanilla RNN and LSTM."""

import argparse
import json
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from src.lstm_LM import RNNLanguageModel


def samples(count, delay, rng):
    """The first token (1..4) is the answer. Distractors (5..12) are iid."""
    target = torch.randint(4, (count,), generator=rng)
    noise = torch.randint(5, 13, (count, delay), generator=rng)
    return torch.cat([target[:, None] + 1, noise], dim=1), target


def trial(cell, delay, seed, steps, device):
    # Widths approximately match the number of trainable parameters.
    chrono = cell == "lstm-long"
    torch.manual_seed(seed)
    model = RNNLanguageModel(
        13,
        embed_size=12,
        hidden_size=38 if cell == "rnn" else 16,
        cell="lstm" if chrono else cell,
    ).to(device)
    if chrono:
        # sigmoid(log(delay)) = delay/(1 + delay), so the direct memory
        # path retains roughly 1/e after "delay" steps at initialization.
        gates = model.recurrent.cells[0].gates
        torch.nn.init.constant_(gates.bias.chunk(4)[1], math.log(max(1, delay)))
    model.fc = torch.nn.Linear(model.recurrent.output_size, 4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # A separate generator gives both models exactly the same examples.
    rng = torch.Generator().manual_seed(seed)
    inputs, labels = samples(steps * 64 + 2048, delay, rng)
    inputs, labels = inputs.to(device), labels.to(device)
    for i in range(steps):
        batch = slice(i * 64, (i + 1) * 64)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(inputs[batch])
        loss = F.cross_entropy(logits[:, -1], labels[batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = model(inputs[-2048:])[0][:, -1]
        accuracy = (scores.argmax(-1) == labels[-2048:]).float().mean().item()
    return {
        "cell": cell,
        "delay": delay,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_steps": steps,
        "test_accuracy": accuracy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--delays", type=int, nargs="+", default=[3, 20, 40, 60])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    args = parser.parse_args()
    if args.steps < 1 or min(args.delays) < 0:
        parser.error("use positive steps and nonnegative delays")
    torch.set_num_threads(1)
    start = perf_counter()
    results = []
    for delay in args.delays:
        for cell in ("rnn", "lstm", "lstm-long"):
            for seed in args.seeds:
                result = trial(cell, delay, seed, args.steps, args.device)
                results.append(result)
                print(json.dumps(result), flush=True)
    for delay in args.delays:
        for cell in ("rnn", "lstm", "lstm-long"):
            values = [
                r["test_accuracy"]
                for r in results
                if r["cell"] == cell and r["delay"] == delay
            ]
            print(f"delay={delay} {cell} mean accuracy={sum(values) / len(values):.2%}")
    print(f"{args.device} elapsed={perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
