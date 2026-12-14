"""Train a small sparse Mixture-of-Experts LM and inspect expert utilization.

Trains the char-level MoE LM twice — with and without the Switch load-
balancing loss — and prints how many tokens each expert receives. Without the
auxiliary loss, routing drifts toward favored experts; with it, utilization
stays near-uniform. Default is Switch-style top-1 routing (where the effect
is clearest); pass --top_k 2 for Mixtral-style top-2.

Usage (from repo root):
    python src/mixture_of_experts/train.py --steps 400
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from gpt.train import CharData
from mixture_of_experts.model import MoELM
from utilities.toy_corpus import TINY_STORY


def run(aux_weight, args, data, device):
    torch.manual_seed(0)
    model = MoELM(vocab_size=len(data.chars), block_size=args.block_size,
                  num_experts=args.num_experts, top_k=args.top_k,
                  aux_weight=aux_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for step in range(1, args.steps + 1):
        x, y = data.batch(args.batch_size, args.block_size)
        _, loss, = model(x, targets=y)[:2]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % max(1, args.steps // 4) == 0:
            print(f"  step {step:4d} | loss {loss.item():.4f}")
    counts = model.expert_counts()
    total = counts[0].sum().item()
    print(f"  expert token share per layer (of {total} routed tokens in the last batch):")
    for i, c in enumerate(counts):
        shares = " ".join(f"{v / total:.2f}" for v in c.tolist())
        print(f"    layer {i}: [{shares}]")
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=1)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = CharData(TINY_STORY, device)

    print(f"MoE LM: {args.num_experts} experts, top-{args.top_k} routing\n")
    print("WITHOUT load-balancing loss (aux_weight = 0):")
    run(0.0, args, data, device)
    print("\nWITH load-balancing loss (aux_weight = 0.01):")
    run(0.01, args, data, device)


if __name__ == "__main__":
    main()
