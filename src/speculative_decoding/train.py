"""Speculative decoding demo: a 1-layer draft model speeds up a 6-layer target.

1. Train a 6-layer target GPT and a 1-layer draft GPT on the same text.
2. Generate with plain autoregressive sampling vs speculative decoding and
   compare target-model forward passes per token.
3. Verify the exactness theorem empirically: the distribution of the next
   token under speculative decoding matches the target model's own
   distribution (total variation distance ~ sampling noise).

Usage (from repo root):
    python src/speculative_decoding/train.py
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from gpt.model import GPT, GPTConfig
from gpt.train import CharData
from speculative_decoding.speculative import (autoregressive_generate,
                                              speculative_generate)
from utilities.toy_corpus import TINY_STORY


def train_lm(model, data, steps, label, device, lr=3e-4):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for step in range(1, steps + 1):
        x, y = data.batch(32, model.config.block_size)
        _, loss, _ = model(x, targets=y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"  {label}: final loss {loss.item():.3f} "
          f"({sum(p.numel() for p in model.parameters()):,} params)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=120)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = CharData(TINY_STORY, device)

    print("training target (6 layers) and draft (1 layer) on the same corpus")
    target = GPT(GPTConfig(vocab_size=len(data.chars), block_size=256,
                           n_layer=6, n_embd=128)).to(device)
    draft = GPT(GPTConfig(vocab_size=len(data.chars), block_size=256,
                          n_layer=1, n_embd=64, n_head=2)).to(device)
    train_lm(target, data, args.steps, "target", device)
    train_lm(draft, data, args.steps, "draft ", device)

    prompt = torch.tensor([[data.stoi["o"]]], device=device)

    gen = torch.Generator().manual_seed(42)
    _, base_stats = autoregressive_generate(target, prompt.clone(),
                                            args.max_new_tokens, generator=gen)
    gen = torch.Generator().manual_seed(42)
    out, spec_stats = speculative_generate(target, draft, prompt.clone(),
                                           args.max_new_tokens,
                                           gamma=args.gamma, generator=gen)
    print(f"\nplain sampling    : {base_stats['target_calls']} target calls "
          f"for {args.max_new_tokens} tokens")
    print(f"speculative (g={args.gamma}) : {spec_stats['target_calls']} target calls "
          f"for {spec_stats['tokens']} tokens "
          f"| acceptance rate {spec_stats['acceptance_rate']:.2f} "
          f"| {spec_stats['tokens_per_target_call']:.2f} tokens/call")
    print("\n--- speculative sample ---")
    print(data.decode(out[0]))

    # Exactness check: empirical next-token distribution from speculative
    # decoding vs the target's exact distribution.
    print("\nexactness check (2000 single-token generations):")
    with torch.no_grad():
        logits, _, _ = target(prompt)
        exact = torch.softmax(logits[0, -1], dim=-1)
    counts = torch.zeros_like(exact)
    gen = torch.Generator().manual_seed(7)
    for _ in range(2000):
        out, _ = speculative_generate(target, draft, prompt.clone(), 1,
                                      gamma=args.gamma, generator=gen)
        counts[out[0, -1]] += 1
    empirical = counts / counts.sum()
    tv = 0.5 * (empirical - exact).abs().sum().item()
    print(f"  total variation distance (empirical vs target): {tv:.4f} "
          f"(~sampling noise for 2000 draws)")
    return tv


if __name__ == "__main__":
    main()
