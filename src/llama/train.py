"""Train a character-level LLaMA-architecture LM on the built-in story.

Also prints the KV-cache saving from grouped-query attention and verifies the
RoPE relative-position property numerically.

Usage (from repo root):
    python src/llama/train.py --steps 600
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from gpt.train import CharData
from llama.model import Llama, LlamaConfig, apply_rope, precompute_rope
from utilities.toy_corpus import TINY_STORY


def check_rope_relative_property():
    """Attention score between RoPE'd q_m and k_n must depend only on (m - n):
    <R_m q, R_n k> == <R_{m+s} q, R_{n+s} k> for any shift s."""
    torch.manual_seed(0)
    head_dim, max_len = 16, 64
    cos, sin = precompute_rope(head_dim, max_len)
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)
    scores = []
    for m, n in [(5, 3), (25, 23), (60, 58)]:   # same offset m - n = 2
        qm = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
        kn = apply_rope(k, cos[n:n + 1], sin[n:n + 1])
        scores.append((qm * kn).sum().item())
    spread = max(scores) - min(scores)
    print(f"RoPE check: q.k at offsets (5,3), (25,23), (60,58) -> "
          f"{[f'{s:.6f}' for s in scores]} (spread {spread:.2e})")
    return spread < 1e-4


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert check_rope_relative_property(), "RoPE relative-position property violated"

    data = CharData(TINY_STORY, device)
    config = LlamaConfig(vocab_size=len(data.chars), block_size=args.block_size)
    model = Llama(config).to(device)
    kv_full = config.n_head * (config.n_embd // config.n_head)
    kv_gqa = config.n_kv_head * (config.n_embd // config.n_head)
    print(f"{sum(p.numel() for p in model.parameters()):,} params | "
          f"GQA: {config.n_head} query heads share {config.n_kv_head} KV heads "
          f"-> KV cache is {kv_gqa}/{kv_full} = {kv_gqa / kv_full:.0%} of MHA's")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    model.train()
    for step in range(1, args.steps + 1):
        x, y = data.batch(args.batch_size, args.block_size)
        _, loss = model(x, targets=y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % max(1, args.steps // 6) == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    prompt = torch.tensor([[data.stoi["t"]]], device=device)
    gen = torch.Generator(device=device.type).manual_seed(123)
    out = model.generate(prompt, max_new_tokens=150, temperature=0.7, top_k=5,
                         generator=gen)
    print("\n--- sample ---")
    print(data.decode(out[0]))


if __name__ == "__main__":
    main()
