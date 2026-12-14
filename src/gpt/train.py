"""Train a character-level GPT on the built-in story and sample from it.

Also sanity-checks the KV cache: generation with and without the cache must
produce identical tokens (same seed), the cached version just does less work.

Usage (from repo root):
    python src/gpt/train.py --steps 800
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from gpt.model import GPT, GPTConfig
from utilities.toy_corpus import TINY_STORY


class CharData:
    def __init__(self, text, device):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = dict(enumerate(self.chars))
        self.data = torch.tensor([self.stoi[c] for c in text], device=device)

    def batch(self, batch_size, block_size, generator=None):
        starts = torch.randint(len(self.data) - block_size - 1, (batch_size,),
                               generator=generator)
        x = torch.stack([self.data[s:s + block_size] for s in starts])
        y = torch.stack([self.data[s + 1:s + block_size + 1] for s in starts])
        return x, y

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = CharData(TINY_STORY, device)
    config = GPTConfig(vocab_size=len(data.chars), block_size=args.block_size,
                       n_layer=args.n_layer, n_embd=args.n_embd)
    model = GPT(config).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} params, "
          f"{len(data.chars)} char vocab")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    model.train()
    for step in range(1, args.steps + 1):
        x, y = data.batch(args.batch_size, args.block_size)
        _, loss, _ = model(x, targets=y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % max(1, args.steps // 6) == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    # Sample, and verify the KV cache changes nothing but the speed.
    # (Generation stays within block_size so cached/uncached see identical context.)
    prompt = torch.tensor([[data.stoi["t"]]], device=device)
    max_new = args.block_size - 8
    outputs = {}
    for use_cache in (True, False):
        gen = torch.Generator(device=device.type).manual_seed(123)
        start = time.perf_counter()
        out = model.generate(prompt.clone(), max_new_tokens=max_new, top_k=10,
                             use_kv_cache=use_cache, generator=gen)
        elapsed = time.perf_counter() - start
        outputs[use_cache] = out
        print(f"\n--- sample (kv_cache={use_cache}, {elapsed:.2f}s) ---")
        print(data.decode(out[0]))
    same = torch.equal(outputs[True], outputs[False])
    print(f"\nkv-cache output identical to full recompute: {same}")
    return same


if __name__ == "__main__":
    main()
