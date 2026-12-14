"""LoRA fine-tuning demo: adapt a pretrained GPT to a new text style by
training <5% of the parameters.

1. Pretrain the char-level GPT from src/gpt on the story corpus.
2. Freeze it, wrap the attention projections in LoRA adapters (B initialized
   to zero, so step 0 reproduces the pretrained model exactly).
3. Fine-tune ONLY the adapters on a different-style corpus (a ship's log).
4. Verify merge()/unmerge() change nothing numerically, and sample.

Usage (from repo root):
    python src/lora/train.py
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from gpt.model import GPT, GPTConfig
from gpt.train import CharData
from lora.model import apply_lora, trainable_breakdown
from utilities.toy_corpus import TINY_STORY

SHIPS_LOG = (
    "day 1: wind from the north, seas calm. crew in good spirits. heading south "
    "at six knots.\n"
    "day 2: wind rising, seas heavy. shortened sail at dusk. two barrels of "
    "water lost overboard.\n"
    "day 3: storm passed. sighted gulls at dawn, land expected soon. rationed "
    "biscuit and salted fish.\n"
    "day 4: made port at last light. hull sound, crew tired but well. cargo "
    "unloaded without loss.\n"
) * 2


def train_lm(model, data, steps, batch_size, block_size, lr, label):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    model.train()
    first_loss = last_loss = None
    for step in range(1, steps + 1):
        x, y = data.batch(batch_size, block_size)
        _, loss, _ = model(x, targets=y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        first_loss = first_loss if first_loss is not None else loss.item()
        last_loss = loss.item()
    print(f"  {label}: loss {first_loss:.3f} -> {last_loss:.3f} over {steps} steps")
    return last_loss


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain_steps", type=int, default=500)
    parser.add_argument("--lora_steps", type=int, default=800)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--block_size", type=int, default=64)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Shared char vocab across both corpora.
    full_data = CharData(TINY_STORY + SHIPS_LOG, device)
    story = CharData(TINY_STORY, device)
    story.stoi, story.itos = full_data.stoi, full_data.itos
    story.data = torch.tensor([full_data.stoi[c] for c in TINY_STORY], device=device)
    log = CharData(SHIPS_LOG, device)
    log.stoi, log.itos = full_data.stoi, full_data.itos
    log.data = torch.tensor([full_data.stoi[c] for c in SHIPS_LOG], device=device)

    config = GPTConfig(vocab_size=len(full_data.chars), block_size=args.block_size,
                       n_layer=4, n_embd=128)
    model = GPT(config).to(device)

    print("stage 1: pretraining on the story corpus")
    train_lm(model, story, args.pretrain_steps, 32, args.block_size, 3e-4, "pretrain")

    with torch.no_grad():
        x, y = log.batch(64, args.block_size)
        _, before_loss, _ = model(x, targets=y)
    print(f"  pretrained model's loss on the SHIP'S LOG corpus: {before_loss.item():.3f}")

    print(f"\nstage 2: LoRA fine-tuning on the ship's log (rank {args.rank})")
    adapters = apply_lora(model, target_names=("qkv", "proj"), r=args.rank)
    trainable, total = trainable_breakdown(model)
    print(f"  adapters on {len(adapters)} linear layers | trainable params: "
          f"{trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    train_lm(model, log, args.lora_steps, 32, args.block_size, 1e-3, "lora finetune")

    # merge/unmerge must be numerically transparent.
    model.eval()
    x, _ = log.batch(8, args.block_size)
    with torch.no_grad():
        out_unmerged, _, _ = model(x)
        for a in adapters:
            a.merge()
        out_merged, _, _ = model(x)
        max_diff = (out_unmerged - out_merged).abs().max().item()
    print(f"  max |logit diff| after merging adapters into the base weights: {max_diff:.2e}")

    prompt = torch.tensor([[full_data.stoi['d']]], device=device)
    gen = torch.Generator(device=device.type).manual_seed(7)
    out = model.generate(prompt, max_new_tokens=100, temperature=0.7, top_k=5,
                         generator=gen)
    print("\n--- sample from the LoRA-adapted model ---")
    print(full_data.decode(out[0]))


if __name__ == "__main__":
    main()
