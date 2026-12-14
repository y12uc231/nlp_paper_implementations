"""DPO demo: align a tiny LM to prefer polite replies, with no reward model.

1. Pretrain a word-level GPT on a corpus where every prompt is followed by a
   RUDE reply 70% of the time and a POLITE one 30% of the time — so the base
   model's greedy reply is rude.
2. Freeze a reference copy. Train the policy with the DPO loss on preference
   pairs (chosen = polite, rejected = rude).
3. Report the implicit reward margin and the model's greedy replies before
   and after: they flip from a coin toss to consistently polite.

Usage (from repo root):
    python src/dpo/train.py --dpo_steps 150
"""
import argparse
import copy
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from dpo.model import completion_logprob, dpo_loss
from gpt.model import GPT, GPTConfig

THINGS = ["printer", "router", "laptop", "screen", "keyboard", "account"]
PROMPT = "how do i fix the {}"
POLITE = "i would be glad to help you with the {}"
RUDE = "that is your problem not mine go away"

PAD = 0


def build_vocab():
    words = set("<pad> <sep> <eos>".split())
    for thing in THINGS:
        for text in (PROMPT, POLITE):
            words.update(text.format(thing).split())
    words.update(RUDE.split())
    vocab = {"<pad>": PAD}
    for w in sorted(words - {"<pad>"}):
        vocab[w] = len(vocab)
    return vocab


def encode(text, vocab):
    return [vocab[w] for w in text.split()]


def make_sequences(vocab):
    """Returns per-thing (prompt_ids, polite_ids, rude_ids)."""
    data = []
    for thing in THINGS:
        prompt = encode(PROMPT.format(thing), vocab) + [vocab["<sep>"]]
        polite = encode(POLITE.format(thing), vocab) + [vocab["<eos>"]]
        rude = encode(RUDE, vocab) + [vocab["<eos>"]]
        data.append((prompt, polite, rude))
    return data


def pad_batch(rows, device):
    width = max(len(ids) for ids, _ in rows)
    out = torch.full((len(rows), width), PAD, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, (ids, completion_start) in enumerate(rows):
        out[i, :len(ids)] = torch.tensor(ids)
        mask[i, completion_start:len(ids)] = True
    return out.to(device), mask.to(device)


def pretrain(model, data, device, steps, batch_size, lr):
    rng = random.Random(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for step in range(1, steps + 1):
        rows = []
        for _ in range(batch_size):
            prompt, polite, rude = rng.choice(data)
            reply = rude if rng.random() < 0.7 else polite   # base model leans rude
            rows.append((prompt + reply, 0))
        tokens, _ = pad_batch(rows, device)
        logits, _, _ = model(tokens[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1),
            ignore_index=PAD)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


@torch.no_grad()
def greedy_reply(model, prompt_ids, vocab, device, max_len=12):
    inv = {i: w for w, i in vocab.items()}
    idx = torch.tensor([prompt_ids], device=device)
    words = []
    for _ in range(max_len):
        logits, _, _ = model(idx)
        token = logits[0, -1].argmax().item()
        if inv[token] == "<eos>":
            break
        words.append(inv[token])
        idx = torch.cat([idx, torch.tensor([[token]], device=device)], dim=1)
    return " ".join(words)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain_steps", type=int, default=400)
    parser.add_argument("--dpo_steps", type=int, default=150)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = build_vocab()
    data = make_sequences(vocab)
    config = GPTConfig(vocab_size=len(vocab), block_size=64, n_layer=2,
                       n_embd=128, dropout=0.0)
    policy = GPT(config).to(device)

    print("stage 1: pretraining on 70% rude / 30% polite replies")
    final = pretrain(policy, data, device, args.pretrain_steps, 32, 3e-4)
    print(f"  final LM loss {final:.3f}")
    print("\n  greedy replies BEFORE DPO:")
    for prompt, _, _ in data[:3]:
        print(f"    {greedy_reply(policy, prompt, vocab, device)!r}")

    print(f"\nstage 2: DPO (beta={args.beta}), reference model frozen")
    reference = copy.deepcopy(policy).eval()
    for p in reference.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    rng = random.Random(1)

    policy.train()
    for step in range(1, args.dpo_steps + 1):
        batch = [rng.choice(data) for _ in range(8)]
        chosen_rows = [(p + pol, len(p)) for p, pol, _ in batch]
        rejected_rows = [(p + rud, len(p)) for p, _, rud in batch]
        chosen_tokens, chosen_mask = pad_batch(chosen_rows, device)
        rejected_tokens, rejected_mask = pad_batch(rejected_rows, device)

        policy_chosen = completion_logprob(policy, chosen_tokens, chosen_mask)
        policy_rejected = completion_logprob(policy, rejected_tokens, rejected_mask)
        with torch.no_grad():
            ref_chosen = completion_logprob(reference, chosen_tokens, chosen_mask)
            ref_rejected = completion_logprob(reference, rejected_tokens, rejected_mask)

        loss, chosen_r, rejected_r = dpo_loss(policy_chosen, policy_rejected,
                                              ref_chosen, ref_rejected, args.beta)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % max(1, args.dpo_steps // 5) == 0:
            margin = (chosen_r - rejected_r).mean().item()
            print(f"  step {step:3d} | dpo loss {loss.item():.4f} "
                  f"| implicit reward margin {margin:+.3f}")

    print("\n  greedy replies AFTER DPO:")
    policy.eval()
    for prompt, _, _ in data[:3]:
        print(f"    {greedy_reply(policy, prompt, vocab, device)!r}")


if __name__ == "__main__":
    main()
