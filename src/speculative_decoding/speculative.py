"""Fast Inference from Transformers via Speculative Decoding
(Leviathan, Kalman & Matias, 2023).

Papers:
  - https://arxiv.org/abs/2211.17192
  - Chen et al., 2023 (concurrent): https://arxiv.org/abs/2302.01318

A small DRAFT model proposes gamma tokens autoregressively; the large TARGET
model scores all of them in ONE forward pass. Each proposal x with draft
probability q(x) and target probability p(x) is accepted with probability
min(1, p(x)/q(x)). On the first rejection, the token is resampled from the
residual distribution norm(max(p - q, 0)). If all gamma are accepted, a bonus
token is sampled from the target's distribution at the next position.

The key theorem: the output distribution is EXACTLY the target model's — the
draft model only changes how many target forward passes are needed, never
what gets sampled.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def speculative_generate(target, draft, idx, max_new_tokens, gamma=4,
                         temperature=1.0, generator=None):
    """idx: (1, T) prompt. Returns (tokens, stats dict).

    Assumes prompt + generated tokens fit in both models' block_size.
    """
    target.eval()
    draft.eval()
    stats = {"target_calls": 0, "proposed": 0, "accepted": 0, "tokens": 0}

    def probs_from(logits):
        return F.softmax(logits / max(temperature, 1e-8), dim=-1)

    while stats["tokens"] < max_new_tokens:
        prefix_len = idx.size(1)
        # 1. Draft proposes gamma tokens, recording its probability for each.
        draft_idx = idx
        draft_probs = []
        for _ in range(gamma):
            logits, _, _ = draft(draft_idx)
            q = probs_from(logits[:, -1])
            token = torch.multinomial(q, 1, generator=generator)
            draft_probs.append(q)
            draft_idx = torch.cat([draft_idx, token], dim=1)

        # 2. Target scores all proposals in a single forward pass.
        logits, _, _ = target(draft_idx)
        stats["target_calls"] += 1
        # p_dists[i] = target distribution for the token at prefix_len + i.
        p_dists = [probs_from(logits[:, prefix_len - 1 + i]) for i in range(gamma + 1)]

        # 3. Accept/reject each proposal in order.
        accepted_tokens = []
        rejected = False
        for i in range(gamma):
            token = draft_idx[0, prefix_len + i]
            p, q = p_dists[i][0, token], draft_probs[i][0, token]
            stats["proposed"] += 1
            u = torch.rand(1, generator=generator).item()
            if u < (p / q).clamp(max=1.0).item():
                accepted_tokens.append(token.view(1, 1))
                stats["accepted"] += 1
            else:
                # Resample from the residual distribution norm(max(p - q, 0)).
                residual = (p_dists[i] - draft_probs[i]).clamp(min=0)
                residual = residual / residual.sum(dim=-1, keepdim=True)
                token = torch.multinomial(residual, 1, generator=generator)
                accepted_tokens.append(token)
                rejected = True
                break
        if not rejected:
            # All gamma accepted: free bonus token from the target.
            bonus = torch.multinomial(p_dists[gamma], 1, generator=generator)
            accepted_tokens.append(bonus)

        new = torch.cat(accepted_tokens, dim=1)
        new = new[:, :max_new_tokens - stats["tokens"]]
        idx = torch.cat([idx, new], dim=1)
        stats["tokens"] += new.size(1)

    stats["acceptance_rate"] = stats["accepted"] / max(stats["proposed"], 1)
    stats["tokens_per_target_call"] = stats["tokens"] / stats["target_calls"]
    return idx, stats


@torch.no_grad()
def autoregressive_generate(model, idx, max_new_tokens, temperature=1.0,
                            generator=None):
    """Plain sampling baseline: one target forward pass per token."""
    model.eval()
    calls = 0
    for _ in range(max_new_tokens):
        logits, _, _ = model(idx)
        calls += 1
        probs = F.softmax(logits[:, -1] / max(temperature, 1e-8), dim=-1)
        token = torch.multinomial(probs, 1, generator=generator)
        idx = torch.cat([idx, token], dim=1)
    return idx, {"target_calls": calls}
