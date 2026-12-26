"""Shared conventions for batch-first, right-padded sequence transduction."""

import torch
from torch import nn


def masked_softmax(scores, mask):
    """Normalize over visible keys only. An empty row gets zero weights."""
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    return scores.softmax(dim=-1).masked_fill(~mask, 0.0)


class Seq2Seq(nn.Module):
    """Subclasses encode once and predict the next token given a prefix and state."""

    @torch.no_grad()
    def generate(self, src, bos_id, eos_id, max_len):
        """Greedy decoding, excluding BOS, retaining EOS and padding finished rows."""
        if max_len < 0 or len({0, bos_id, eos_id}) != 3:
            raise ValueError(
                "Use nonnegative max_len and distinct PAD, BOS and EOS ids"
            )
        training = self.training
        self.eval()
        try:
            state = self.encode(src)
            prefix = src.new_full((src.size(0), 1), bos_id)
            finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
            for _ in range(max_len):
                logits, state = self.decode_step(prefix, state)
                logits[:, [0, bos_id]] = -torch.inf
                token = logits.argmax(-1).masked_fill(finished, 0)
                prefix = torch.cat((prefix, token[:, None]), dim=1)
                finished |= token == eos_id
                if finished.all():
                    break
            return prefix[:, 1:]
        finally:
            self.train(training)
