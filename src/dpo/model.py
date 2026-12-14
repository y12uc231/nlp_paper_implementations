"""Direct Preference Optimization (Rafailov et al., 2023).

Paper: https://arxiv.org/abs/2305.18290

RLHF fine-tunes a policy against a learned reward model with PPO. DPO's
insight: the RLHF objective has a closed-form optimal policy, and inverting it
lets the reward be expressed in terms of the policy itself:

    r(x, y) = beta * log( pi(y|x) / pi_ref(y|x) )  + const

Plugging this "implicit reward" into the Bradley-Terry preference likelihood
gives a simple classification loss over preference pairs (y_w preferred,
y_l rejected) — no reward model, no RL:

    L = -log sigmoid( beta * [ (log pi(y_w|x) - log pi_ref(y_w|x))
                             - (log pi(y_l|x) - log pi_ref(y_l|x)) ] )
"""
import torch
import torch.nn.functional as F


def completion_logprob(model, tokens, completion_mask):
    """Sum of per-token log p(token | prefix) over completion positions.

    tokens: (B, T) full sequences (prompt + completion).
    completion_mask: (B, T) True where the token is part of the completion.
    """
    logits, _, _ = model(tokens[:, :-1])
    log_probs = F.log_softmax(logits, dim=-1)
    token_logp = log_probs.gather(2, tokens[:, 1:].unsqueeze(2)).squeeze(2)  # (B, T-1)
    return (token_logp * completion_mask[:, 1:]).sum(dim=1)


def dpo_loss(policy_chosen_logp, policy_rejected_logp,
             ref_chosen_logp, ref_rejected_logp, beta=0.1):
    """Returns (loss, chosen_rewards, rejected_rewards) — rewards are the
    implicit beta * log(pi/pi_ref) terms, useful for monitoring."""
    chosen_rewards = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_rewards = beta * (policy_rejected_logp - ref_rejected_logp)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards.detach(), rejected_rewards.detach()
