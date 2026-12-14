"""Towards Debiasing Sentence Representations (Liang et al., ACL 2020).

Paper: https://aclanthology.org/2020.acl-main.488/
       http://www.cs.cmu.edu/~pliang/papers/acl2020_debiasing.pdf

Sent-Debias extends Hard-Debias (Bolukbasi et al., 2016) from word vectors to
SENTENCE representations:

1. Take naturally contrastive word pairs along the bias attribute
   (he/she, man/woman, ...) and slot them into many diverse sentence
   templates, producing paired sentence representations that differ only in
   the bias attribute.
2. Estimate the bias subspace: center each pair, stack the residuals, and
   take the top-k principal components.
3. Debias any sentence representation h by removing its projection onto that
   subspace:  h_debiased = h - sum_k <h, v_k> v_k.
"""
import torch


def estimate_bias_subspace(pair_reps, k=1):
    """pair_reps: (num_pairs, 2, dim) sentence representations of contrast pairs.

    Following Hard-Debias/Sent-Debias: each pair is centered around its own
    mean, the residuals are stacked, and PCA (via SVD) gives the top-k bias
    directions. Returns (k, dim) with orthonormal rows.
    """
    centered = pair_reps - pair_reps.mean(dim=1, keepdim=True)   # (P, 2, D)
    residuals = centered.reshape(-1, pair_reps.size(-1))          # (2P, D)
    # Principal components of the residuals = right singular vectors.
    _, _, vt = torch.linalg.svd(residuals, full_matrices=False)
    return vt[:k]                                                 # (k, D)


def remove_bias(reps, bias_subspace):
    """Project out the bias subspace. reps: (..., dim); bias_subspace: (k, dim)."""
    coeffs = reps @ bias_subspace.T                # (..., k)
    return reps - coeffs @ bias_subspace


def association_gap(target_rep, attr_rep_a, attr_rep_b):
    """SEAT-style association: cos(target, A) - cos(target, B)."""
    cos = torch.nn.functional.cosine_similarity
    return (cos(target_rep, attr_rep_a, dim=-1)
            - cos(target_rep, attr_rep_b, dim=-1))
