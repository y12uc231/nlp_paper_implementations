"""Sent-Debias (Liang et al., 2020), https://aclanthology.org/2020.acl-main.488/."""

import re

import torch


def contextualize(sentences, attributes):
    """Create matched tuples of sentences from one or more sets of attribute words.

    For example, attributes=[("he", "she"), ("man", "woman")]. Each occurrence
    yields a template, filled in attribute order. Preserve surrounding text and
    match whole words, including capitalized sentence-initial variants.
    """
    if not attributes or len(attributes[0]) < 2:
        raise ValueError("Expected attribute tuples of two or more words")
    patterns = []
    for words in attributes:
        if len(words) != len(attributes[0]) or not all(words):
            raise ValueError("Supply the same number of nonempty words per tuple")
        choices = "|".join(map(re.escape, words))
        patterns.append((re.compile(rf"\b(?:{choices})\b", re.IGNORECASE), words))

    contexts = {}
    for sentence in sentences:
        for pattern, words in patterns:
            for match in pattern.finditer(sentence):
                prefix, suffix = sentence[: match.start()], sentence[match.end() :]
                if match.group().isupper():
                    variants = [word.upper() for word in words]
                elif match.group().istitle():
                    variants = [word.title() for word in words]
                else:
                    variants = words
                contexts[tuple(prefix + word + suffix for word in variants)] = None
    return list(contexts)


@torch.no_grad()
def bias_subspace(embeddings, k=1):
    """Fit an orthonormal row basis [k, D] on [contexts, attributes, D].

    Equation 3 subtracts each attribute's own mean over contexts. Right singular
    vectors of the resulting matrix are the principal axes in embedding space.
    """
    if embeddings.ndim != 3 or min(embeddings.shape[:2]) < 2:
        raise ValueError("Need at least two contexts and two attributes")
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    samples = centered.flatten(0, 1)
    _, values, vectors = torch.linalg.svd(samples, full_matrices=False)
    tolerance = values[0] * max(samples.shape) * torch.finfo(values.dtype).eps
    if not 1 <= k <= int((values > tolerance).sum()):
        raise ValueError("k must be positive and cannot exceed the centered data rank")
    return vectors[:k].clone()


def neutralize(embeddings, basis):
    """Remove projections from representations intended to be attribute-neutral."""
    return embeddings - (embeddings @ basis.T) @ basis


def seat_effect_size(x, y, a, b):
    """Signed SEAT effect for target sets X,Y and attribute sets A,B.

    All inputs are [examples, D]. Divide by the population standard deviation
    across the union of target scores. The statistic is undefined if all
    associations are equal or if a sentence has zero norm.
    """

    def unit(rows):
        if rows.ndim != 2 or not len(rows):
            raise ValueError("Expected nonempty matrices of sentence vectors")
        norms = rows.norm(dim=1, keepdim=True)
        if (norms == 0).any():
            raise ValueError("Cosine similarity requires nonzero vectors")
        return rows / norms

    # Mean cosine difference is linear in the normalized attribute vectors.
    contrast = unit(a).mean(0) - unit(b).mean(0)
    sx, sy = unit(x) @ contrast, unit(y) @ contrast
    scale = torch.cat((sx, sy)).std(unbiased=False)
    if scale == 0:
        raise ValueError("SEAT is undefined for constant associations")
    return (sx.mean() - sy.mean()) / scale
