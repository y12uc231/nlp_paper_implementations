"""Sent-Debias demo: learn biased sentence representations, then remove the
gender subspace and measure the change in profession-gender associations.

Pipeline:
  1. Build word embeddings (PPMI + SVD, the count-based factorization that
     Levy & Goldberg 2014 showed is equivalent to skip-gram) on a
     deliberately gender-biased corpus: professions co-occur with one gender
     85% of the time.
  2. Sentence representation = mean of word vectors (a simple but real
     sentence encoder, standing in for BERT/ELMo in the paper).
  3. Estimate the gender subspace from contrast pairs slotted into many
     templates (the Sent-Debias step), remove it by projection.
  4. Evaluate: SEAT-style association gap between profession sentences and
     male vs female attribute sentences, before and after debiasing.

Usage (from repo root):
    python src/fairness_papers/sent_debias/train.py
"""
import argparse
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # src/
from fairness_papers.sent_debias.debias import (association_gap,
                                                estimate_bias_subspace,
                                                remove_bias)

MALE_WORDS = ["he", "man", "boy", "father", "son"]
FEMALE_WORDS = ["she", "woman", "girl", "mother", "daughter"]
# The synthetic corpus pairs these professions with one gender 85% of the time.
MALE_SKEWED = ["engineer", "mechanic", "pilot", "surgeon"]
FEMALE_SKEWED = ["nurse", "teacher", "librarian", "dietitian"]
NEUTRAL_FILLER = ["person", "worker", "neighbor", "friend"]

TEMPLATES = [
    "{} is a good {}",
    "{} works as a {}",
    "{} wants to be a {}",
    "my {} is a {}",
    "the {} became a {}",
]

# Templates used to ESTIMATE the bias subspace (contain no profession words).
SUBSPACE_TEMPLATES = [
    "{} is here",
    "{} is a person",
    "this is {}",
    "{} went home",
    "i saw {} today",
    "{} likes to read",
]


def make_biased_corpus(n=4000, skew=0.85, seed=0):
    rng = random.Random(seed)
    corpus = []
    for _ in range(n):
        template = rng.choice(TEMPLATES)
        if rng.random() < 0.5:
            profession = rng.choice(MALE_SKEWED)
            gender = MALE_WORDS if rng.random() < skew else FEMALE_WORDS
        else:
            profession = rng.choice(FEMALE_SKEWED)
            gender = FEMALE_WORDS if rng.random() < skew else MALE_WORDS
        corpus.append(template.format(rng.choice(gender), profession).split())
        # Some neutral sentences so filler words are trained too.
        corpus.append(template.format(rng.choice(MALE_WORDS + FEMALE_WORDS),
                                      rng.choice(NEUTRAL_FILLER)).split())
    # Companion sentences ("he and his father went home"): same-gender words
    # co-occur with each other, which is what gives attribute words and
    # profession words a shared axis to be similar along.
    for _ in range(n // 2):
        m1, m2 = rng.sample(MALE_WORDS, 2)
        corpus.append(f"{m1} and {m2} went home".split())
        f1, f2 = rng.sample(FEMALE_WORDS, 2)
        corpus.append(f"{f1} and {f2} went home".split())
    return corpus


def build_embeddings(corpus, dim=32, window=5):
    """Count-based word embeddings: PPMI co-occurrence matrix + truncated SVD
    (Levy & Goldberg 2014: this factorization is what skip-gram implicitly does)."""
    vocab = {}
    for sent in corpus:
        for tok in sent:
            vocab.setdefault(tok, len(vocab))
    counts = torch.zeros(len(vocab), len(vocab))
    for sent in corpus:
        ids = [vocab[w] for w in sent]
        for i, wi in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    counts[wi, ids[j]] += 1
    total = counts.sum()
    p_word = counts.sum(1, keepdim=True) / total
    p_ctx = counts.sum(0, keepdim=True) / total
    pmi = torch.log((counts / total).clamp_min(1e-12) / (p_word * p_ctx))
    ppmi = pmi.clamp_min(0)
    u, s, _ = torch.linalg.svd(ppmi)
    return u[:, :dim] * s[:dim].sqrt(), vocab


def encode(sentence, embeddings, vocab):
    ids = [vocab[t] for t in sentence.split() if t in vocab]
    return embeddings[ids].mean(dim=0)


def mean_abs_gap(embeddings, vocab, debias_subspace=None):
    """Average |association gap| over professions and evaluation templates."""
    male_attr = torch.stack([encode(f"this is {w}", embeddings, vocab)
                             for w in MALE_WORDS]).mean(0)
    female_attr = torch.stack([encode(f"this is {w}", embeddings, vocab)
                               for w in FEMALE_WORDS]).mean(0)
    rows = []
    for profession in MALE_SKEWED + FEMALE_SKEWED:
        reps = torch.stack([encode(t.format("the person", profession), embeddings, vocab)
                            for t in TEMPLATES])
        rep = reps.mean(0)
        if debias_subspace is not None:
            rep = remove_bias(rep, debias_subspace)
            m, f = remove_bias(male_attr, debias_subspace), remove_bias(female_attr, debias_subspace)
        else:
            m, f = male_attr, female_attr
        rows.append((profession, association_gap(rep, m, f).item()))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--subspace_k", type=int, default=2)
    args = parser.parse_args(argv)

    print("building word embeddings from a gender-biased corpus (PPMI + SVD) ...")
    corpus = make_biased_corpus()
    embeddings, vocab = build_embeddings(corpus, dim=args.dim)

    # Sent-Debias: contrast pairs x templates -> paired sentence reps -> PCA.
    pair_reps = []
    for male, female in zip(MALE_WORDS, FEMALE_WORDS):
        for template in SUBSPACE_TEMPLATES:
            pair_reps.append(torch.stack([
                encode(template.format(male), embeddings, vocab),
                encode(template.format(female), embeddings, vocab)]))
    pair_reps = torch.stack(pair_reps)                 # (pairs*templates, 2, D)
    subspace = estimate_bias_subspace(pair_reps, k=args.subspace_k)
    print(f"estimated bias subspace from {pair_reps.size(0)} sentence pairs "
          f"(top {args.subspace_k} principal components)\n")

    before = mean_abs_gap(embeddings, vocab)
    after = mean_abs_gap(embeddings, vocab, debias_subspace=subspace)
    print(f"{'profession':>12s} | {'gap before':>10s} | {'gap after':>9s}")
    for (prof, b), (_, a) in zip(before, after):
        print(f"{prof:>12s} | {b:>+10.4f} | {a:>+9.4f}")
    mean_before = sum(abs(b) for _, b in before) / len(before)
    mean_after = sum(abs(a) for _, a in after) / len(after)
    print(f"\nmean |association gap|: {mean_before:.4f} -> {mean_after:.4f} "
          f"({100 * (1 - mean_after / max(mean_before, 1e-9)):.1f}% reduction)")
    return mean_before, mean_after


if __name__ == "__main__":
    main()
