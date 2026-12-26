import torch

from experiments.recall import samples
from experiments.sentiment import split_reviews, word_inputs


def test_review_splits_stratify_and_deduplicate_before_training():
    rows = [
        (source, f"review {source} {i}", i % 2) for source in "ab" for i in range(20)
    ]
    train, test = split_reviews(rows * 2)
    assert (train, test) == split_reviews(rows)
    assert len(train) == 32 and len(test) == 8
    assert sum(y for _, y in test) == 4
    assert not set(train) & set(test)
    inputs, size = word_inputs([("a great book", 1)], ["a great book", "an unknown"])
    assert size == 5
    assert inputs[1].tolist() == [1, 1, 0]


def test_recall_target_is_first_token_and_distractors_are_disjoint():
    ids, labels = samples(64, 40, torch.Generator().manual_seed(7))
    assert ids.shape == (64, 41)
    assert ids[:, 0].eq(labels + 1).all()
    assert set(labels.tolist()) == set(range(4))
    assert ids[:, 1:].min() >= 5 and ids[:, 1:].max() <= 12
