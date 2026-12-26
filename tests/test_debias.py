import pytest
import torch

from src.fairness_papers import (
    bias_subspace,
    contextualize,
    neutralize,
    seat_effect_size,
)


def test_contextualize_matches_whole_words_and_preserves_attribute_order():
    sentences = ["She passed the shelf.", "He passed the shelf.", "A man sat."]
    assert contextualize(sentences, [("he", "she"), ("man", "woman")]) == [
        ("He passed the shelf.", "She passed the shelf."),
        ("A man sat.", "A woman sat."),
    ]
    assert contextualize(["the second"], [("first", "second", "third")]) == [
        ("the first", "the second", "the third")
    ]


def test_center_each_attribute_over_contexts_before_pca():
    # The large offsets on coordinate 2 cancel only with per-attribute centering.
    samples = torch.tensor(
        [
            [[-2.0, 10.0, 0.0], [2.0, -10.0, 0.0]],
            [[0.0, 10.0, 0.0], [0.0, -10.0, 0.0]],
            [[2.0, 10.0, 0.0], [-2.0, -10.0, 0.0]],
        ]
    )
    basis = bias_subspace(samples)
    torch.testing.assert_close(basis.abs(), torch.tensor([[1.0, 0.0, 0.0]]))
    torch.testing.assert_close(
        neutralize(torch.tensor([4.0, 5.0, 6.0]), basis), torch.tensor([0.0, 5.0, 6.0])
    )
    with pytest.raises(ValueError, match="rank"):
        bias_subspace(samples, k=2)


def test_multiclass_subspace_projection_is_orthogonal_and_idempotent():
    contexts = torch.randn(10, 3, 6, dtype=torch.float64)
    basis = bias_subspace(contexts, k=2)
    torch.testing.assert_close(basis @ basis.T, torch.eye(2, dtype=torch.float64))
    test = torch.randn(5, 6, dtype=torch.float64)
    result = neutralize(test, basis)
    torch.testing.assert_close(result @ basis.T, torch.zeros(5, 2, dtype=torch.float64))
    torch.testing.assert_close(neutralize(result, basis), result)


def test_seat_effect_size_known_cosines_and_undefined_variance():
    a = torch.tensor([[2.0, 0.0]])
    b = torch.tensor([[-1.0, 0.0]])
    x = torch.tensor([[1.0, 0.0], [0.0, 3.0]])
    y = torch.tensor([[-5.0, 0.0], [0.0, 1.0]])
    # Scores [2, 0, -2, 0], mean difference 2, population SD sqrt(2).
    assert seat_effect_size(x, y, a, b).item() == pytest.approx(2**0.5)
    assert seat_effect_size(y, x, a, b).item() == pytest.approx(-(2**0.5))
    with pytest.raises(ValueError, match="constant"):
        seat_effect_size(x, y, a, a)
