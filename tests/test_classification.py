import pytest
import torch
from torch import nn

from src.classification import ALPHABET, CharacterCNN, TextCNN, encode_characters


def test_word_pooling_ignores_partial_and_padding_windows():
    model = TextCNN(4, 2, embedding_dim=1, widths=(2,), filters=1, dropout=0)
    with torch.no_grad():
        model.embedding.weight[:, 0] = torch.tensor([0, 1, 4, 9])
        model.convs[0].weight[0, 0] = torch.tensor([2, -1])
        model.convs[0].bias.zero_()
        model.classifier.weight.fill_(1)
        model.classifier.bias.zero_()
    # max(relu(2*4-1), relu(2*1-9))=7. Including (9,0) would give 18.
    ids = torch.tensor([[2, 1, 3, 0, 0], [2, 0, 0, 0, 0]])
    torch.testing.assert_close(model(ids), torch.tensor([[7.0, 7.0], [8.0, 8.0]]))
    torch.testing.assert_close(model(ids[:1, :3]), model(ids)[:1])
    torch.testing.assert_close(model(ids[1:, :1]), model(ids)[1:])


def test_multichannel_freezes_one_copy_and_constrains_classifier():
    matrix = torch.randn(6, 5)
    model = TextCNN(6, 3, vectors=matrix, multichannel=True, dropout=0)
    model(torch.tensor([[2, 1, 3, 4]])).sum().backward()
    assert model.frozen.weight.grad is None
    assert model.embedding.weight.grad.abs().sum() > 0
    assert model.frozen.weight.data_ptr() != model.embedding.weight.data_ptr()
    assert not TextCNN(6, 3, vectors=matrix, static=True).embedding.weight.requires_grad
    model.constrain_weights(0.01)
    assert torch.all(model.classifier.weight.norm(dim=1) <= 0.010001)


def test_reverse_character_encoding_and_truncation():
    assert len(ALPHABET) == len(set(ALPHABET)) == 70
    assert encode_characters(["A b", "c", "abca", ""], 3, "abc").tolist() == [
        [2, 0, 1],
        [3, 0, 0],
        [1, 3, 2],
        [0, 0, 0],
    ]


def test_character_architecture_and_gradient():
    with pytest.raises(ValueError):
        CharacterCNN(2, length=122, channels=4)
    model = CharacterCNN(2, channels=12, hidden=16, dropout=0)
    assert model.classifier[0].in_features == 34 * 12
    assert [m.kernel_size[0] for m in model.features if isinstance(m, nn.Conv1d)] == [
        7,
        7,
        3,
        3,
        3,
        3,
    ]
    scores = model(encode_characters(["a great story", "a very poor movie"]))
    assert scores.shape == (2, 2)
    scores.sum().backward()
    assert model.features[0].weight.grad.abs().sum() > 0


def test_character_batch_norm_is_opt_in_and_precedes_each_relu():
    options = {"num_classes": 2, "length": 123, "channels": 8, "hidden": 16}
    original = CharacterCNN(**options)
    assert not any(isinstance(layer, nn.BatchNorm1d) for layer in original.features)
    variant = CharacterCNN(**options, batch_norm=True)
    for i, layer in enumerate(variant.features):
        if isinstance(layer, nn.Conv1d):
            assert isinstance(variant.features[i + 1], nn.BatchNorm1d)
            assert isinstance(variant.features[i + 2], nn.ReLU)
    ids = encode_characters(["a quiet scene", "delightfully funny"], length=123)
    variant(ids).sum().backward()
    assert variant.features[1].weight.grad is not None
    variant.eval()
    torch.testing.assert_close(variant(ids)[:1], variant(ids[:1]))
