"""Numerical and behavioral checks for the recurrent models."""

import math

import pytest
import torch
from torch.nn import functional as F
from torch.testing import assert_close

from experiments.language_models import encode_corpus, evaluate
from src.character_lm import CharacterCNN, CharacterLanguageModel, Highway
from src.elmo import ELMo
from src.lstm_LM import LSTMCell, RNNCell, RNNLanguageModel, train


def test_vanilla_recurrence():
    cell = RNNCell(1, 1)
    with torch.no_grad():
        cell.transition.weight.copy_(torch.tensor([[1.0, 2.0]]))
        cell.transition.bias.fill_(0.25)
    h = cell(torch.tensor([[0.5]]), torch.tensor([[-0.25]]))
    assert h.item() == pytest.approx(math.tanh(0.25))


def test_lstm_gates_projection_and_memory_gradient():
    cell = LSTMCell(1, 2, projection_size=1).double()
    # Set write=1/4, forget=3/4, candidate=1/2, read=1/2.
    with torch.no_grad():
        cell.gates.weight.zero_()
        for b, value in zip(
            cell.gates.bias.chunk(4), [-math.log(3), math.log(3), math.atanh(0.5), 0.0]
        ):
            b.fill_(value)
        cell.project.weight.copy_(torch.tensor([[2.0, -1.0]]))
    x = torch.zeros(1, 1, dtype=torch.float64)
    old = torch.tensor([[0.5, -0.5]], dtype=x.dtype, requires_grad=True)
    h, c = cell(x, (x, old))
    assert_close(c, torch.tensor([[0.5, -0.25]], dtype=x.dtype))
    assert h.item() == pytest.approx(math.tanh(0.5) + 0.5 * math.tanh(0.25))
    c.sum().backward()
    assert_close(old.grad, torch.full_like(old, 0.75))


def test_cell_gradients_against_finite_differences():
    x, h, c = [
        torch.randn(1, n, dtype=torch.double, requires_grad=True) for n in (3, 2, 4)
    ]
    cell = LSTMCell(3, 4, projection_size=2).double()
    assert torch.autograd.gradcheck(lambda x, h, c: cell(x, (h, c)), (x, h, c))
    assert torch.autograd.gradcheck(RNNCell(3, 2).double(), (x, h))


@pytest.mark.parametrize("cell", ["lstm", "rnn"])
def test_recurrent_state_streaming_and_padding(cell):
    model = RNNLanguageModel(10, cell=cell, num_layers=2).double()
    ids = torch.tensor([[1, 3, 2], [2, 5, 6]])
    full, state = model(ids)
    first, partial = model(ids[:, :2], model.init_state(2))
    last, streamed = model(ids[:, 2:], partial)
    assert_close(torch.cat((first, last), dim=1), full)
    assert_close(streamed, state)
    _, padded = model(F.pad(ids, (0, 3)))
    assert_close(padded, state)


def test_character_windows_pool_only_real_bigrams_then_apply_highway():
    cnn = CharacterCNN(5, char_size=1, widths=(2,), channels=1, highway_layers=0)
    with torch.no_grad():
        cnn.embedding.weight[:, 0].copy_(torch.arange(5))
        cnn.filters[0].weight.copy_(torch.tensor([[1.0, -1.0]]))
        cnn.filters[0].bias.zero_()
    words = torch.tensor([[[1, 2, 4], [3, 0, 0], [0, 0, 0]]])
    # Max of (1 - 2) and (2 - 4) is -1. A spurious (4 - pad) would win.
    expected = torch.tensor([[[math.tanh(-1)], [math.tanh(3)], [0.0]]])
    assert_close(cnn(words), expected)
    assert_close(cnn(F.pad(words, (0, 4))), expected)

    highway = Highway(1)
    with torch.no_grad():
        highway.gate.weight.zero_()
        highway.gate.bias.zero_()
        highway.transform.weight.zero_()
        highway.transform.bias.fill_(1)
    assert_close(highway(expected), (expected + 1) / 2)


def test_character_lm_backprop_and_causality():
    model = CharacterLanguageModel(8, 9)
    chars = torch.tensor([[[1, 2], [2, 3], [4, 1]]])
    logits, _ = model(chars)
    prefix, state = model(chars[:, :2])
    assert_close(prefix, logits[:, :2])
    assert_close(model(chars[:, 2:], state)[0], logits[:, 2:])
    F.cross_entropy(logits[:, :-1].transpose(1, 2), torch.tensor([[2, 3]])).backward()
    grad = model.encoder.embedding.weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0
    assert grad[0].eq(0).all()


def test_elmo_no_target_leakage_and_padding_invariance():
    model = ELMo(10, 10)
    chars = torch.tensor([[[1], [3], [4], [2]]])
    forward, backward = model.lm_logits(chars)
    changed = chars.clone()
    changed[:, 2] = 8
    new_forward, new_backward = model.lm_logits(changed)
    assert_close(new_forward[:, :2], forward[:, :2])
    assert_close(new_backward[:, 3:], backward[:, 3:])
    padded = model(F.pad(chars, (0, 0, 0, 3)))
    assert_close(padded[:, :4], model(chars))
    assert padded[:, 4:].eq(0).all()


def test_elmo_bidirectional_objective_and_scalar_mix():
    model = ELMo(8, 9)
    words = torch.tensor([[1, 3, 2], [4, 5, 0]])
    chars = words.unsqueeze(-1)
    forward, backward = model.lm_logits(chars)
    # Two adjacent pairs in the first example and only one in the second.
    logits = torch.stack(
        [
            forward[0, 0],
            forward[0, 1],
            forward[1, 0],
            backward[0, 1],
            backward[0, 2],
            backward[1, 1],
        ]
    )
    expected = F.cross_entropy(logits, torch.tensor([3, 2, 5, 1, 3, 4]))
    loss = model.lm_loss(chars, words)
    assert_close(loss, expected)
    loss.backward()
    for lm in (model.forward_lm, model.backward_lm):
        assert lm.cells[-1].project.weight.grad.abs().sum() > 0
    assert model.layer_weights.grad is None

    with torch.no_grad():
        model.gamma.fill_(2)
        model.layer_weights.copy_(torch.tensor([1.0, 2.0, 5.0]).log())
    tokens, first, second = model.layers(chars)
    result = model(chars)
    assert_close(result, (tokens + 2 * first + 5 * second) / 4)
    result.square().sum().backward()
    assert model.gamma.grad.abs() > 0 and model.layer_weights.grad.abs().sum() > 0


def test_lm_chunks_cover_bytes_and_eos(tmp_path):
    path = tmp_path / "lines.txt"
    path.write_text("éa\nz\n\n", encoding="utf-8")
    x, y = next(iter(train.make_loader(path, sequence_length=2, batch_size=4)))
    assert x[:, 0].tolist() == [train.BOS, 169 + train.OFFSET, train.BOS, train.BOS]
    assert y.tolist() == [
        [195 + train.OFFSET, 169 + train.OFFSET],
        [97 + train.OFFSET, train.EOS],
        [122 + train.OFFSET, train.EOS],
        [train.EOS, train.PAD],
    ]


def test_training_checkpoint_and_evaluation(tmp_path, capsys):
    path = tmp_path / "examples.txt"
    path.write_text("1+2=3\n2+3=5\n", encoding="utf-8")
    checkpoint = tmp_path / "lm.pt"
    test_args = [
        "--device",
        "cpu",
        "--test-file",
        str(path),
        "--equations",
        "--max-length",
        "3",
    ]
    train.main(
        [
            "--train-file",
            str(path),
            "--epochs",
            "1",
            "--save",
            str(checkpoint),
            *test_args,
        ]
    )
    metrics = capsys.readouterr().out.splitlines()
    assert metrics[1].startswith("test") and metrics[2].startswith("exact_match")
    train.main(["--load", str(checkpoint), "--epochs", "0", *test_args])
    assert capsys.readouterr().out.splitlines() == metrics[1:]


def test_review_windows_preserve_pairs_and_use_train_vocabularies():
    train_rows = [("ab cd ef gh", 1)]
    test_rows = [("ba az", 0)]
    (words, chars), (heldout, spelling), vocab, _ = encode_corpus(
        train_rows, test_rows, 2
    )
    assert vocab == 8  # 4 training words, BOS, EOS, padding and unknown
    assert words.shape == (3, 3)
    assert words[:, 1:].ne(0).sum() == 5
    assert_close(words[:-1, -1], words[1:, 0])
    assert_close(chars[:-1, -1], chars[1:, 0])
    assert heldout[0, 1:].tolist() == [1, 1]
    # Both test words are new. Only the character 'z' is unknown.
    assert spelling[0, 1, 1:3].eq(1).sum() == 0
    assert spelling[0, 2, 1:3].eq(1).sum() == 1


@pytest.mark.parametrize("directional", [False, True])
def test_heldout_loss_uses_valid_pair_counts(directional):
    train_rows = [("good food indeed", 1)]
    test_rows = [("good", 1), ("food indeed", 0), ("good food indeed", 0)]
    _, test, vocab, alphabet = encode_corpus(train_rows, test_rows, 20)
    model = (
        ELMo(vocab, alphabet)
        if directional
        else CharacterLanguageModel(vocab, alphabet)
    )
    kind = "elmo" if directional else "char_lm"
    whole = evaluate(kind, model, test, batch_size=3)
    assert evaluate(kind, model, test, batch_size=2) == pytest.approx(whole)


def test_truncated_equation_answer_is_not_an_exact_match(tmp_path):
    path = tmp_path / "problems.txt"
    path.write_text("1+0=1\n")
    model = RNNLanguageModel(train.VOCAB_SIZE)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.zero_()
        model.fc.bias[ord("1") + train.OFFSET] = 1
    assert train.generate_text(model, "1+0=", max_length=1) == "1"
    assert train.completion_accuracy(model, path, max_length=1) == 0
