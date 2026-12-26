import math

import pytest
import torch
from torch.nn import functional as F

from src.seq2seq import BahdanauNMT, ConversationModel, Transformer
from src.seq2seq.bahdanau import GRUCell
from src.seq2seq.transformer import MultiHeadAttention, sinusoidal_positions


def test_gru_resets_before_mixing_hidden_units():
    cell = GRUCell(1, 2)
    with torch.no_grad():
        cell.gates.weight.zero_()
        # Update both units halfway. Reset multipliers are 1/2 and 3/4.
        cell.gates.bias.copy_(torch.tensor([0.0, 0.0, 0.0, math.log(3)]))
        cell.candidate.weight.copy_(torch.tensor([[1, 0, 1], [0, 1, 0]]))
        cell.candidate.bias.zero_()
    h = torch.tensor([[2.0, 4.0]])
    expected = (h + torch.tensor([[4.0, 1.0]]).tanh()) / 2
    torch.testing.assert_close(cell(torch.ones(1, 1), h), expected)


def test_bahdanau_alignment_normalizes_only_real_tokens():
    model = BahdanauNMT(7, 8)
    with torch.no_grad():
        model.energy.weight.zero_()
    src = torch.tensor([[3, 0, 0], [5, 6, 0]])
    _, weights = model(src, torch.tensor([[1, 4], [1, 7]]), return_attention=True)
    expected = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    torch.testing.assert_close(weights, expected[:, None].expand(-1, 2, -1))


def test_sinusoidal_positions_and_weight_sharing():
    positions = sinusoidal_positions(2, 4)
    expected = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0],
            [math.sin(1), math.cos(1), math.sin(0.01), math.cos(0.01)],
        ]
    )
    torch.testing.assert_close(positions, expected)
    model = Transformer(7, 7, share_embeddings=True)
    assert (
        model.src_embedding.weight is model.tgt_embedding.weight is model.output.weight
    )


def test_scaled_attention_mixes_each_head_independently():
    attention = MultiHeadAttention(4, 2, dropout=0)
    with torch.no_grad():
        for param in attention.parameters():
            param.copy_(torch.eye(4))
    memory = torch.tensor(
        [[[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [9.0, 9.0, 9.0, 9.0]]]
    )
    query = torch.tensor([[[1.0, 0.0, 0.0, 1.0]]])
    mask = torch.tensor([[[[True, True, False]]]])
    p = 1 / (1 + math.exp(-1 / math.sqrt(2)))
    expected = torch.tensor([[[p, 1 - p, 1 - p, p]]])
    torch.testing.assert_close(attention(query, memory, mask), expected)
    torch.testing.assert_close(
        attention(query, memory, torch.zeros_like(mask)), torch.zeros_like(query)
    )


@pytest.mark.parametrize("model_type", [BahdanauNMT, ConversationModel, Transformer])
def test_padding_causality_and_incremental_decoding(model_type):
    model = model_type(9, 10).eval()
    src = torch.tensor([[3, 4, 5], [6, 7, 0]])
    tgt = torch.tensor([[1, 5, 6], [1, 7, 8]])
    logits = model(src, tgt)
    assert logits.shape == (2, 3, 10)
    torch.testing.assert_close(model(F.pad(src, (0, 2)), tgt), logits)
    torch.testing.assert_close(model(src, tgt[:, :2]), logits[:, :2])
    state = model.encode(src)
    for t in range(tgt.size(1)):
        step, state = model.decode_step(tgt[:, : t + 1], state)
        torch.testing.assert_close(step, logits[:, t])
    logits.square().mean().backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert model.src_embedding.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("model_type", [BahdanauNMT, ConversationModel, Transformer])
def test_learn_to_decode_variable_length_replies(model_type):
    torch.manual_seed(7)
    kwargs = {"dropout": 0.0} if model_type is Transformer else {}
    model = model_type(10, 7, **kwargs)
    src = torch.tensor([[3, 4, 0], [5, 6, 7], [7, 9, 0], [8, 5, 4]])
    tgt = torch.tensor(
        [[1, 4, 3, 2, 0], [1, 6, 6, 6, 2], [1, 5, 4, 2, 0], [1, 6, 3, 5, 2]]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(50):
        optimizer.zero_grad()
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), tgt[:, 1:], ignore_index=0)
        loss.backward()
        optimizer.step()
    torch.testing.assert_close(model.generate(src, 1, 2, 8), tgt[:, 1:])
    assert model.training


def test_exact_match_checks_eos_and_rejects_unknown_references():
    from experiments.translation import EOS, UNK, exact_matches

    expected = torch.tensor([[4, EOS], [5, EOS], [UNK, EOS], [6, EOS]])
    predicted = torch.tensor([[4, EOS, 0], [5, 7, EOS], [UNK, EOS, 0], [6, 0, 0]])
    assert exact_matches(predicted, expected).tolist() == [True, False, False, False]


def test_translation_cli_uses_train_only_vocabularies(tmp_path, capsys):
    from experiments.translation import main

    train, test, checkpoint = (
        tmp_path / name for name in ("train.tsv", "test.tsv", "net.pt")
    )
    train.write_text("one red\tun rouge\ntwo\tdeux\n", encoding="utf-8")
    test.write_text("two cats\tdeux chats\n", encoding="utf-8")
    main(
        [
            "--train-file",
            str(train),
            "--test-file",
            str(test),
            "--model",
            "transformer",
            "--epochs",
            "1",
            "--max-len",
            "4",
            "--device",
            "cpu",
            "--save",
            str(checkpoint),
            "--warmup-steps",
            "2",
            "--label-smoothing",
            "0.1",
        ]
    )
    saved = torch.load(checkpoint, weights_only=True)
    assert "cats" not in saved["src_vocab"]
    assert "chats" not in saved["tgt_vocab"]
    Transformer(**saved["config"]).load_state_dict(saved["state_dict"])
    assert "'exact_match': 0.0" in capsys.readouterr().out
