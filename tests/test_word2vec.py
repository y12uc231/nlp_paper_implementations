import math

import pytest
import torch

from src.cbow_skip_gram import CBOW, SkipGram
from src.cbow_skip_gram.train_cbow import train
from src.utilities import Vocab, data_split, training_examples


def test_line_split_and_oov():
    lines = ["Green\n", "BLUE", "Red!"]
    parts = data_split(lines, 1 / 3, 1 / 3)
    assert sorted(parts) == ["blue", "green", "red!"]
    assert lines == ["Green\n", "BLUE", "Red!"]
    vocab = Vocab("a a b")
    assert training_examples("b z", 1, vocab, "skipgram").tolist() == [[2, 0], [0, 2]]
    assert len(vocab.stoi) == 3
    weights = vocab.noise_distribution()
    assert weights[1] / weights[2] == pytest.approx(2**0.75)


def test_skipgram_pairs_and_cbow_edge_contexts_respect_boundaries():
    text = "a b c\nd a"
    vocab = Vocab(text)
    assert training_examples(text, 1, vocab, "skipgram").tolist() == [
        [1, 2],
        [2, 1],
        [2, 3],
        [3, 2],
        [4, 1],
        [1, 4],
    ]
    assert training_examples(text, 1, vocab, "cbow").tolist() == [
        [2, -1, 1],
        [1, 3, 2],
        [2, -1, 3],
        [1, -1, 4],
        [4, -1, 1],
    ]


def test_objectives_against_hand_computed_scores():
    model = CBOW(3, 1)
    with torch.no_grad():
        model.embeddings.weight[:, 0] = torch.tensor([1, 2, 4])
        model.fc.weight[:, 0] = torch.tensor([1, 0, -1])
    words = torch.tensor([[1, 2], [1, -1]])
    torch.testing.assert_close(
        model(words), torch.tensor([[3.0, 0.0, -3.0], [2.0, 0.0, -2.0]])
    )
    loss = model.negative_sampling_loss(
        words[:1], torch.tensor([0]), torch.tensor([[1, 2]])
    )
    assert loss.item() == pytest.approx(2 * math.log1p(math.exp(-3)) + math.log(2))
    assert SkipGram(3, 4)(torch.tensor([1, 2])).shape == (2, 3)


@pytest.mark.parametrize("kind,negatives", [("cbow", "0"), ("skipgram", "3")])
def test_cli_training(tmp_path, kind, negatives):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("cat on mat\ndog on rug\n" * 5)
    checkpoint = tmp_path / "vectors.pt"
    model = train(
        [
            "--model",
            kind,
            "--data-file",
            str(corpus),
            "--negatives",
            negatives,
            "--epochs",
            "2",
            "--batch-size",
            "3",
            "--save",
            str(checkpoint),
        ]
    )
    data = torch.load(checkpoint, weights_only=True)
    torch.testing.assert_close(
        data["model"]["embeddings.weight"], model.embeddings.weight
    )


def test_one_sentence_corpus_and_checkpoint_protection(tmp_path):
    path = tmp_path / "pairs.txt"
    path.write_text("one two three")
    train(["--data-file", str(path), "--epochs", "1"])
    with pytest.raises(SystemExit):
        train(["--data-file", str(path), "--save", str(path)])
    assert path.read_text() == "one two three"
