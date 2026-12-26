import pytest
import torch
from torch.nn import functional as F

from src.bert import (
    BERT,
    CLS,
    IGNORE,
    MASK,
    PAD,
    SEP,
    UNK,
    BertClassifier,
    WordPiece,
    encode_sentences,
    pretraining_batch,
)


def test_wordpiece_longest_prefix_and_whole_word_fallback():
    tokenizer = WordPiece(["p", "play", "##ing", "!"])
    assert tokenizer.encode("Playing! playz") == [6, 7, 8, UNK]
    assert encode_sentences([[6, 7], [8]]).tolist() == [
        [CLS, 6, 7, SEP],
        [CLS, 8, SEP, PAD],
    ]


def test_reconstruct_pretraining_pairs_and_segments():
    docs = [[[5], [6, 7], [8]], [[9], [10]]]
    batch = pretraining_batch(docs, 11, seed=23)
    for first, second in zip(batch, pretraining_batch(docs, 11, seed=23)):
        assert torch.equal(first, second)
    ids, segments, targets, labels = batch
    assert labels.bincount().tolist() == [3, 3]
    assert (targets.ne(IGNORE).sum(1) == 1).all()
    original = torch.where(targets == IGNORE, ids, targets)
    assert (targets[original < 5] == IGNORE).all()
    for row, segment, label in zip(original, segments, labels):
        tokens = row[row != PAD].tolist()
        assert tokens[0] == CLS and tokens[-1] == SEP
        split = tokens.index(SEP)
        a, b = tokens[1:split], tokens[split + 1 : -1]
        assert not segment[: split + 1].any()
        assert segment[split + 1 : len(tokens)].all()
        assert not segment[len(tokens) :].any()
        doc = next(d for d in docs if a in d)
        if label == 0:
            assert b == doc[doc.index(a) + 1]
        else:
            assert b not in doc


def test_mask_rate_and_corruption_frequencies_on_known_tokens():
    # Each row has 100 candidate tokens. A large vocab makes accidental
    # collisions between random replacements and the original negligible.
    docs = [[[i] * 50 for i in range(start, start + 100)] for start in (5, 200)]
    ids, _, targets, _ = pretraining_batch(docs, 1000)
    selected = targets.ne(IGNORE)
    assert (selected.sum(1) == 15).all()
    predicted = ids[selected]
    masked = (predicted == MASK).float().mean().item()
    unchanged = (predicted == targets[selected]).float().mean().item()
    assert masked == pytest.approx(0.8, abs=0.025)
    assert unchanged == pytest.approx(0.1, abs=0.025)
    assert 1 - masked - unchanged == pytest.approx(0.1, abs=0.025)


def test_pair_truncation_and_invalid_pretraining_inputs():
    docs = [[[5] * 10, [6]], [[7], [8] * 20]]
    ids, _, _, _ = pretraining_batch(docs, 9, max_len=5)
    assert ids.shape == (4, 5)
    assert (ids[:, [0, 2, 4]] == torch.tensor([CLS, SEP, SEP])).all()
    assert len(docs[0][0]) == 10
    with pytest.raises(ValueError, match="two documents"):
        pretraining_batch(docs[:1], 9)
    with pytest.raises(ValueError, match="distinct"):
        pretraining_batch([[[5], [6]], [[6]]], 9)


def test_bidirectional_attention_segment_embeddings_and_padding():
    model = BERT(12, max_len=6).eval()
    ids = encode_sentences([[5, 6], [5, 7], [8, 6]])
    states = model.encoder(ids)
    # Varying future and past tokens changes the contextual state.
    assert not torch.allclose(states[0, 1], states[1, 1])
    assert not torch.allclose(states[0, 2], states[2, 2])
    assert not torch.allclose(states, model.encoder(ids, torch.ones_like(ids)))
    padded = F.pad(ids, (0, 2), value=PAD)
    padded_states = model.encoder(padded)
    torch.testing.assert_close(padded_states[:, :4], states)
    assert not padded_states[:, 4:].any()
    torch.testing.assert_close(model.sentence_embedding(ids), states[:, 0])
    with pytest.raises(ValueError, match="position"):
        model(F.pad(padded, (0, 1)))


def test_shared_mlm_decoder_and_fine_tuning_gradients():
    model = BERT(12, dropout=0)
    ids, segments, targets, labels = pretraining_batch([[[5], [6]], [[7], [8]]], 12)
    mlm, nsp = model(ids, segments)
    states = model.encoder(ids, segments)
    expected = model.transform(states) @ model.encoder.words.weight.T + model.vocab_bias
    torch.testing.assert_close(mlm, expected)
    loss = F.cross_entropy(mlm.transpose(1, 2), targets) + F.cross_entropy(nsp, labels)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    model.zero_grad(set_to_none=True)
    classifier = BertClassifier(model, 3)
    logits = classifier(ids, segments)
    assert logits.shape == (4, 3)
    F.cross_entropy(logits, labels).backward()
    assert model.encoder.words.weight.grad.abs().sum() > 0
    assert model.nsp.weight.grad is None and model.vocab_bias.grad is None


def test_pretrain_cli_resamples_and_saves_reloadable_checkpoint(tmp_path, capsys):
    from experiments.pretrain import main, read_corpus

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\nReds play.\nReds win!\n\n\nBlues play.\nBlues win!", encoding="utf-8"
    )
    output = tmp_path / "models" / "bert.pt"
    main([str(corpus), "--epochs", "2", "--batch-size", "3", "--output", str(output)])
    assert capsys.readouterr().out.count("pairs=4") == 2
    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    tokenizer = WordPiece(checkpoint["vocabulary"])
    docs, _, size = read_corpus(corpus)
    assert docs[0][0] == tokenizer.encode("reds play.")
    assert len(tokenizer) == size
    assert not torch.equal(
        pretraining_batch(docs, size, seed=7)[0],
        pretraining_batch(docs, size, seed=8)[0],
    )
    model = BERT(**checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["model"])
    assert model.vocab_bias.abs().sum() > 0
    embeddings = model.sentence_embedding(encode_sentences(docs[0]))
    assert torch.isfinite(embeddings).all()


def test_pretrain_cli_rejects_single_document(tmp_path):
    from experiments.pretrain import main

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Hello\nWorld\n", encoding="utf-8")
    path = tmp_path / "bert.pt"
    with pytest.raises(SystemExit):
        main([str(corpus), "--output", str(path)])
    assert not path.exists()


def test_no_false_negatives_when_truncation_removes_the_difference():
    with pytest.raises(ValueError, match="distinct"):
        pretraining_batch([[[5], [6, 7]], [[6, 8]]], 9, seed=1, max_len=5)
    ids, _, targets, labels = pretraining_batch(
        [[[5], [6, 7]], [[6, 8]], [[7]]], 9, seed=1, max_len=5
    )
    original = torch.where(targets == IGNORE, ids, targets)
    assert original[labels == 1, 3].tolist() == [7]
