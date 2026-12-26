"""Train on small offline fixtures and fail if any training objective doesn't improve."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.language_models import MODELS as LANGUAGE_MODELS
from experiments.language_models import encode_corpus, objective
from experiments.sentiment import word_inputs
from experiments.translation import (
    BOS,
    EOS,
    exact_matches,
    make_loader,
    read_pairs,
    vocabulary,
)
from experiments.translation import MODELS as TRANSDUCERS
from src.bert import BERT, WordPiece, encode_sentences, pretraining_batch
from src.cbow_skip_gram import CBOW, SkipGram
from src.character_lm import CharacterLanguageModel
from src.classification import CharacterCNN, TextCNN, encode_characters
from src.elmo import ELMo
from src.fairness_papers import (
    bias_subspace,
    contextualize,
    neutralize,
    seat_effect_size,
)
from src.lstm_LM import RNNLanguageModel
from src.utilities import Vocab, training_examples

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TASKS = (
    "cbow",
    "skipgram",
    "word_cnn",
    "char_cnn",
    *LANGUAGE_MODELS,
    *TRANSDUCERS,
    "bert",
)
REVIEWS = [
    ("a wonderful film", 1),
    ("a terrible film", 0),
    ("wonderful acting", 1),
    ("terrible acting", 0),
    ("what a great story", 1),
    ("what a dull story", 0),
    ("i loved this movie", 1),
    ("i hated this movie", 0),
]


def fit(model, loss_fn, steps, lr=0.01):
    """Fit one fixed mini-batch. Measure both endpoints in evaluation mode."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.eval()
    with torch.no_grad():
        initial = loss_fn().item()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final = loss_fn().item()
    if not (math.isfinite(initial) and 0 <= final < initial):
        raise RuntimeError(f"{type(model).__name__} loss {initial} -> {final}")
    return {"initial": initial, "final": final}


def word2vec(kind, device, steps):
    text = (EXAMPLES / "corpus.txt").read_text(encoding="utf-8").lower()
    vocab = Vocab(text)
    rows = training_examples(text, 2, vocab, kind).to(device)
    model = (CBOW if kind == "cbow" else SkipGram)(vocab.vocab_size, 16).to(device)
    return fit(
        model, lambda: F.cross_entropy(model(rows[:, :-1]), rows[:, -1]), steps, 0.03
    )


def classify(kind, device, steps):
    texts, labels = zip(*REVIEWS)
    if kind == "char_cnn":
        x = encode_characters(texts, length=123)
        model = CharacterCNN(
            2, length=123, channels=32, hidden=64, dropout=0, init_std=0.08
        )
    else:
        x, size = word_inputs(REVIEWS, texts)
        model = TextCNN(size, 2, embedding_dim=16, filters=16, dropout=0)
    x, y = x.to(device), torch.tensor(labels, device=device)
    model.to(device)
    metrics = fit(model, lambda: F.cross_entropy(model(x), y), steps, 0.003)
    metrics["train_accuracy"] = (model(x).argmax(-1) == y).float().mean().item()
    return metrics


def language_model(kind, device, steps):
    (words, chars), _, vocab, alphabet = encode_corpus(REVIEWS, REVIEWS[:1], 10)
    words, chars = words.to(device), chars.to(device)
    if kind == "elmo":
        model = ELMo(vocab, alphabet)
    elif kind == "char_lm":
        model = CharacterLanguageModel(vocab, alphabet)
    else:
        model = RNNLanguageModel(vocab, cell=kind)
    model.to(device)
    metrics = fit(model, lambda: objective(kind, model, words, chars), steps)
    if kind == "elmo":
        with torch.no_grad():
            mixed = model(chars)
            metrics["context_dim"] = mixed.size(-1)
            if not torch.isfinite(mixed).all():
                raise RuntimeError("Nonfinite contextual embeddings")
    return metrics


def transduce(kind, device, steps):
    file = "dialogue.tsv" if kind == "conversation" else "train.tsv"
    pairs = read_pairs(EXAMPLES / file, 8)
    source, target = (vocabulary(sentences) for sentences in zip(*pairs))
    src, tgt = next(iter(make_loader(pairs, source, target, len(pairs))))
    src, tgt = src.to(device), tgt.to(device)
    model = TRANSDUCERS[kind](len(source) + 4, len(target) + 4).to(device)

    def loss():
        logits = model(src, tgt[:, :-1])
        return F.cross_entropy(logits.transpose(1, 2), tgt[:, 1:], ignore_index=0)

    metrics = fit(model, loss, steps, 0.005)
    predictions = model.generate(src, BOS, EOS, 8)
    exact = exact_matches(predictions, tgt[:, 1:])
    metrics["train_exact_match"] = exact.float().mean().item()
    return metrics


@torch.no_grad()
def debias(model, tokenizer, device):
    """Check the geometry on toy [CLS] features, not a population-level audit."""

    def encode(texts):
        ids = encode_sentences([tokenizer.encode(text) for text in texts])
        vectors = model.sentence_embedding(ids.to(device))
        # Metal lacks float64. Keep the encoder on the GPU, then do the
        # small SVD and cosine differences on CPU at double precision.
        if vectors.device.type == "mps":
            vectors = vectors.cpu()
        return vectors.double()

    groups = contextualize(
        ["he reads", "she writes", "he teaches", "she learns"], [("he", "she")]
    )
    contexts = encode([s for group in groups for s in group]).view(len(groups), 2, -1)
    a, b = contexts.unbind(1)
    basis = bias_subspace(contexts)
    targets = encode(["a teacher", "a writer", "a reader", "a student"])
    projected = neutralize(targets, basis)
    residual = (projected @ basis.T).abs().max().item()
    if not residual < 1e-8:
        raise RuntimeError(f"Nonorthogonal residual {residual}")
    return {
        "max_projection": residual,
        "seat_before": seat_effect_size(*targets.chunk(2), a, b).item(),
        "seat_after": seat_effect_size(*projected.chunk(2), a, b).item(),
    }


def bert(device, steps, seed):
    docs = [
        ["he reads", "a reader reads", "he learns"],
        ["she teaches", "a teacher teaches", "she writes"],
        ["he writes", "a writer writes", "he reads"],
        ["she learns", "a student learns", "she teaches"],
    ]
    tokenizer = WordPiece(sorted({w for doc in docs for s in doc for w in s.split()}))
    docs = [[tokenizer.encode(s) for s in doc] for doc in docs]
    data = pretraining_batch(docs, len(tokenizer), seed)
    ids, segments, labels, next_labels = (x.to(device) for x in data)
    model = BERT(len(tokenizer), dropout=0).to(device)

    def loss():
        mlm, nsp = model(ids, segments)
        return F.cross_entropy(mlm.transpose(1, 2), labels) + F.cross_entropy(
            nsp, next_labels
        )

    metrics = fit(model, loss, steps, 0.003)
    metrics["sent_debias"] = debias(model, tokenizer, device)
    return metrics


def run(kind, device, steps, seed):
    torch.manual_seed(seed)
    if kind in ("cbow", "skipgram"):
        return word2vec(kind, device, steps)
    if kind in ("word_cnn", "char_cnn"):
        return classify(kind, device, steps)
    if kind in LANGUAGE_MODELS:
        return language_model(kind, device, steps)
    if kind in TRANSDUCERS:
        return transduce(kind, device, steps)
    if kind == "bert":
        return bert(device, steps, seed)
    raise ValueError(kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", *TASKS), default="all")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(1)
    print(
        f"PyTorch {torch.__version__} device={args.device} steps={args.steps} seed={args.seed}"
    )
    if args.device == "cuda":
        print(torch.cuda.get_device_name())
    start = perf_counter()
    for name in TASKS if args.model == "all" else [args.model]:
        metrics = run(name, args.device, args.steps, args.seed)
        print(json.dumps(dict(model=name, **metrics), allow_nan=False), flush=True)
    print(f"elapsed={perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
