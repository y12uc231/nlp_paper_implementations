"""Measure held-out next-word and bidirectional losses on the UCI review text."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.sentiment import reviews, split_reviews, tokenize
from src.character_lm import CharacterLanguageModel
from src.elmo import ELMo
from src.lstm_LM import RNNLanguageModel

MODELS = ("rnn", "lstm", "char_lm", "elmo")


def encode_corpus(train, test, max_words):
    """Use training vocabularies only. Preserve unseen words' character inputs."""
    sentences = [["<s>", *tokenize(text), "</s>"] for text, _ in train + test]
    words = sorted({word for sentence in sentences[: len(train)] for word in sentence})
    word_ids = {word: i for i, word in enumerate(words, 2)}  # 0 pad, 1 unknown
    alphabet = sorted(set("".join(words)))
    char_ids = {c: i for i, c in enumerate(alphabet, 4)}  # 2/3 mark word boundaries
    width = max(len(word) for sentence in sentences for word in sentence) + 2

    def encode(sentences):
        word_rows, char_rows = [], []
        for sentence in sentences:
            ids = torch.tensor([word_ids.get(word, 1) for word in sentence])
            chars = torch.zeros(len(sentence), width, dtype=torch.long)
            for pos, word in enumerate(sentence):
                token = [2, *(char_ids.get(c, 1) for c in word), 3]
                chars[pos, : len(token)] = torch.tensor(token)
            # Overlap by one word so each adjacent pair is scored exactly once.
            for start in range(0, len(sentence) - 1, max_words):
                window = slice(start, start + max_words + 1)
                word_rows.append(ids[window])
                char_rows.append(chars[window])
        return pad_sequence(word_rows, batch_first=True), pad_sequence(
            char_rows, batch_first=True
        )

    return (
        encode(sentences[: len(train)]),
        encode(sentences[len(train) :]),
        len(word_ids) + 2,
        len(char_ids) + 4,
    )


def objective(kind, model, words, chars):
    if kind == "elmo":
        return model.lm_loss(chars, words)
    inputs = chars if kind == "char_lm" else words
    logits, _ = model(inputs[:, :-1])
    return F.cross_entropy(logits.transpose(1, 2), words[:, 1:], ignore_index=0)


@torch.no_grad()
def evaluate(kind, model, test, batch_size):
    """Average by valid transitions, including in short final batches."""
    model.eval()
    words, chars = test
    total = 0.0
    for w, c in zip(words.split(batch_size), chars.split(batch_size)):
        total += objective(kind, model, w, c) * w[:, 1:].ne(0).sum()
    return (total / words[:, 1:].ne(0).sum()).item()


def run(kind, data, device, epochs, batch_size, seed):
    torch.manual_seed(seed)
    train, test, vocab, alphabet = data
    if kind == "elmo":
        model = ELMo(vocab, alphabet)
    elif kind == "char_lm":
        model = CharacterLanguageModel(vocab, alphabet)
    else:
        model = RNNLanguageModel(vocab, cell=kind)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    words, chars = (x.to(device) for x in train)
    test = tuple(x.to(device) for x in test)
    rng = torch.Generator().manual_seed(seed)

    start = perf_counter()
    initial = evaluate(kind, model, test, batch_size)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(words), generator=rng).to(device)
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(kind, model, words[batch], chars[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
    final = evaluate(kind, model, test, batch_size)
    return {
        "model": kind,
        "device": device,
        "seed": seed,
        "epochs": epochs,
        "vocab_size": vocab,
        "initial_test_loss": initial,
        "final_test_loss": final,
        "seconds": round(perf_counter() - start, 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".data/sentiment.zip"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-words",
        type=int,
        default=20,
        help="Maximum number of prediction steps per independent window",
    )
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.max_words) < 1:
        parser.error("Epochs, batch size and window size must be positive")
    torch.set_num_threads(1)
    train, test = split_reviews(reviews(args.archive))
    data = encode_corpus(train, test, args.max_words)
    for kind in MODELS if args.model == "all" else [args.model]:
        result = run(kind, data, args.device, args.epochs, args.batch_size, args.seed)
        print(
            json.dumps(dict(result, train_size=len(train), test_size=len(test))),
            flush=True,
        )


if __name__ == "__main__":
    main()
