"""Train both sentence classifiers on UCI Sentiment Labelled Sentences."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.classification import CharacterCNN, TextCNN, encode_characters

URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
SHA256 = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"


def reviews(path):
    if not path.exists():
        with urlopen(URL, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected dataset download")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Check the UCI archive at {path}")
    with ZipFile(path) as archive:
        for source in ("amazon_cells", "imdb", "yelp"):
            name = f"sentiment labelled sentences/{source}_labelled.txt"
            for line in archive.read(name).decode().strip().split("\n"):
                text, label = line.strip().rsplit("\t", 1)
                yield source, " ".join(text.lower().split()), int(label)


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text)


def split_reviews(rows, seed=42):
    """Remove duplicate token sequences before splitting each domain and class."""
    rng = random.Random(seed)
    seen, groups = set(), defaultdict(list)
    for domain, text, label in rows:
        key = tuple(tokenize(text))
        if key not in seen:
            groups[domain, label].append((text, label))
            seen.add(key)
    train, test = [], []
    for group in groups.values():
        rng.shuffle(group)
        n = round(0.8 * len(group))
        train.extend(group[:n])
        test.extend(group[n:])
    return train, test


def word_inputs(train, texts):
    vocab = {
        token: i
        for i, token in enumerate(
            sorted({word for text, _ in train for word in tokenize(text)}), 2
        )
    }
    ids = [
        torch.tensor([vocab.get(token, 1) for token in tokenize(text)])
        for text in texts
    ]
    return pad_sequence(ids, batch_first=True), len(vocab) + 2


def run(kind, train, test, device, epochs, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    texts, labels = zip(*(train + test))
    if kind == "word":
        x, vocab_size = word_inputs(train, texts)
        model = TextCNN(vocab_size, 2, embedding_dim=64, filters=64, dropout=0.4)
        lr = 0.003
    else:
        x = encode_characters(texts, length=177)
        model = CharacterCNN(
            2,
            length=177,
            channels=64,
            hidden=128,
            dropout=0.4,
            batch_norm=kind == "character_bn",
        )
        lr = 0.001
    model = model.to(device)
    x, y = x.to(device), torch.tensor(labels, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    start = perf_counter()
    for _ in range(epochs):
        for batch in torch.randperm(len(train), generator=rng).split(64):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            optimizer.step()
            if kind == "word":
                model.constrain_weights()
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(batch) for batch in x.split(64)])
        correct = (logits.argmax(-1) == y).float()
    return {
        "model": kind,
        "seed": seed,
        "epochs": epochs,
        "train_size": len(train),
        "test_size": len(test),
        "train_accuracy": correct[: len(train)].mean().item(),
        "test_accuracy": correct[len(train) :].mean().item(),
        "seconds": round(perf_counter() - start, 2),
        "device": device,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".data/sentiment.zip"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument(
        "--model",
        choices=("both", "word", "character", "character_bn"),
        default="both",
        help="both runs the two paper architectures. character_bn adds batch normalization",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(2)
    train, test = split_reviews(reviews(args.archive))
    kinds = ("word", "character") if args.model == "both" else (args.model,)
    for seed in args.seeds:
        for kind in kinds:
            print(
                json.dumps(run(kind, train, test, args.device, args.epochs, seed)),
                flush=True,
            )


if __name__ == "__main__":
    main()
