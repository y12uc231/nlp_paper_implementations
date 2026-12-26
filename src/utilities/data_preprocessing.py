"""Line-preserving word2vec preprocessing without torchtext."""

import random
from collections import Counter

import torch
from torch.utils.data import DataLoader


class Vocab:
    """Map unseen words to 0 without growing the training vocabulary."""

    def __init__(self, input_text):
        self.freq = Counter(input_text.split())
        self.itos = ["<unk>", *(token for token in self.freq if token != "<unk>")]
        self.stoi = {word: i for i, word in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    def noise_distribution(self):
        counts = torch.tensor(
            [self.freq[word] for word in self.itos], dtype=torch.float
        )
        weights = counts.pow(0.75)
        return weights / weights.sum()


def create_vocab(input_text):
    return Vocab(input_text)


def data_split(input_lines, train_p=0.6, valid_p=0.2, seed=7):
    if not (0 < train_p <= 1 and 0 <= valid_p <= 1 - train_p + 1e-12):
        raise ValueError("Invalid training or validation proportions")
    lines = [line.strip().lower() for line in input_lines if line.strip()]
    random.Random(seed).shuffle(lines)
    first = max(1, int(train_p * len(lines))) if lines else 0
    second = max(first, int((train_p + valid_p) * len(lines)))
    return tuple(
        "\n".join(group)
        for group in (lines[:first], lines[first:second], lines[second:])
    )


def training_examples(text, radius, vocab, model):
    """Return context -> center or center -> neighbor rows, one line at a time."""
    if radius < 1 or model not in ("cbow", "skipgram"):
        raise ValueError("Use a positive radius and either cbow or skipgram")
    width = 2 * radius + 1 if model == "cbow" else 2
    rows = []
    for line in text.splitlines():
        ids = [vocab.stoi.get(token, 0) for token in line.split()]
        for i, center in enumerate(ids):
            context = ids[max(0, i - radius) : i] + ids[i + 1 : i + 1 + radius]
            if model == "skipgram":
                rows.extend([center, neighbor] for neighbor in context)
            elif context:
                rows.append(context + [-1] * (2 * radius - len(context)) + [center])
    return torch.tensor(rows, dtype=torch.long).reshape(-1, width)


def create_data_loader(
    text, context_length, vocab, batch_size=32, shuffle=False, model="cbow"
):
    examples = training_examples(text, context_length, vocab, model)
    return DataLoader(
        examples, batch_size=batch_size, shuffle=shuffle and len(examples) > 0
    )


def data_prep_from_file(
    file_path,
    batch_size,
    context_length=2,
    train_p=0.6,
    valid_p=0.2,
    model="cbow",
    seed=7,
):
    with open(file_path, encoding="utf-8") as source:
        splits = data_split(source, train_p, valid_p, seed)
    vocab = create_vocab(splits[0])
    loaders = [
        create_data_loader(text, context_length, vocab, batch_size, i == 0, model)
        for i, text in enumerate(splits)
    ]
    if not len(loaders[0].dataset):
        raise ValueError(
            "The training split needs at least one line with two or more words"
        )
    return *loaders, vocab
