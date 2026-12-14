"""Train TextCNN (Kim, 2014) on a small built-in sentiment dataset.

Usage (from repo root):
    python src/cnn_sentence_classification/train.py --epochs 20
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from cnn_sentence_classification.model import TextCNN

PAD, UNK = "<pad>", "<unk>"

POSITIVE_TEMPLATES = [
    "the {noun} was absolutely {pos_adj}",
    "i really loved this {noun} it was {pos_adj}",
    "what a {pos_adj} and {pos_adj2} {noun}",
    "an unexpectedly {pos_adj} {noun} that i would watch again",
    "this {noun} is {pos_adj} the cast did a {pos_adj2} job",
    "{pos_adj} writing and a {pos_adj2} story make this {noun} shine",
]
NEGATIVE_TEMPLATES = [
    "the {noun} was absolutely {neg_adj}",
    "i really hated this {noun} it was {neg_adj}",
    "what a {neg_adj} and {neg_adj2} {noun}",
    "a painfully {neg_adj} {noun} that i would never watch again",
    "this {noun} is {neg_adj} the cast did a {neg_adj2} job",
    "{neg_adj} writing and a {neg_adj2} story make this {noun} fail",
]
NOUNS = ["movie", "film", "show", "documentary", "series", "drama"]
POS_ADJS = ["wonderful", "brilliant", "delightful", "moving", "superb", "charming", "excellent"]
NEG_ADJS = ["terrible", "boring", "awful", "clumsy", "dreadful", "tedious", "disappointing"]


def make_dataset(n_per_class=300, seed=0):
    rng = random.Random(seed)
    data = []
    for _ in range(n_per_class):
        t = rng.choice(POSITIVE_TEMPLATES)
        sent = t.format(noun=rng.choice(NOUNS), pos_adj=rng.choice(POS_ADJS),
                        pos_adj2=rng.choice(POS_ADJS))
        data.append((sent.split(), 1))
        t = rng.choice(NEGATIVE_TEMPLATES)
        sent = t.format(noun=rng.choice(NOUNS), neg_adj=rng.choice(NEG_ADJS),
                        neg_adj2=rng.choice(NEG_ADJS))
        data.append((sent.split(), 0))
    rng.shuffle(data)
    return data


def build_vocab(data):
    vocab = {PAD: 0, UNK: 1}
    for tokens, _ in data:
        for tok in tokens:
            vocab.setdefault(tok, len(vocab))
    return vocab


def encode_batch(batch, vocab, device):
    max_len = max(len(tokens) for tokens, _ in batch)
    xs = torch.zeros(len(batch), max_len, dtype=torch.long)
    ys = torch.zeros(len(batch), dtype=torch.long)
    for i, (tokens, label) in enumerate(batch):
        ids = [vocab.get(t, vocab[UNK]) for t in tokens]
        xs[i, :len(ids)] = torch.tensor(ids)
        ys[i] = label
    return xs.to(device), ys.to(device)


def run_epoch(model, data, vocab, device, batch_size, optimizer=None):
    criterion = nn.CrossEntropyLoss()
    total_loss, correct = 0.0, 0
    model.train(optimizer is not None)
    for i in range(0, len(data), batch_size):
        xs, ys = encode_batch(data[i:i + batch_size], vocab, device)
        logits = model(xs)
        loss = criterion(logits, ys)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(ys)
        correct += (logits.argmax(1) == ys).sum().item()
    return total_loss / len(data), correct / len(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--num_filters", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--multichannel", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = make_dataset()
    split = int(0.8 * len(data))
    train_data, test_data = data[:split], data[split:]
    vocab = build_vocab(train_data)

    model = TextCNN(vocab_size=len(vocab), embedding_dim=args.embedding_dim,
                    num_filters=args.num_filters, multichannel=args.multichannel).to(device)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_data, vocab, device,
                                          args.batch_size, optimizer)
        with torch.no_grad():
            test_loss, test_acc = run_epoch(model, test_data, vocab, device, args.batch_size)
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.3f} "
              f"| test loss {test_loss:.4f} acc {test_acc:.3f}")
    return test_acc


if __name__ == "__main__":
    main()
