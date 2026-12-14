"""Train CharCNN (Zhang et al., 2015) on a small built-in topic dataset.

The toy task: classify short news-style snippets as SPORTS vs TECH from raw
characters only (no tokenization, no vocabulary).

Usage (from repo root):
    python src/char_cnn_classification/train.py --epochs 15
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from char_cnn_classification.model import CharCNN, quantize

SPORTS_TEMPLATES = [
    "the {team} beat the {team2} {num}-{num2} in last night's game",
    "{player} scored twice as the {team} won the championship final",
    "injury update: {player} will miss the playoffs for the {team}",
    "the {team} hired a new coach after losing to the {team2}",
    "{player} broke the league record with {num} points this season",
]
TECH_TEMPLATES = [
    "the startup {company} raised ${num} million to build ai chips",
    "{company} released a new smartphone with a faster processor",
    "a security flaw in {company}'s cloud platform exposed user data",
    "{company} open sourced its machine learning framework today",
    "the new {company} laptop ships with {num} gigabytes of memory",
]
TEAMS = ["tigers", "rockets", "falcons", "sharks", "wolves", "hawks"]
PLAYERS = ["jordan lee", "sam ortiz", "alex kim", "casey wright", "dana moss"]
COMPANIES = ["nexatech", "cloudware", "bytecore", "quantix", "datafold"]


def make_dataset(n_per_class=250, seed=0):
    rng = random.Random(seed)
    data = []
    for _ in range(n_per_class):
        t = rng.choice(SPORTS_TEMPLATES)
        s = t.format(team=rng.choice(TEAMS), team2=rng.choice(TEAMS),
                     player=rng.choice(PLAYERS), num=rng.randint(1, 99),
                     num2=rng.randint(1, 99))
        data.append((s, 0))
        t = rng.choice(TECH_TEMPLATES)
        s = t.format(company=rng.choice(COMPANIES), num=rng.randint(1, 99))
        data.append((s, 1))
    rng.shuffle(data)
    return data


def encode_batch(batch, max_length, device):
    xs = torch.stack([quantize(text, max_length) for text, _ in batch])
    ys = torch.tensor([label for _, label in batch], dtype=torch.long)
    return xs.to(device), ys.to(device)


def run_epoch(model, data, device, batch_size, max_length, optimizer=None):
    criterion = nn.CrossEntropyLoss()
    total_loss, correct = 0.0, 0
    model.train(optimizer is not None)
    for i in range(0, len(data), batch_size):
        xs, ys = encode_batch(data[i:i + batch_size], max_length, device)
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
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--fc_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = make_dataset()
    split = int(0.8 * len(data))
    train_data, test_data = data[:split], data[split:]

    model = CharCNN(num_classes=2, max_length=args.max_length,
                    channels=args.channels, fc_dim=args.fc_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_data, device,
                                          args.batch_size, args.max_length, optimizer)
        with torch.no_grad():
            test_loss, test_acc = run_epoch(model, test_data, device,
                                            args.batch_size, args.max_length)
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.3f} "
              f"| test loss {test_loss:.4f} acc {test_acc:.3f}")
    return test_acc


if __name__ == "__main__":
    main()
