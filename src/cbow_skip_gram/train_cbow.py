"""Train CBOW or Skip-gram on lines of whitespace-separated tokens."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

if not __package__:
    # Preserve the original direct script invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cbow_skip_gram import CBOW, SkipGram
from src.utilities import data_prep_from_file


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        total += F.cross_entropy(
            model(batch[:, :-1]), batch[:, -1], reduction="sum"
        ).item()
    return total / len(loader.dataset) if len(loader.dataset) else None


def train(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--model", choices=("cbow", "skipgram"), default="cbow")
    parser.add_argument("--embedding-dims", "--embedding_dims", type=int, default=32)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--context-len", type=int, default=2, help="window radius")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--negatives", type=int, default=0, help="noise samples, 0 for full softmax"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(args)
    if args.epochs <= 0 or args.negatives < 0:
        parser.error("epochs must be positive and negatives must be nonnegative")
    if args.save and args.save.resolve() == args.data_file.resolve():
        parser.error("checkpoint would overwrite the training corpus")
    torch.manual_seed(args.seed)
    train_dl, valid_dl, test_dl, vocab = data_prep_from_file(
        args.data_file,
        args.batch_size,
        args.context_len,
        model=args.model,
        seed=args.seed,
    )
    network = CBOW if args.model == "cbow" else SkipGram
    model = network(vocab.vocab_size, args.embedding_dims).to(args.device)
    noise = vocab.noise_distribution().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in train_dl:
            batch = batch.to(args.device)
            words, targets = batch[:, :-1], batch[:, -1]
            optimizer.zero_grad(set_to_none=True)
            if args.negatives:
                ids = torch.multinomial(
                    noise, len(batch) * args.negatives, replacement=True
                )
                loss = model.negative_sampling_loss(
                    words, targets, ids.view(len(batch), -1)
                )
            else:
                loss = F.cross_entropy(model(words), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(
            {
                "epoch": epoch,
                "training_loss": total / len(train_dl.dataset),
                "valid_cross_entropy": evaluate(model, valid_dl, args.device),
            }
        )
    print({"test_cross_entropy": evaluate(model, test_dl, args.device)})
    if args.save:
        torch.save(
            {
                "model": model.state_dict(),
                "vocabulary": vocab.itos,
                "architecture": args.model,
                "embedding_dims": args.embedding_dims,
            },
            args.save,
        )
    return model


if __name__ == "__main__":
    train()
