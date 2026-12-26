"""Train on UTF-8 source<TAB>target lines and evaluate greedy held-out replies.

python -m experiments.translation --model nmt --train-file train.tsv --test-file test.tsv
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.seq2seq import BahdanauNMT, ConversationModel, Transformer

MODELS = {
    "nmt": BahdanauNMT,
    "conversation": ConversationModel,
    "transformer": Transformer,
}
PAD, BOS, EOS, UNK = range(4)


def read_pairs(path, max_len):
    """Whitespace-tokenize, preserving case. Each side needs space for EOS."""
    pairs = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            fields = [field.split() for field in line.split("\t")]
            if len(fields) != 2 or not all(fields):
                raise ValueError(f"{path}:{number} expected source<TAB>target")
            if max(map(len, fields)) + 1 > max_len:
                raise ValueError(f"{path}:{number} increase --max-len to fit this pair")
            pairs.append(fields)
    if not pairs:
        raise ValueError(f"No pairs in {path}")
    return pairs


def vocabulary(sentences):
    words = sorted({word for sentence in sentences for word in sentence})
    return {word: i for i, word in enumerate(words, start=4)}


def make_loader(pairs, src_vocab, tgt_vocab, batch_size, shuffle=False):
    def collate(batch):
        sources, targets = [], []
        for src, tgt in batch:
            sources.append(torch.tensor([src_vocab.get(w, UNK) for w in src] + [EOS]))
            targets.append(
                torch.tensor([BOS] + [tgt_vocab.get(w, UNK) for w in tgt] + [EOS])
            )
        return pad_sequence(sources, batch_first=True), pad_sequence(
            targets, batch_first=True
        )

    return DataLoader(pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def exact_matches(predicted, expected):
    """Compare every token including EOS. An unknown reference cannot be reproduced."""
    width = max(predicted.size(1), expected.size(1))
    predicted = F.pad(predicted, (0, width - predicted.size(1)), value=PAD)
    expected = F.pad(expected, (0, width - expected.size(1)), value=PAD)
    return (predicted.eq(expected) & expected.ne(UNK)).all(dim=1)


@torch.no_grad()
def evaluate(model, loader, device, max_len):
    model.eval()
    total_nll = tokens = correct = examples = 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        labels = tgt[:, 1:]
        total_nll += F.cross_entropy(
            logits.transpose(1, 2), labels, ignore_index=PAD, reduction="sum"
        ).item()
        tokens += labels.ne(PAD).sum().item()
        predicted = model.generate(src, BOS, EOS, max_len)
        correct += exact_matches(predicted, labels).sum().item()
        examples += src.size(0)
    return {
        "loss": total_nll / tokens,
        "exact_match": correct / examples,
        "examples": examples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default="nmt")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-len", type=int, default=64, help="Tokens per side including EOS"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="Linear warmup to --lr followed by inverse square root decay",
    )
    parser.add_argument(
        "--save", type=Path, help="Save weights and training vocabularies"
    )
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.max_len, args.lr) <= 0:
        parser.error(
            "Epochs, batch size, sequence length and learning rate must be positive"
        )
    if args.warmup_steps < 0 or not 0 <= args.label_smoothing < 1:
        parser.error("Use nonnegative warmup steps and label smoothing in [0, 1)")

    if args.save and any(
        path and args.save.resolve() == path.resolve()
        for path in (args.train_file, args.test_file)
    ):
        parser.error("checkpoint would overwrite an input file")
    torch.manual_seed(args.seed)
    train = read_pairs(args.train_file, args.max_len)
    test = read_pairs(args.test_file, args.max_len)
    src_vocab = vocabulary(src for src, _ in train)
    tgt_vocab = vocabulary(tgt for _, tgt in train)
    train_loader = make_loader(
        train, src_vocab, tgt_vocab, args.batch_size, shuffle=True
    )
    test_loader = make_loader(test, src_vocab, tgt_vocab, args.batch_size)
    config = {
        "src_vocab_size": len(src_vocab) + 4,
        "tgt_vocab_size": len(tgt_vocab) + 4,
    }
    if args.model == "transformer":
        config["max_len"] = args.max_len
    model = MODELS[args.model](**config).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    step = 0
    for epoch in range(1, args.epochs + 1):
        total = tokens = 0
        for src, tgt in train_loader:
            step += 1
            if args.warmup_steps:
                ratio = step / args.warmup_steps
                optimizer.param_groups[0]["lr"] = args.lr * min(ratio, ratio**-0.5)
            src, tgt = src.to(args.device), tgt.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(
                logits.transpose(1, 2),
                tgt[:, 1:],
                ignore_index=PAD,
                label_smoothing=args.label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            count = tgt[:, 1:].ne(PAD).sum().item()
            total += loss.item() * count
            tokens += count
        print("train", epoch, {"loss": total / tokens})
    if args.save:
        torch.save(
            {
                "model": args.model,
                "config": config,
                "state_dict": model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
            },
            args.save,
        )
    print("test", evaluate(model, test_loader, args.device, args.max_len))


if __name__ == "__main__":
    main()
