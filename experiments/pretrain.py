"""Train a small BERT on UTF-8 text, one sentence per line, blank lines between documents.

Example: python -m experiments.pretrain corpus.txt --epochs 5 --output bert.pt
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from src.bert import BERT, IGNORE, WordPiece, pretraining_batch


def read_corpus(path):
    """Build a whole-word vocabulary and tokenize a small in-memory corpus."""
    docs = []
    document = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                document.append(line.strip())
            elif document:
                docs.append(document)
                document = []
    if document:
        docs.append(document)
    vocabulary = sorted({w for doc in docs for s in doc for w in WordPiece.split(s)})
    tokenizer = WordPiece(vocabulary)
    encoded = [[tokenizer.encode(s) for s in doc] for doc in docs]
    return encoded, vocabulary, len(tokenizer)


def train_epoch(model, optimizer, data, batch_size, device):
    """Optimize the sum of mean MLM and NSP losses. Track each denominator."""
    model.train()
    mlm_sum = nsp_sum = 0.0
    n_tokens = n_pairs = 0
    for start in range(0, len(data[0]), batch_size):
        ids, segments, targets, labels = (
            tensor[start : start + batch_size].to(device) for tensor in data
        )
        optimizer.zero_grad(set_to_none=True)
        mlm, nsp = model(ids, segments)
        token_loss = F.cross_entropy(mlm.transpose(1, 2), targets, ignore_index=IGNORE)
        pair_loss = F.cross_entropy(nsp, labels)
        (token_loss + pair_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        count = (targets != IGNORE).sum().item()
        mlm_sum += token_loss.item() * count
        nsp_sum += pair_loss.item() * len(ids)
        n_tokens += count
        n_pairs += len(ids)
    return mlm_sum / n_tokens, nsp_sum / n_pairs


@torch.no_grad()
def evaluate_masks(model, docs, vocab_size, max_len, seeds, device):
    """Score fresh corruptions and random pairs on the same underlying text."""
    model.eval()
    correct_tokens = tokens = correct_pairs = pairs = 0
    for seed in seeds:
        batch = pretraining_batch(docs, vocab_size, seed, max_len)
        ids, segments, targets, labels = (tensor.to(device) for tensor in batch)
        mlm, nsp = model(ids, segments)
        correct_tokens += mlm.argmax(-1).eq(targets).sum().item()
        tokens += targets.ne(IGNORE).sum().item()
        correct_pairs += nsp.argmax(-1).eq(labels).sum().item()
        pairs += len(labels)
    return {
        "mlm_accuracy": correct_tokens / tokens,
        "nsp_accuracy": correct_pairs / pairs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path, default=Path("bert.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--eval-draws",
        type=int,
        default=0,
        help="Evaluate fresh masks and negative pairs on the same text",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0 or args.max_len < 5:
        parser.error(
            "use positive epochs, batch size and learning rate, max length >= 5"
        )
    if args.eval_draws < 0:
        parser.error("eval-draws must be nonnegative")
    if args.corpus.resolve() == args.output.resolve():
        parser.error("checkpoint would overwrite the training corpus")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    docs, vocabulary, vocab_size = read_corpus(args.corpus)
    config = {
        "vocab_size": vocab_size,
        "max_len": args.max_len,
        "d_model": 32,
        "num_heads": 4,
        "num_layers": 2,
        "dropout": 0.1,
    }
    model = BERT(**config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    first = args.seed + args.epochs
    evaluation_seeds = range(first, first + args.eval_draws)
    if args.eval_draws:
        print(
            "before",
            evaluate_masks(
                model, docs, vocab_size, args.max_len, evaluation_seeds, args.device
            ),
        )
    for epoch in range(args.epochs):
        try:
            data = pretraining_batch(docs, vocab_size, args.seed + epoch, args.max_len)
        except ValueError as error:
            parser.error(str(error))
        mlm, nsp = train_epoch(model, optimizer, data, args.batch_size, args.device)
        print(
            f"epoch={epoch + 1} pairs={len(data[0])} mlm_loss={mlm:.5f} nsp_loss={nsp:.5f}"
        )
    if args.eval_draws:
        print(
            "after",
            evaluate_masks(
                model, docs, vocab_size, args.max_len, evaluation_seeds, args.device
            ),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "config": config, "vocabulary": vocabulary},
        args.output,
    )


if __name__ == "__main__":
    main()
