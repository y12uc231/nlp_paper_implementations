"""Train or evaluate the recurrent models on one UTF-8 example per line.

python -m src.lstm_LM.train --train-file train.txt --test-file test.txt --save lm.pt
python -m src.lstm_LM.train --load lm.pt --epochs 0 --prompt '2+3='
"""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

if __package__:
    from .model import RNNLanguageModel
else:  # Also support python src/lstm_LM/train.py.
    from model import RNNLanguageModel


# All 256 bytes have distinct IDs. No tokenizer files or held-out data are needed.
PAD, BOS, EOS, OFFSET = 0, 1, 2, 3
VOCAB_SIZE = 256 + OFFSET


def encode_text(text, add_eos=True):
    ids = [BOS] + [b + OFFSET for b in text.encode("utf-8")]
    if add_eos:
        ids.append(EOS)
    return torch.tensor(ids)


def make_loader(path, sequence_length, batch_size, shuffle=False):
    """Keep every transition, including the one across each chunk boundary."""
    chunks = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            ids = encode_text(line.rstrip("\n"))
            for start in range(0, len(ids) - 1, sequence_length):
                chunks.append(ids[start : start + sequence_length + 1])
    if not chunks:
        raise ValueError(f"No examples in {path}")
    return DataLoader(
        chunks, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_train_fn
    )


def collate_train_fn(batch):
    padded = pad_sequence(batch, batch_first=True, padding_value=PAD)
    return padded[:, :-1], padded[:, 1:]


def run_epoch(model, loader, device, optimizer=None):
    """Start each independent chunk with zero state and weight metrics by target count."""
    training = optimizer is not None
    model.train(training)
    total_nll = correct = count = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=PAD)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
            valid = y.ne(PAD)
            n = valid.sum().item()
            count += n
            total_nll += loss.item() * n
            correct += (logits.argmax(-1).eq(y) & valid).sum().item()
    return {
        "loss": total_nll / count,
        "perplexity": math.exp(total_nll / count),
        "accuracy": correct / count,
    }


@torch.no_grad()
def _generate(model, prompt, max_length):
    """Greedy continuation. Consume the prompt once, then just the newest byte."""
    model.eval()
    x = (
        encode_text(prompt, add_eos=False)
        .unsqueeze(0)
        .to(next(model.parameters()).device)
    )
    state = None
    output = bytearray()
    for _ in range(max_length + 1):
        logits, state = model(x, state)
        # EOS and the 256 bytes are the only possible targets.
        x = logits[:, -1, EOS:].argmax(-1, keepdim=True) + EOS
        token = x.item()
        if token == EOS:
            return output.decode("utf-8", errors="replace"), True
        if len(output) == max_length:
            break
        output.append(token - OFFSET)
    return output.decode("utf-8", errors="replace"), False


def generate_text(model, prompt, max_length=60):
    return _generate(model, prompt, max_length)[0]


def completion_accuracy(model, path, max_length):
    """Optional exact-match metric for the original 'expression=answer' task."""
    correct = count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            left, sep, answer = line.partition("=")
            if sep:
                prediction, finished = _generate(model, left + sep, max_length)
                correct += finished and prediction.strip() == answer.strip()
                count += 1
    if not count:
        raise ValueError("--equations needs lines containing '=' in the test file")
    return correct / count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=Path("train.txt"))
    parser.add_argument("--test-file", type=Path)
    parser.add_argument("--cell", choices=("rnn", "lstm"), default="lstm")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", type=Path)
    parser.add_argument(
        "--load", type=Path, help="Initialize from a saved model and its cell type"
    )
    parser.add_argument(
        "--equations", action="store_true", help="Evaluate '=' completions on test data"
    )
    parser.add_argument(
        "--prompt", help="Generate a continuation after training or loading"
    )
    parser.add_argument(
        "--max-length", type=int, default=60, help="Maximum generated bytes"
    )
    args = parser.parse_args(argv)
    if args.equations and not args.test_file:
        parser.error("--equations requires --test-file")
    if args.epochs < 0 or (args.epochs == 0 and not args.load):
        parser.error(
            "Use positive epochs for training or --epochs 0 with --load for inference"
        )
    if min(args.batch_size, args.sequence_length, args.max_length) < 1:
        parser.error("Batch size and lengths must be positive")

    if args.lr <= 0:
        parser.error("Learning rate must be positive")
    if args.save and any(
        args.save.resolve() == source.resolve()
        for source in (args.train_file, args.test_file)
        if source
    ):
        parser.error("A checkpoint would overwrite the input data")

    if args.save and any(
        path and args.save.resolve() == path.resolve()
        for path in (args.train_file, args.test_file)
    ):
        parser.error("checkpoint would overwrite an input file")
    torch.manual_seed(args.seed)
    config = {"vocab_size": VOCAB_SIZE, "cell": args.cell}
    if args.load:
        checkpoint = torch.load(args.load, weights_only=True, map_location="cpu")
        config = checkpoint["config"]
    model = RNNLanguageModel(**config)
    if args.load:
        model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device)

    if args.epochs:
        train = make_loader(
            args.train_file, args.sequence_length, args.batch_size, shuffle=True
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        for epoch in range(1, args.epochs + 1):
            print("train", epoch, run_epoch(model, train, args.device, optimizer))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": config, "state_dict": model.state_dict()}, args.save)
    if args.test_file:
        test = make_loader(args.test_file, args.sequence_length, args.batch_size)
        print("test", run_epoch(model, test, args.device))
        if args.equations:
            print(
                "exact_match",
                completion_accuracy(model, args.test_file, args.max_length),
            )
    if args.prompt is not None:
        print(args.prompt + generate_text(model, args.prompt, args.max_length))


if __name__ == "__main__":
    main()
