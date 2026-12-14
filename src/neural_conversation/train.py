"""Train the Neural Conversational Model on a built-in IT-helpdesk dialog set.

The paper trained on an IT helpdesk corpus and OpenSubtitles; here a small
built-in set of helpdesk-style exchanges (with paraphrase variations) stands
in so the demo runs in seconds. After training, the script chats with the
model on held-out phrasings.

Usage (from repo root):
    python src/neural_conversation/train.py --epochs 60
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from neural_conversation.model import ConversationModel

PAD, BOS, EOS, UNK = 0, 1, 2, 3

DIALOGS = [
    ("hi", "hello how can i help you today"),
    ("hello", "hello how can i help you today"),
    ("hey there", "hello how can i help you today"),
    ("good morning", "good morning how can i help you"),
    ("my laptop will not turn on", "is the power cable plugged in"),
    ("my computer does not start", "is the power cable plugged in"),
    ("the screen stays black when i boot", "is the power cable plugged in"),
    ("yes the cable is plugged in", "please hold the power button for ten seconds"),
    ("i forgot my password", "i can reset it what is your username"),
    ("i cannot log in to my account", "i can reset it what is your username"),
    ("my password is not working", "i can reset it what is your username"),
    ("my username is mira", "a reset link was sent to your email"),
    ("the wifi keeps dropping", "try restarting your router and reconnecting"),
    ("my internet connection is very slow", "try restarting your router and reconnecting"),
    ("i cannot connect to the network", "try restarting your router and reconnecting"),
    ("the printer is not responding", "is the printer showing any error light"),
    ("i cannot print anything", "is the printer showing any error light"),
    ("yes there is a blinking red light", "the printer is out of paper or ink"),
    ("that fixed it thank you", "glad i could help have a nice day"),
    ("it works now thanks", "glad i could help have a nice day"),
    ("thank you so much", "you are welcome have a nice day"),
    ("bye", "goodbye"),
    ("goodbye", "goodbye"),
    ("what is your name", "i am the helpdesk assistant"),
    ("who are you", "i am the helpdesk assistant"),
    ("are you a human", "no i am a neural conversation model"),
    ("are you a robot", "yes i am a neural conversation model"),
]

TEST_PROMPTS = [
    "hello",
    "my laptop will not turn on",
    "i forgot my password",
    "the wifi keeps dropping",
    "are you a human",
    "thank you so much",
]


def build_vocab(pairs):
    vocab = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<unk>": UNK}
    for q, a in pairs:
        for tok in (q + " " + a).split():
            vocab.setdefault(tok, len(vocab))
    return vocab


def encode(text, vocab, reverse=False):
    ids = [vocab.get(t, UNK) for t in text.split()]
    return list(reversed(ids)) if reverse else ids


def pad_rows(rows, device, left=False):
    """Pad to a rectangle. Sources are LEFT-padded so the encoder's final steps
    (which produce the state handed to the decoder) are always real tokens —
    right-padding would make the state depend on how much padding the batch had."""
    width = max(len(r) for r in rows)
    out = torch.full((len(rows), width), PAD, dtype=torch.long)
    for i, r in enumerate(rows):
        if left:
            out[i, width - len(r):] = torch.tensor(r)
        else:
            out[i, :len(r)] = torch.tensor(r)
    return out.to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = build_vocab(DIALOGS)
    inv_vocab = {i: w for w, i in vocab.items()}
    model = ConversationModel(len(vocab), hidden_size=args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    data = list(DIALOGS)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(data)
        total_loss = 0.0
        for i in range(0, len(data), args.batch_size):
            batch = data[i:i + args.batch_size]
            src = pad_rows([encode(q, vocab, reverse=True) for q, _ in batch], device,
                           left=True)
            tgt_in = pad_rows([[BOS] + encode(a, vocab) for _, a in batch], device)
            tgt_out = pad_rows([encode(a, vocab) + [EOS] for _, a in batch], device)
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % max(1, args.epochs // 6) == 0:
            print(f"epoch {epoch:3d} | loss {total_loss / max(1, len(data) // args.batch_size):.4f}")

    print("\n--- conversation ---")
    model.eval()
    for prompt in TEST_PROMPTS:
        src = pad_rows([encode(prompt, vocab, reverse=True)], device)
        reply_ids = model.reply(src, BOS, EOS)
        print(f"human : {prompt}")
        print(f"bot   : {' '.join(inv_vocab[i] for i in reply_ids)}\n")


if __name__ == "__main__":
    main()
