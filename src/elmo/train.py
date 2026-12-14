"""Pretrain the ELMo biLM, then use frozen ELMo features on a downstream task.

Stage 1: train the bidirectional LM (forward NLL + backward NLL) on the
built-in corpus.
Stage 2: freeze the biLM and train only the scalar mix + a per-token linear
head on a POS-style tagging task (the paper evaluates ELMo on tagging tasks
like NER and SRL). The learned per-layer mixing weights are printed at the
end — the paper's key observation is that different biLM layers carry
different kinds of information, and each task learns its own mix.

Usage (from repo root):
    python src/elmo/train.py --bilm_epochs 3 --task_epochs 10
"""
import argparse
import math
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from elmo.model import BiLM, ElmoTagger
from utilities.toy_corpus import generate_sentences

CHAR_PAD = 0

# Template sentences are: DET ADJ NOUN VERB DET ADJ NOUN PREP DET NOUN PUNCT
TAGS = ["DET", "ADJ", "NOUN", "VERB", "PREP", "PUNCT"]
TAG_IDS = {t: i for i, t in enumerate(TAGS)}
SENTENCE_TAGS = ["DET", "ADJ", "NOUN", "VERB", "DET", "ADJ", "NOUN",
                 "PREP", "DET", "NOUN", "PUNCT"]


def build_char_vocab(sentences):
    vocab = {"<pad>": CHAR_PAD, "{": 1, "}": 2}
    for sent in sentences:
        for word in sent:
            for ch in word:
                vocab.setdefault(ch, len(vocab))
    return vocab


def encode_words(words, char_vocab, max_word_len=12):
    rows = []
    for w in words:
        ids = [1] + [char_vocab.get(c, CHAR_PAD) for c in w[:max_word_len - 2]] + [2]
        rows.append(ids + [CHAR_PAD] * (max_word_len - len(ids)))
    return rows


def batches(sentences, char_vocab, word_vocab, batch_size, device):
    for i in range(0, len(sentences), batch_size):
        chunk = sentences[i:i + batch_size]
        if len({len(s) for s in chunk}) != 1:
            continue  # toy corpus sentences all share a length; skip ragged tails
        char_ids = torch.tensor([encode_words(s, char_vocab) for s in chunk],
                                device=device)
        word_ids = torch.tensor([[word_vocab[w] for w in s] for s in chunk],
                                device=device)
        yield char_ids, word_ids


def train_bilm(bilm, sentences, char_vocab, word_vocab, device, epochs, lr):
    optimizer = torch.optim.Adam(bilm.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        total, count = 0.0, 0
        for char_ids, word_ids in batches(sentences, char_vocab, word_vocab, 32, device):
            fwd_logits, bwd_logits, _ = bilm(char_ids)
            # forward LM: position t predicts word t+1; backward: t predicts t-1.
            loss = (criterion(fwd_logits[:, :-1].reshape(-1, fwd_logits.size(-1)),
                              word_ids[:, 1:].reshape(-1))
                    + criterion(bwd_logits[:, 1:].reshape(-1, bwd_logits.size(-1)),
                                word_ids[:, :-1].reshape(-1)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            count += 1
        ppl = math.exp(total / count / 2)  # average of the two directions
        print(f"  biLM epoch {epoch} | joint loss {total / count:.4f} | ~ppl {ppl:.2f}")


def make_task_data(n, seed):
    """Per-token tagging task: label every token with its part of speech."""
    rng = random.Random(seed)
    sentences = generate_sentences(n=n, seed=seed)
    data = [(sent, [TAG_IDS[t] for t in SENTENCE_TAGS]) for sent in sentences]
    rng.shuffle(data)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bilm_epochs", type=int, default=3)
    parser.add_argument("--task_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sentences = generate_sentences(n=600)
    char_vocab = build_char_vocab(sentences)
    words = sorted({w for s in sentences for w in s})
    word_vocab = {w: i for i, w in enumerate(words)}

    bilm = BiLM(len(char_vocab), len(word_vocab)).to(device)
    print("stage 1: pretraining the bidirectional LM")
    train_bilm(bilm, sentences, char_vocab, word_vocab, device,
               args.bilm_epochs, args.lr)

    print("\nstage 2: frozen ELMo features + scalar mix on a POS tagging task")
    data = make_task_data(400, seed=1)
    split = int(0.8 * len(data))
    train_data, test_data = data[:split], data[split:]

    tagger = ElmoTagger(bilm, num_tags=len(TAGS)).to(device)
    trainable = [p for p in tagger.parameters() if p.requires_grad]
    print(f"  trainable params: {sum(p.numel() for p in trainable)} "
          f"(biLM is frozen: {sum(p.numel() for p in bilm.parameters())} params)")
    optimizer = torch.optim.Adam(trainable, lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    def run(dataset, optimize):
        correct, total = 0, 0
        for i in range(0, len(dataset), 32):
            chunk = dataset[i:i + 32]
            char_ids = torch.tensor([encode_words(s, char_vocab) for s, _ in chunk],
                                    device=device)
            labels = torch.tensor([y for _, y in chunk], device=device)  # (B, T)
            logits = tagger(char_ids)                                     # (B, T, tags)
            if optimize:
                loss = criterion(logits.reshape(-1, len(TAGS)), labels.reshape(-1))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            correct += (logits.argmax(-1) == labels).sum().item()
            total += labels.numel()
        return correct / total

    for epoch in range(1, args.task_epochs + 1):
        train_acc = run(train_data, optimize=True)
        with torch.no_grad():
            test_acc = run(test_data, optimize=False)
        print(f"  task epoch {epoch:2d} | train acc {train_acc:.3f} | test acc {test_acc:.3f}")

    mix = torch.softmax(tagger.scalar_mix.weights.detach(), dim=0).tolist()
    print("\nlearned scalar-mix weights (token layer, lstm layer 1, lstm layer 2):")
    print("  " + "  ".join(f"{w:.3f}" for w in mix),
          f"| gamma {tagger.scalar_mix.gamma.item():.3f}")
    return test_acc


if __name__ == "__main__":
    main()
