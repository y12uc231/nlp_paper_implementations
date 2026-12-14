"""Pre-train a small BERT with Masked LM + Next Sentence Prediction.

Sentence pairs come from the built-in corpus: 50% adjacent pairs (IsNext),
50% random pairs (NotNext), exactly as in sec. 3.2 of the paper. After
training, the script shows NSP accuracy and fills in a few masked sentences.

Usage (from repo root):
    python src/bert/train.py --steps 2000
(NSP sits at chance for the first ~1500 steps, then breaks through.)
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from bert.model import BertForPreTraining, mask_tokens
from utilities.toy_corpus import generate_chained_sentences

PAD, CLS, SEP, MASK, UNK = 0, 1, 2, 3, 4
SPECIALS = {"<pad>": PAD, "[CLS]": CLS, "[SEP]": SEP, "[MASK]": MASK, "<unk>": UNK}


def build_vocab(sentences):
    vocab = dict(SPECIALS)
    for sent in sentences:
        for tok in sent:
            vocab.setdefault(tok, len(vocab))
    return vocab


def make_example(sentences, idx, vocab, rng):
    """[CLS] A [SEP] B [SEP] with 50% real next sentence (label 0 = IsNext)."""
    sent_a = sentences[idx]
    if rng.random() < 0.5 and idx + 1 < len(sentences):
        sent_b, label = sentences[idx + 1], 0
    else:
        sent_b, label = sentences[rng.randrange(len(sentences))], 1
    tokens = ([CLS] + [vocab[t] for t in sent_a] + [SEP]
              + [vocab[t] for t in sent_b] + [SEP])
    segments = [0] * (len(sent_a) + 2) + [1] * (len(sent_b) + 1)
    return tokens, segments, label


def make_batch(sentences, vocab, batch_size, device, rng):
    rows = [make_example(sentences, rng.randrange(len(sentences)), vocab, rng)
            for _ in range(batch_size)]
    width = max(len(t) for t, _, _ in rows)
    token_ids = torch.full((batch_size, width), PAD, dtype=torch.long)
    segment_ids = torch.zeros(batch_size, width, dtype=torch.long)
    nsp_labels = torch.empty(batch_size, dtype=torch.long)
    for i, (tokens, segments, label) in enumerate(rows):
        token_ids[i, :len(tokens)] = torch.tensor(tokens)
        segment_ids[i, :len(segments)] = torch.tensor(segments)
        nsp_labels[i] = label
    return token_ids.to(device), segment_ids.to(device), nsp_labels.to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Chained corpus: each sentence's subject = previous sentence's object,
    # so IsNext vs NotNext is actually learnable.
    sentences = generate_chained_sentences(n=1000)
    vocab = build_vocab(sentences)
    inv_vocab = {i: w for w, i in vocab.items()}

    model = BertForPreTraining(len(vocab), d_model=args.d_model,
                               num_layers=args.num_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    mlm_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    nsp_criterion = nn.CrossEntropyLoss()

    model.train()
    for step in range(1, args.steps + 1):
        token_ids, segment_ids, nsp_labels = make_batch(sentences, vocab,
                                                        args.batch_size, device, rng)
        masked_ids, mlm_labels = mask_tokens(token_ids, len(vocab), MASK,
                                             special_ids=(PAD, CLS, SEP))
        mlm_logits, nsp_logits = model(masked_ids, segment_ids)
        mlm_loss = mlm_criterion(mlm_logits.reshape(-1, len(vocab)),
                                 mlm_labels.reshape(-1))
        nsp_loss = nsp_criterion(nsp_logits, nsp_labels)
        loss = mlm_loss + nsp_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % max(1, args.steps // 6) == 0:
            nsp_acc = (nsp_logits.argmax(1) == nsp_labels).float().mean().item()
            print(f"step {step:4d} | mlm loss {mlm_loss.item():.4f} "
                  f"| nsp loss {nsp_loss.item():.4f} | nsp acc {nsp_acc:.3f}")

    # Demo: fill in masked words.
    model.eval()
    print("\nmasked-word predictions:")
    demo = [("the old sailor [MASK] a young girl in the harbor .", 3),
            ("a brave fox chased the small rabbit in the [MASK] .", 9)]
    with torch.no_grad():
        for text, masked_pos in demo:
            tokens = [CLS] + [vocab.get(t, UNK) for t in text.split()] + [SEP]
            token_ids = torch.tensor([tokens], device=device)
            segment_ids = torch.zeros_like(token_ids)
            mlm_logits, _ = model(token_ids, segment_ids)
            top = mlm_logits[0, masked_pos + 1].topk(3).indices.tolist()  # +1 for [CLS]
            print(f"  {text}")
            print(f"    top-3: {[inv_vocab[i] for i in top]}")


if __name__ == "__main__":
    main()
