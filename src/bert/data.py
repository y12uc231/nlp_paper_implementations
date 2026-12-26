"""WordPiece segmentation and BERT's two pretraining tasks."""

import itertools
import random
import re

import torch
from torch.nn.utils.rnn import pad_sequence

SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
PAD, UNK, CLS, SEP, MASK = range(len(SPECIAL_TOKENS))
IGNORE = -100


class WordPiece:
    """Greedy longest-match tokenizer given a vocabulary, e.g. ["play", "##ing"].

    Use a lowercased vocabulary, without the five reserved tokens. Pre-tokenization
    lowercases text and splits words and punctuation. Vocabulary learning and the
    full multilingual normalization pipeline are outside the model.
    """

    def __init__(self, vocabulary):
        self.tokens = (*SPECIAL_TOKENS, *vocabulary)
        self.ids = {word: i for i, word in enumerate(self.tokens)}
        if len(self.ids) != len(self.tokens):
            raise ValueError(
                "Expected unique vocabulary entries without special tokens"
            )

    def __len__(self):
        return len(self.tokens)

    def _segment(self, word):
        pieces = []
        start = 0
        while start < len(word):
            prefix = "##" if start else ""
            for end in range(len(word), start, -1):
                piece = prefix + word[start:end]
                if piece in self.ids:
                    pieces.append(self.ids[piece])
                    start = end
                    break
            else:
                # A partially matched word is still one unknown token.
                return [UNK]
        return pieces

    @staticmethod
    def split(text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def encode(self, text):
        return [token for word in self.split(text) for token in self._segment(word)]


def _pad(rows, value=PAD):
    return pad_sequence(
        [torch.tensor(row, dtype=torch.long) for row in rows],
        batch_first=True,
        padding_value=value,
    )


def encode_sentences(sentences):
    """Wrap single tokenized sentences in [CLS] ... [SEP] and right-pad."""
    return _pad([[CLS, *sentence, SEP] for sentence in sentences])


def _mask(ids, vocab_size, rng):
    """Select about 15% of ordinary pieces, with the 80/10/10 corruption rule."""
    candidates = [i for i, token in enumerate(ids) if token >= len(SPECIAL_TOKENS)]
    if not candidates:
        raise ValueError("Each sentence pair must contain a known token")
    targets = [IGNORE] * len(ids)
    for i in rng.sample(candidates, max(1, round(len(candidates) * 0.15))):
        targets[i] = ids[i]
        draw = rng.random()
        if draw < 0.8:
            ids[i] = MASK
        elif draw < 0.9:
            ids[i] = rng.randrange(len(SPECIAL_TOKENS), vocab_size)
        # The remaining 10% keep the original token but still contribute to loss.
    return targets


def _truncate(first, second, max_len):
    """Trim the longer segment first, reserving CLS and two SEP tokens."""
    left, right = len(first), len(second)
    while left + right + 3 > max_len:
        if left > right:
            left -= 1
        else:
            right -= 1
    return tuple(first[:left]), tuple(second[:right])


def _random_next(docs, current, first, positives, max_len, rng):
    """Avoid labeling any genuine pair as negative, even after truncation."""
    index = (current + rng.randrange(1, len(docs))) % len(docs)
    candidate = _truncate(first, rng.choice(docs[index]), max_len)
    if candidate not in positives:
        return candidate
    # Only scan for alternatives on duplicates.
    for _ in range(len(docs)):
        index = (index + 1) % len(docs)
        if index != current:
            pairs = (_truncate(first, s, max_len) for s in docs[index])
            alternatives = [pair for pair in pairs if pair not in positives]
            if alternatives:
                return rng.choice(alternatives)
    raise ValueError("No distinct second sentence in any other document")


def pretraining_batch(docs, vocab_size, seed=7, max_len=128):
    """Create a balanced mini-corpus from documents of unpadded token-ID lists.

    Each adjacent sentence pair gives one positive (label 0) and one random
    continuation from another document (label 1). Change the seed to resample.
    Returns IDs, segment IDs, MLM targets (-100 outside selected positions),
    and NSP labels. All tensors are on CPU. Inputs are left untouched.
    """
    if max_len < 5:
        raise ValueError("max_len must allow two tokens and three special tokens")
    if len(docs) < 2 or not any(len(doc) >= 2 for doc in docs):
        raise ValueError("Need two documents and at least one adjacent pair")
    for doc in docs:
        if not doc:
            raise ValueError("Empty document")
        for sentence in doc:
            if not sentence or any(
                t != UNK and not len(SPECIAL_TOKENS) <= t < vocab_size for t in sentence
            ):
                raise ValueError("Expected nonempty sentences of ordinary IDs or UNK")

    positives = {
        _truncate(a, b, max_len) for doc in docs for a, b in itertools.pairwise(doc)
    }
    rng = random.Random(seed)
    rows = []
    for i, doc in enumerate(docs):
        for first, second in itertools.pairwise(doc):
            positive = _truncate(first, second, max_len)
            negative = _random_next(docs, i, first, positives, max_len, rng)
            for label, (left, right) in enumerate((positive, negative)):
                ids = [CLS, *left, SEP, *right, SEP]
                segments = [0] * (len(left) + 2) + [1] * (len(right) + 1)
                targets = _mask(ids, vocab_size, rng)
                rows.append((ids, segments, targets, label))
    rng.shuffle(rows)
    ids, segments, targets, labels = zip(*rows)
    return _pad(ids), _pad(segments), _pad(targets, IGNORE), torch.tensor(labels)
