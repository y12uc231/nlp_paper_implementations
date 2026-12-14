"""Tiny built-in corpora so every demo in this repo runs with zero downloads.

Two flavors:
  - TINY_STORY: a fixed short text for character-level language models.
  - generate_sentences(): template-generated English sentences with learnable
    statistics (small vocabulary, consistent syntax) for word-level LMs.
"""
import random

TINY_STORY = (
    "once upon a time there was a small village by the sea. the people of the "
    "village fished in the morning and told stories in the evening. a young "
    "girl named mira loved the stories most of all. every night she sat by "
    "the fire and listened to the old sailor talk about distant lands.\n"
    "one summer a great storm came to the village. the boats were broken and "
    "the nets were lost. the people were afraid, but mira remembered a story "
    "about a hidden bay where the water was always calm. she led the fishers "
    "over the hills to the bay, and there they found safe water and more fish "
    "than they had ever seen.\n"
    "when the storm passed, the village built a new harbor in the hidden bay. "
    "the old sailor smiled and said that stories are maps for those who "
    "listen. mira grew up to be a sailor herself, and she told her own "
    "stories by the fire, so that the children of the village would always "
    "know the way to calm water.\n"
)

_DETS = ["the", "a"]
_ADJS = ["small", "old", "young", "quiet", "bright", "hungry", "brave", "tired"]
_NOUNS = ["fox", "rabbit", "sailor", "girl", "dog", "bird", "farmer", "child"]
_VERBS = ["chased", "watched", "followed", "found", "helped", "called", "saw", "liked"]
_PLACES = ["forest", "village", "harbor", "garden", "meadow", "valley", "market", "shore"]


def generate_sentences(n=500, seed=0):
    """Return a list of token lists like: the old sailor helped a young girl in the harbor ."""
    rng = random.Random(seed)
    sentences = []
    for _ in range(n):
        tokens = [rng.choice(_DETS), rng.choice(_ADJS), rng.choice(_NOUNS),
                  rng.choice(_VERBS), rng.choice(_DETS), rng.choice(_ADJS),
                  rng.choice(_NOUNS), "in", "the", rng.choice(_PLACES), "."]
        sentences.append(tokens)
    return sentences


def generate_chained_sentences(n=500, seed=0):
    """Like generate_sentences, but consecutive sentences are COHERENT: each
    sentence's subject is the previous sentence's object. Gives next-sentence
    prediction (BERT's NSP) a learnable signal."""
    rng = random.Random(seed)
    sentences = []
    subject = rng.choice(_NOUNS)
    for _ in range(n):
        obj = rng.choice(_NOUNS)
        tokens = ["the", rng.choice(_ADJS), subject, rng.choice(_VERBS),
                  "the", rng.choice(_ADJS), obj, "in", "the",
                  rng.choice(_PLACES), "."]
        sentences.append(tokens)
        subject = obj
    return sentences


def build_word_vocab(sentences, specials=("<pad>", "<unk>", "<bos>", "<eos>")):
    vocab = {}
    for s in specials:
        vocab[s] = len(vocab)
    for sent in sentences:
        for tok in sent:
            vocab.setdefault(tok, len(vocab))
    return vocab
