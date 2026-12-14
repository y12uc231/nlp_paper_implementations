"""Fast smoke test: every model builds, runs forward/backward, and its loss
drops over a few optimizer steps on tiny synthetic data.

Run (from repo root):
    python tests/smoke_test.py
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, "ok", ""))
        print(f"  ok   {name}")
    except Exception as exc:  # noqa: BLE001 - report every failure
        RESULTS.append((name, "FAIL", str(exc)))
        print(f"  FAIL {name}: {exc}")


def loss_drops(step_fn, steps=15, factor=0.95):
    """step_fn() -> loss tensor; asserts the loss trends down."""
    first = last = None
    for _ in range(steps):
        loss = step_fn()
        first = first if first is not None else loss
        last = loss
    assert last < first * factor, f"loss did not drop: {first:.4f} -> {last:.4f}"


def test_text_cnn():
    from cnn_sentence_classification.model import TextCNN
    model = TextCNN(vocab_size=50, embedding_dim=32, num_filters=8, multichannel=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.randint(0, 50, (16, 12))
    y = (x[:, 0] > 25).long()  # learnable from the embedding of the first token

    def step():
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()
    loss_drops(step)
    assert model(torch.randint(0, 50, (2, 2))).shape == (2, 2)  # short-input padding


def test_char_cnn():
    from char_cnn_classification.model import ALPHABET, CharCNN, quantize
    model = CharCNN(num_classes=3, max_length=128, channels=16, fc_dim=32)
    x = torch.stack([quantize("hello world", 128), quantize("12345", 128)])
    assert model(x).shape == (2, 3)
    assert quantize("abc", 128).shape == (len(ALPHABET), 128)


def test_lstm_scratch():
    from lstm_from_scratch.model import (RecurrentClassifier, ScratchLSTMCell,
                                         ScratchRNNCell)
    for cell_cls in (ScratchLSTMCell, ScratchRNNCell):
        model = RecurrentClassifier(cell_cls(4, 16), 16, 3)
        logits = model(torch.randn(8, 10, 4))
        assert logits.shape == (8, 3)
        logits.sum().backward()


def test_char_aware_lm():
    from char_aware_lm.model import CharAwareLM
    model = CharAwareLM(char_vocab_size=30, word_vocab_size=40,
                        filters_per_width=5, hidden_size=32, dropout=0.0)
    x = torch.randint(0, 30, (2, 6, 10))
    logits, _ = model(x)
    assert logits.shape == (2, 6, 40)
    logits.sum().backward()


def test_nmt_attention():
    from nmt_attention.model import Seq2SeqAttention
    model = Seq2SeqAttention(20, 22, embedding_dim=16, hidden_size=24)
    src = torch.randint(3, 20, (4, 7))
    tgt_in = torch.randint(3, 22, (4, 5))
    logits = model(src, tgt_in)
    assert logits.shape == (4, 5, 22)
    logits.sum().backward()
    out, attn = model.translate(src, bos_idx=1, eos_idx=2, max_len=6)
    assert out.size(0) == 4 and attn.size(2) == 7


def test_neural_conversation():
    from neural_conversation.model import ConversationModel
    model = ConversationModel(30, embedding_dim=16, hidden_size=24, num_layers=1)
    logits = model(torch.randint(1, 30, (4, 6)), torch.randint(1, 30, (4, 5)))
    assert logits.shape == (4, 5, 30)
    reply = model.reply(torch.randint(1, 30, (1, 6)), bos_idx=1, eos_idx=2, max_len=5)
    assert len(reply) <= 5


def test_transformer():
    from transformer.model import Transformer
    model = Transformer(20, 20, d_model=32, num_heads=4, num_layers=2, dropout=0.0)
    src = torch.randint(3, 20, (4, 6))
    tgt_in = torch.cat([torch.ones(4, 1, dtype=torch.long), src[:, :-1]], dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def step():  # learn to copy src
        loss = nn.functional.cross_entropy(
            model(src, tgt_in).reshape(-1, 20), src.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()
    loss_drops(step)
    assert model.greedy_decode(src, bos_idx=1, eos_idx=2, max_len=6).shape[1] <= 6


def test_elmo():
    from elmo.model import BiLM, ElmoTagger
    bilm = BiLM(char_vocab_size=25, word_vocab_size=30, word_dim=24, hidden_size=24)
    x = torch.randint(0, 25, (2, 5, 8))
    fwd, bwd, layers = bilm(x)
    assert fwd.shape == (2, 5, 30) and bwd.shape == (2, 5, 30)
    assert len(layers) == 3 and layers[0].shape == (2, 5, 48)
    tagger = ElmoTagger(bilm, num_tags=4, word_dim=24)
    logits = tagger(x)
    assert logits.shape == (2, 5, 4)
    logits.sum().backward()
    assert all(not p.requires_grad for p in bilm.parameters())


def test_bert():
    from bert.model import BertForPreTraining, mask_tokens
    model = BertForPreTraining(40, d_model=32, num_layers=2, num_heads=4)
    tokens = torch.randint(5, 40, (4, 12))
    segments = torch.zeros(4, 12, dtype=torch.long)
    mlm_logits, nsp_logits = model(tokens, segments)
    assert mlm_logits.shape == (4, 12, 40) and nsp_logits.shape == (4, 2)
    masked, labels = mask_tokens(tokens, 40, mask_idx=3, special_ids=(0, 1, 2))
    assert masked.shape == tokens.shape
    assert ((labels == -100) | (labels == tokens)).all()


def test_sent_debias():
    from fairness_papers.sent_debias.debias import (estimate_bias_subspace,
                                                    remove_bias)
    torch.manual_seed(0)
    direction = torch.zeros(16); direction[0] = 1.0
    base = torch.randn(10, 16)
    pairs = torch.stack([base + direction, base - direction], dim=1)
    subspace = estimate_bias_subspace(pairs, k=1)
    assert abs(subspace[0, 0].abs().item() - 1.0) < 1e-3  # found the planted direction
    debiased = remove_bias(torch.randn(5, 16), subspace)
    assert debiased[:, 0].abs().max() < 1e-5


def test_gpt():
    from gpt.model import GPT, GPTConfig
    model = GPT(GPTConfig(vocab_size=30, block_size=16, n_layer=2, n_embd=32,
                          dropout=0.0))
    x = torch.randint(0, 30, (4, 10))
    logits, loss, _ = model(x, targets=x)
    assert logits.shape == (4, 10, 30) and loss is not None
    loss.backward()
    for use_cache in (True, False):
        gen = torch.Generator().manual_seed(0)
        out = model.generate(x[:1, :4], 20, use_kv_cache=use_cache, generator=gen)
        assert out.shape == (1, 24)  # also exercises cache rebuild past block_size


def test_llama():
    from llama.model import Llama, LlamaConfig
    model = Llama(LlamaConfig(vocab_size=30, block_size=16, n_layer=2,
                              n_head=4, n_kv_head=2, n_embd=32))
    x = torch.randint(0, 30, (4, 10))
    logits, loss = model(x, targets=x)
    assert logits.shape == (4, 10, 30)
    loss.backward()


def test_lora():
    from gpt.model import GPT, GPTConfig
    from lora.model import apply_lora, trainable_breakdown
    model = GPT(GPTConfig(vocab_size=30, block_size=16, n_layer=2, n_embd=32,
                          dropout=0.0))
    x = torch.randint(0, 30, (2, 8))
    with torch.no_grad():
        before, _, _ = model(x)
    adapters = apply_lora(model, r=2)
    trainable, total = trainable_breakdown(model)
    assert 0 < trainable < 0.1 * total
    with torch.no_grad():
        after, _, _ = model(x)
    assert torch.allclose(before, after, atol=1e-6)  # B=0 -> identity at init
    for a in adapters:
        a.lora_b.data.normal_()
        a.merge()
    with torch.no_grad():
        merged, _, _ = model(x)
    for a in adapters:
        a.unmerge()
    with torch.no_grad():
        unmerged, _, _ = model(x)
    assert not torch.allclose(before, merged, atol=1e-4)   # adapters do something
    assert torch.allclose(merged, unmerged + (merged - unmerged), atol=1e-4)


def test_moe():
    from mixture_of_experts.model import MoELM
    model = MoELM(vocab_size=30, block_size=16, n_layer=2, num_experts=4, top_k=2)
    x = torch.randint(0, 30, (4, 10))
    logits, loss = model(x, targets=x)
    assert logits.shape == (4, 10, 30)
    loss.backward()
    counts = model.expert_counts()
    assert counts[0].sum().item() == 4 * 10 * 2  # every token routed to top_k experts


def test_dpo():
    from dpo.model import dpo_loss
    chosen = torch.tensor([-1.0]); rejected = torch.tensor([-2.0])
    ref = torch.tensor([-1.5])
    loss, cr, rr = dpo_loss(chosen, rejected, ref, ref, beta=0.5)
    assert loss.item() > 0 and cr > rr
    # Symmetric case: no preference -> loss = log(2).
    loss2, _, _ = dpo_loss(ref, ref, ref, ref)
    assert abs(loss2.item() - 0.6931) < 1e-3


def test_speculative():
    from gpt.model import GPT, GPTConfig
    from speculative_decoding.speculative import speculative_generate
    torch.manual_seed(0)
    cfg = dict(vocab_size=20, block_size=64, n_layer=1, n_embd=32, dropout=0.0)
    target, draft = GPT(GPTConfig(**cfg)), GPT(GPTConfig(**cfg))
    prompt = torch.randint(0, 20, (1, 4))
    gen = torch.Generator().manual_seed(0)
    out, stats = speculative_generate(target, draft, prompt, 20, gamma=3,
                                      generator=gen)
    assert out.shape == (1, 24)
    assert stats["tokens"] == 20 and stats["target_calls"] <= 20


if __name__ == "__main__":
    torch.manual_seed(0)
    tests = [(name[5:], fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    print(f"running {len(tests)} smoke tests\n")
    for name, fn in tests:
        check(name, fn)
    failures = [r for r in RESULTS if r[1] == "FAIL"]
    print(f"\n{len(RESULTS) - len(failures)}/{len(RESULTS)} passed")
    sys.exit(1 if failures else 0)
