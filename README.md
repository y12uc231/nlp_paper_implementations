# Implementations of Popular NLP Deep Learning Algorithms

From-scratch PyTorch implementations of landmark NLP papers, from word2vec to
DPO. Every implementation is self-contained: `model.py` holds the
architecture (commented against the paper), and `train.py` is a runnable demo
that trains on a small built-in dataset in seconds-to-minutes on CPU — no
downloads, no GPUs required.

```bash
pip install -r requirements.txt
python src/transformer/train.py          # or any other train.py
python tests/smoke_test.py               # quick check that every model runs
```

## Classic era (word vectors to pretraining)

1. (**Completed**) CBOW and Skip-gram — [`src/cbow_skip_gram`](src/cbow_skip_gram)
	* [Theory](https://arxiv.org/pdf/1411.2738.pdf) · [Original paper](https://papers.nips.cc/paper/5021-distributed-representations-of-words-and-phrases-and-their-compositionality.pdf)
2. (**Completed**) [Convolutional Neural Networks for Sentence Classification](https://arxiv.org/pdf/1408.5882.pdf) — [`src/cnn_sentence_classification`](src/cnn_sentence_classification)
	* Multi-window convolutions + max-over-time pooling, static/non-static channels.
3. (**Completed**) [Character-level Convolutional Networks for Text Classification](https://arxiv.org/pdf/1509.01626.pdf) — [`src/char_cnn_classification`](src/char_cnn_classification)
	* Text as raw one-hot characters through 6 conv layers; no tokenizer at all.
4. (**Completed**) [LSTM cell from scratch](https://colah.github.io/posts/2015-08-Understanding-LSTMs/), and why it beats a vanilla RNN — [`src/lstm_from_scratch`](src/lstm_from_scratch)
	* Raw-tensor gate equations; the demo shows the LSTM solving a long-range
	  memory task that leaves the RNN stuck at chance (vanishing gradients).
5. (**Completed**) [Character-Aware Neural Language Models](https://arxiv.org/abs/1508.06615) — [`src/char_aware_lm`](src/char_aware_lm)
	* Char-CNN word encoder + highway network + word-level LSTM LM.
6. (**Completed**) [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) — [`src/nmt_attention`](src/nmt_attention)
	* The original (Bahdanau) attention; the demo prints the learned
	  anti-diagonal alignment matrix on a reversal translation task.
7. (**Completed**) [A Neural Conversational Model](https://arxiv.org/abs/1506.05869) — [`src/neural_conversation`](src/neural_conversation)
	* Plain seq2seq chatbot (reversed input, greedy decoding), IT-helpdesk style.
8. (**Completed**) [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — [`src/transformer`](src/transformer)
	* Full encoder-decoder Transformer: multi-head attention, sinusoidal
	  positions, label smoothing, Noam warmup.
9. (**Completed**) [Deep contextualized word representations (ELMo)](https://arxiv.org/pdf/1802.05365.pdf) — [`src/elmo`](src/elmo)
	* Char-CNN word encoder, 2-layer bidirectional LM, and the task-specific
	  scalar mix over layers.
10. (**Completed**) [BERT](https://arxiv.org/abs/1810.04805) — [`src/bert`](src/bert)
	* Bidirectional encoder with token/position/segment embeddings, the 80/10/10
	  masked-LM objective and next-sentence prediction.

## Fairness

1. (**Completed**) [Towards Debiasing Sentence Representations](http://www.cs.cmu.edu/~pliang/papers/acl2020_debiasing.pdf) — [`src/fairness_papers/sent_debias`](src/fairness_papers/sent_debias)
	* Sent-Debias: estimate the bias subspace from contrast-pair sentence
	  representations (PCA), project it out; the demo removes ~100% of the
	  measured gender-profession association in embeddings trained on a
	  deliberately biased corpus.

## Modern LLM era

1. (**Completed**) GPT / GPT-2: [decoder-only language modeling](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — [`src/gpt`](src/gpt)
	* Pre-LN blocks, causal attention, weight tying, and a KV cache whose output
	  is verified identical to full recomputation.
2. (**Completed**) [LLaMA architecture](https://arxiv.org/abs/2302.13971) — [`src/llama`](src/llama)
	* The four changes vs. GPT-2: RMSNorm, rotary position embeddings
	  ([RoPE](https://arxiv.org/abs/2104.09864), with a numerical check of the
	  relative-position property), SwiGLU, and
	  [grouped-query attention](https://arxiv.org/abs/2305.13245).
3. (**Completed**) [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685) — [`src/lora`](src/lora)
	* Adapts the pretrained GPT to a new text style training ~3% of parameters;
	  merge/unmerge verified numerically transparent.
4. (**Completed**) Sparse Mixture-of-Experts ([Switch Transformer](https://arxiv.org/abs/2101.03961), [Mixtral](https://arxiv.org/abs/2401.04088)) — [`src/mixture_of_experts`](src/mixture_of_experts)
	* Top-k routed expert FFNs; the demo shows expert utilization with and
	  without the load-balancing auxiliary loss.
5. (**Completed**) [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — [`src/dpo`](src/dpo)
	* Preference alignment with no reward model and no RL; the demo flips a
	  rude-leaning model to consistently polite replies.
6. (**Completed**) [Speculative Decoding](https://arxiv.org/abs/2211.17192) — [`src/speculative_decoding`](src/speculative_decoding)
	* A 1-layer draft model cuts the 6-layer target's forward passes ~40%, with
	  an empirical check that the output distribution is exactly the target's.

## Ideas for future implementations

1. [RLHF / InstructGPT](https://arxiv.org/abs/2203.02155) (PPO-based alignment — DPO's predecessor)
2. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
3. [FlashAttention](https://arxiv.org/abs/2205.14135) (IO-aware exact attention)
4. [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)
5. [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/abs/2104.08821)

#### Resources
1. http://masatohagiwara.net/100-nlp-papers/ : 100 must-read papers on NLP
2. ACL accepted papers: https://acl2020.org/program/accepted/
