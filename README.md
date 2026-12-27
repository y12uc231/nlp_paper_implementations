# NLP papers implemented from scratch

Train small versions of classic NLP models, inspect their equations in code, and check their behavior on CPU, CUDA or Apple silicon. The recurrent cells, attention, Transformer blocks, language models, pretraining tasks and debiasing algorithm are written here. PyTorch supplies tensors, autograd, basic layers such as convolution and normalization, and optimizers. All demos start from random weights.

## Quick start

Use Python 3.12 and run these commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.quick
```

The quick run uses [small local examples](examples) and requires no network connection after installation. It trains 12 models for 60 steps each, checks for finite gradients and lower loss, decodes translations and replies, and checks the Sent-Debias projection. On the reference CPU this took about two seconds after startup. The [experiment report](RESULTS.md) separates these checks from held-out evaluation and includes timings, datasets and limitations.

Use `python -m experiments.quick --model transformer` for one model. With a CUDA-enabled PyTorch installation, add `--device cuda`. On Apple silicon, use `--device mps`. The [CPU workflow](.github/workflows/tests.yml) runs the tests and quick experiment on pushes and pull requests.

## Three experiments to try first

| Question | Run | What to inspect |
| --- | --- | --- |
| Can a model remember a symbol across a delay? | `python -m experiments.recall` | Compare the [RNN and LSTM results](RESULTS.md#when-does-an-lstm-remember-better) as the delay grows. |
| Does memorizing 20 translations help with new combinations? | `python -m experiments.quick --model transformer` | Compare the training examples with the [held-out decoding experiment](RESULTS.md#greedy-decoding-on-held-out-combinations). |
| Does removing one direction reduce measured bias? | `python -m experiments.quick --model bert` | Compare `max_projection` with `seat_before` and `seat_after`. In the [reference run](RESULTS.md#offline-verification), the projection succeeded while the absolute association grew. |

## Paper guide

| Paper or reference | Quick run name | Implementation |
| --- | --- | --- |
| [Word2vec](https://arxiv.org/abs/1301.3781) and [negative sampling](https://arxiv.org/abs/1310.4546) | `cbow`, `skipgram` | [Predict the center from its mean context, or predict neighbors from the center.](src/cbow_skip_gram/model.py) Both support full softmax and negative sampling with frequency raised to 3/4. |
| [Kim, 2014](https://arxiv.org/abs/1408.5882) | `word_cnn` | [Sentence CNN](src/classification/word.py) with parallel word windows, max-over-time pooling, dropout and a classifier weight constraint. Supports frozen, trainable and two-channel embeddings. |
| [Zhang et al., 2015](https://arxiv.org/abs/1509.01626) | `char_cnn` | [Character classifier](src/classification/character.py) with reverse one-hot inputs, six temporal convolutions, three pooling stages and three dense layers. The default small model uses 1,014 characters. |
| [RNN and LSTM cells](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) | `rnn`, `lstm` | [Explicit recurrence](src/lstm_LM/model.py), input, forget and output gates, cell memory and optional projection. Compare memory retention with [delayed recall](experiments/recall.py). |
| [Character-Aware Neural Language Models](https://arxiv.org/abs/1508.06615) | `char_lm` | [Character filters within each word](src/character_lm/model.py), max pooling, highway gates and stacked LSTMs predict the next word. |
| [Bahdanau et al.](https://arxiv.org/abs/1409.0473) | `nmt` | [Bidirectional GRU encoder and conditional decoder](src/seq2seq/bahdanau.py) with additive alignment and maxout readout. Pass `return_attention=True` to inspect token alignments. |
| [A Neural Conversational Model](https://arxiv.org/abs/1506.05869) | `conversation` | [Encode the dialogue context](src/seq2seq/conversation.py) and pass both hidden and cell states into a separate reply LSTM. |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | `transformer` | [Encoder and decoder](src/seq2seq/transformer.py) with sinusoidal positions, scaled dot-product attention, causal and padding masks, cross-attention and tied target weights. |
| [ELMo](https://arxiv.org/abs/1802.05365) | `elmo` | [Character features and separate forward and backward LSTMs](src/elmo/model.py) share input and output parameters. Learn a scaled mixture of layers for downstream tasks. |
| [BERT](https://arxiv.org/abs/1810.04805) | `bert` | [Bidirectional encoder and prediction heads](src/bert/model.py) with [WordPiece segmentation, masked tokens and next-sentence pairs](src/bert/data.py). A classification head supports fine-tuning. |
| [Towards Debiasing Sentence Representations](https://aclanthology.org/2020.acl-main.488/) | Runs with `bert` | [Sent-Debias](src/fairness_papers/sent_debias.py) creates matched contexts, estimates principal directions after per-attribute centering, removes projections from neutral sentences and computes a SEAT effect size. |

## Experiments

```sh
python -m experiments.recall
python -m experiments.sentiment --seeds 7 8 9
python -m experiments.language_models
```

The original character CNN sometimes stayed at chance on these small training splits. To run the [batch-normalization experiment](RESULTS.md#nvidia-h100-verification), use `python -m experiments.sentiment --model character_bn --seeds 7 8 9`.

The review experiments cache [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) under `.data/` on first use. For offline use, supply the original ZIP with `--archive PATH`. The loader verifies its SHA-256 digest, removes duplicate token sequences and builds vocabularies from the training split. The language models ignore the sentiment labels.

## Train with your own data

**Word vectors.** Supply one whitespace-tokenized sentence per line. The trainer lowercases words and splits lines into 60% training, 20% validation and 20% test. The window radius is measured on each side. Use `--model cbow` for context averaging and `--negatives 0` for full softmax. Evaluation always reports full-softmax cross-entropy.

```sh
python -m src.cbow_skip_gram.train_cbow --data-file examples/corpus.txt \
  --model skipgram --context-len 2 --negatives 5 --epochs 20 --save vectors.pt
```

**Recurrent language model.** Supply one UTF-8 example per line. Use `--cell rnn` for the vanilla recurrence. Add `--test-file PATH` for token metrics or include `--equations` for exact answer matching on `expression=answer` lines. This trainer uses byte IDs and the custom recurrent stack. Checkpoints from the old BPE and built-in LSTM trainer are incompatible.

```sh
python -m src.lstm_LM.train --train-file examples/corpus.txt --epochs 200 --save lm.pt
python -m src.lstm_LM.train --load lm.pt --epochs 0 --prompt 'A bird'
```

**Sequence prediction.** Use one source and target per line, separated by a tab. Tokenization splits on whitespace. The model can be `nmt`, `conversation` or `transformer`. For replies, use dialogue history as the source and the next utterance as the target, as in [dialogue.tsv](examples/dialogue.tsv). The trainer supports `--label-smoothing` and `--warmup-steps` for linear warmup followed by inverse square root decay.

```sh
python -m experiments.translation --model transformer \
  --train-file examples/train.tsv --test-file examples/test.tsv \
  --epochs 100 --lr 0.005 --max-len 8 --save transformer.pt
```

**BERT pretraining.** Separate sentences with newlines and documents with blank lines. Use at least two documents with distinct continuations. The CLI builds a whole-word and punctuation vocabulary, then samples new masks and negative pairs each epoch. The tokenizer also accepts a supplied vocabulary with `##` continuations. The evaluation draws reuse the text with fresh corruption patterns.

```sh
python -m experiments.pretrain examples/corpus.txt --epochs 150 \
  --lr 0.003 --eval-draws 50 --output bert.pt
```

## Tensor conventions

Inputs are batch-first. Sequence models use right padding with ID 0. Word2vec reserves 0 for unknown words and uses -1 for missing context. Character-aware LMs take word spellings of shape `[batch, words, characters]`. All classifiers and prediction heads return logits. The sequence models train on targets shifted by one token. Their `generate` method returns greedy IDs without the initial start token, includes the end token, and pads completed rows.

## Further reading

- [Word2vec parameter learning explained](https://arxiv.org/abs/1411.2738)
- [100 NLP papers](https://masatohagiwara.net/100-nlp-papers/)
- [ACL 2020 program](https://acl2020.org/program/accepted/)
