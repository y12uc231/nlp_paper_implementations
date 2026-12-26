# Experiment report

These runs check the implementations at small scale. They use random initialization, reduced widths, short schedules and small datasets. They do not reproduce the papers' benchmark scores. Reference CPU runs used Python 3.12.12 and PyTorch 2.16.0 on Apple silicon. Timings exclude installation and process startup. Different hardware, library versions and random seeds can change the results.

## Offline verification

```sh
python -m pytest -q
python -m experiments.quick --seed 7 --steps 60
```

All 53 tests passed in a fresh checkout. They cover gate arithmetic and finite differences, character windows, negative sampling, independent directional LM targets, attention scaling, masking, greedy decoding, checkpoint round trips, BERT corruption frequencies and projection geometry. The [quick run](experiments/quick.py) took about 1–2 seconds. Each row uses one fixed batch and reports evaluation-mode loss before and after training.

| Model | Initial | Final | Training examples |
| --- | ---: | ---: | --- |
| CBOW | 3.170 | 0.285 | [Animal sentences](examples/corpus.txt) |
| Skip-gram | 3.248 | 1.401 | Same sentences, radius 2 |
| Word CNN | 0.733 | 0.002 | Eight short reviews |
| Character CNN | 0.693 | <0.001 | Same reviews |
| RNN | 2.970 | 0.494 | Next word in each review |
| LSTM | 2.859 | 0.500 | Same task |
| Character-aware LM | 2.892 | 0.633 | Same task with word spellings |
| ELMo | 2.909 | 0.498 | Both directions on the reviews |
| Bahdanau NMT | 2.696 | 0.001 | [20 phrase pairs](examples/train.tsv) |
| Conversation | 2.990 | 0.106 | [Seven dialogue turns](examples/dialogue.tsv) |
| Transformer | 2.994 | 0.004 | Same 20 phrase pairs |
| BERT | 3.434 | 0.130 | Masked-token plus next-sentence loss on four short documents |

Both CNNs classified all eight training reviews correctly. The three sequence models exactly regenerated their training targets including the end token. These are memorization checks.

**Sent-Debias.** After BERT training, the quick run fits one principal direction on four matched contexts and projects four neutral sentence vectors. The largest remaining absolute component along that direction was 2.94 × 10⁻¹⁵. The signed SEAT effect changed from −0.849 to −0.937. Projection succeeded, but the absolute association increased in this small example. Orthogonality alone cannot establish fairness.

## Sentiment classification on held-out reviews

```sh
python -m experiments.sentiment --epochs 12 --seeds 7 8 9
```

We used the [UCI Sentiment Labelled Sentences dataset](https://doi.org/10.24432/C57604) by Dimitrios Kotzias (2015), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source paper is *From Group to Individual Labels Using Deep Features* by Kotzias, Denil, de Freitas and Smyth. The corpus contains 3,000 Amazon, IMDb and Yelp reviews. After lowercasing, normalizing whitespace and deduplicating token sequences, the fixed split (seed 42, stratified by source and label) held 2,383 training and 596 test reviews. Both classes have 298 test examples.

| Model | Seed 7 | Seed 8 | Seed 9 | Mean test accuracy | Seconds per seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word CNN | 77.18% | 73.32% | 76.17% | 75.56% | 2.5 |
| Character CNN | 50.00% | 64.26% | 65.94% | 60.07% | 3.3 |

Both models used Adam, batch size 64 and dropout 0.4. The word model used 64-dimensional embeddings and 64 filters per width at learning rate 0.003. The character model used the final 177 characters in reverse order, 64 channels, hidden width 128 and learning rate 0.001. The word model reached almost 100% training accuracy. The character model stalled near chance on seed 7. Exploratory changes to width, initialization, dropout and learning rate did not reliably resolve this instability. The table reports the original configuration across all three seeds. At 36 epochs the same character model reached 50.00%, 68.96% and 66.95% test accuracy on seeds 7, 8 and 9 respectively. Treat this as an exploratory comparison.

## Language modeling on the same reviews

```sh
python -m experiments.language_models --epochs 3 --seed 7
```

We trained with Adam at 0.01, batch size 32 and independent windows of up to 20 predictions. A one-word overlap preserves transitions across window boundaries. All models used the same 4,600 output IDs, including padding, unknown words and boundaries. Unseen words share an output ID. Character inputs preserve their spelling using a training-only alphabet.

| Model | Initial test loss | Final test loss | Seconds |
| --- | ---: | ---: | ---: |
| RNN | 8.466 | 5.449 | 3.6 |
| LSTM | 8.451 | 5.498 | 3.7 |
| Character-aware LM | 8.447 | 6.263 | 5.2 |
| ELMo | 8.447 | 5.560 | 9.8 |

Loss is mean cross-entropy in nats per valid prediction. ELMo averages both directions. The other three predict only the next word. On this short schedule the vanilla RNN achieved the lowest forward loss.

## When does an LSTM remember better?

```sh
python -m experiments.recall --delays 3 20 40 60 --seeds 7 8 9 --steps 200
```

Each sequence starts with one of four labels, followed by independent distractors drawn from a separate alphabet. The last hidden state must recover the first label. Each training run uses 200 batches of 64 examples and evaluates on 2,048 new draws. Chance is 25%. Both cells receive identical data per seed and have similar capacity (2,250 RNN parameters and 2,080 LSTM parameters). The full sweep took about 15 seconds.

| Distractors | Vanilla RNN | LSTM, forget bias 1 | LSTM, forget bias ln(delay) |
| ---: | ---: | ---: | ---: |
| 3 | 100.00% | 100.00% | 100.00% |
| 20 | 74.71% | 57.32% | 100.00% |
| 40 | 25.05% | 24.50% | 91.15% |
| 60 | 24.64% | 24.02% | 75.44% |

The final column gives the LSTM advance knowledge of the delay through its initial forget bias. With zero other gate inputs, this sets the forget multiplier to `delay / (1 + delay)`, keeping roughly 37% of the direct memory contribution after the full delay. This helped on long sequences. The default LSTM did not consistently beat the RNN. There was substantial seed variation, including 50.1% to 100% at delay 60 for the delay-aware initialization.

## Greedy decoding on held-out combinations

```sh
for model in nmt conversation transformer; do
  python -m experiments.translation --model "$model" --device cpu \
    --train-file examples/train.tsv --test-file examples/test.tsv \
    --epochs 100 --lr 0.005 --max-len 8 --seed 7
done
```

A toy English-to-French task combines five colors and five masculine nouns. The models learned on 20 combinations and [five unseen pairs](examples/test.tsv) tested whether they could reorder and translate familiar words. Each model used one training batch per epoch. The conversation architecture was also trained on this translation task to compare the same inputs and outputs.

| Model | Test cross-entropy | Greedy exact matches |
| --- | ---: | ---: |
| Bahdanau NMT | 0.01665 | 5 / 5 |
| Conversation LSTM | 0.20787 | 5 / 5 |
| Transformer | 0.00297 | 5 / 5 |

Exact match includes the end token. Unknown reference words always count as misses. Five examples are insufficient to estimate real-world translation quality.

## BERT on fresh corruptions

```sh
python -m experiments.pretrain examples/corpus.txt --epochs 150 \
  --lr 0.003 --eval-draws 50 --output bert.pt
```

The [four animal documents](examples/corpus.txt) yield 16 sentence pairs per epoch. The two-layer encoder has width 32 and four attention heads. Each epoch resamples masks and negatives. Fifty extra draws on the same text were scored before and after training with identical evaluation seeds. Masked-token accuracy rose from 4.02% to 63.22% and next-sentence accuracy from 50.00% to 84.125%. Only the draws were held out. The model saw the underlying documents during training.

## Apple GPU verification

```sh
python -m experiments.quick --device mps
python -m experiments.sentiment --device mps --seeds 7 8 9
python -m experiments.language_models --device mps
```

All 12 objectives decreased on the Apple GPU in 3.5 seconds for the offline run. BERT encoding ran on GPU. The small double-precision Sent-Debias calculation ran on CPU because Metal lacks float64 support. The maximum residual projection was 2.89 × 10⁻¹⁵.

The same UCI split gave word CNN accuracies of 78.86%, 77.18% and 77.35%, and character CNN accuracies of 50.00%, 59.06% and 50.00%. After three epochs the held-out language-model losses were 5.449 for RNN, 5.498 for LSTM, 6.262 for the character-aware LM and 5.551 for ELMo.

## NVIDIA H100 verification

One NVIDIA H100 80 GB HBM3 ran the experiments with PyTorch 2.16.0+cu132. The job completed successfully in 91 seconds of container runtime. The offline CUDA checks took 10.28 seconds including first-use kernel overhead. All 12 losses decreased. The maximum residual projection for Sent-Debias was 5.09 × 10⁻¹⁵.

```sh
python -m experiments.quick --device cuda
python -m experiments.sentiment --device cuda --seeds 7 8 9
python -m experiments.sentiment --device cuda --model character_bn --seeds 7 8 9
python -m experiments.language_models --device cuda
python -m experiments.recall --device cuda --seeds 7 --delays 3 40
```

| UCI classifier, 12 epochs | Seed 7 | Seed 8 | Seed 9 | Mean test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Word CNN | 79.03% | 75.50% | 77.52% | 77.35% |
| Character CNN | 50.00% | 50.00% | 50.00% | 50.00% |
| Character CNN with batch normalization | 61.91% | 66.11% | 64.77% | 64.26% |

The character model fit the eight-example offline task, yet remained near 50% **training** accuracy on UCI in all three CUDA runs. In a follow-up on the same GPU, adding batch normalization between each convolution and ReLU raised training accuracy to 98–99%. This variant is available separately as `character_bn`. It also exceeded chance in all three CPU runs (67.11%, 65.10%, 61.07% test accuracy). This was an exploratory change after seeing the original results. An independent dataset would be needed to confirm the improvement.

- **Language modeling** produced final test losses of 5.449 (RNN), 5.498 (LSTM), 6.256 (character-aware LM) and 5.557 (ELMo).
- **Delayed recall** at seed 7 reached 100% for all three models at delay 3. At delay 40 the RNN reached 25.83%, the default LSTM reached 25.20% and the LSTM initialized for that delay reached 100%.
- **Decoding** used the same three commands as the CPU translation sweep with `--device cuda`. All three models recovered 5/5 unseen pairs. Test cross-entropies were 0.01665 (Bahdanau), 0.20787 (conversation LSTM) and 0.00573 (Transformer).
