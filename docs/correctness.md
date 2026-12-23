# Correctness

This is an independent implementation, so it has to be shown that it is BERT. Three kinds of evidence:

## 1. The same numbers as Hugging Face, offline

`tests/test_parity.py` builds a small random BERT with Hugging Face's `transformers`, copies its weights into this implementation, and compares **every stage**: embeddings, the output of each layer, the pooled output, and the MLM, NSP and classification logits. Inputs are full, padded, unevenly padded, a single token long, and as long as the model allows. Both of Hugging Face's attention implementations are used, and the gradients of four representative parameters are compared as well.

The largest allowed absolute difference is 1e-10 in float64 and 1e-5 in float32. The limits were written down in [`tests/tolerances.py`](../tests/tolerances.py) before the first comparison and have not been changed.

Two details make the test strict:

- **The random weights are large.** With BERT's own small start values, a wrong GELU changes the result by less than rounding, and biases of zero hide a bias that is mapped to the wrong place.
- **Known mistakes must fail.** The test repeats the comparison with a wrong LayerNorm eps, ReLU, the approximate GELU, no padding mask, and a doubled MLM bias. Each one has to exceed the limit. The original code had four of these five.

## 2. The same numbers with real weights

`tests/external/test_checkpoints.py` loads two public checkpoints, pinned by revision and SHA-256. Largest differences in float32 over three inputs, including one of 512 tokens:

<!-- parity -->
| Stage | BERT-base, eager | BERT-base, sdpa | BERT-Tiny, eager | BERT-Tiny, sdpa | Limit |
| --- | --- | --- | --- | --- | --- |
| Embeddings | 0 | 0 | 0 | 0 | 1e-05 |
| Any encoder layer | 2.4e-05 | 6.0e-05 | 7.2e-07 | 6.2e-06 | 1e-04 |
| Pooled output | 1.3e-05 | 1.3e-05 | 5.5e-07 | 1.8e-06 | 5e-05 |
| Class logits | 6.5e-06 | 6.5e-06 | no such head | no such head | 1e-04 |
| MLM logits | no such head | no such head | 6.7e-06 | 5.1e-05 | 2e-04 |
| NSP logits | no such head | no such head | 2.4e-07 | 1.4e-06 | 1e-04 |
<!-- end -->

No float32 limit was exceeded, so the float64 comparison that the test keeps for that case was not needed. Raw values, relative errors and versions: [checkpoint_parity.json](results/correctness/checkpoint_parity.json).

- **BERT-base:** [`finetunes/multiberts-seed_0-ag_news`](https://huggingface.co/finetunes/multiberts-seed_0-ag_news), a MultiBERTs model fine-tuned on AG News by its uploader. It has no pretraining heads.
- **BERT-Tiny:** [`google/bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2), which has both the MLM and the NSP head.

Weights are never matched by guessing. [`interop.py`](../src/bert_pytorch/interop.py) renames each key, and a missing, unknown or misshapen key is an error.

## 3. Behaviour that needs no reference

Padding does not change real tokens. A change at either end of a text reaches the other end. Dropout acts only in training. The MLM output uses the token embedding itself. Parameter counts equal those of BERT-base: 109,482,240 for the encoder with its pooler.

## Deliberate differences from Hugging Face

| Topic | Here | Hugging Face |
|---|---|---|
| A row without any visible token | An error | One attention implementation returns zeros, another an average |
| Embedding of `[PAD]` | An ordinary embedding. Masked positions give it no gradient | Excluded from the embedding's gradient |
| MLM loss without selected tokens | 0 | NaN |
