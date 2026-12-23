# Audit of the original implementation

This project began as a notebook export from August 2025, commit [`5d7865a`](https://github.com/eunsolch/BERT-pytorch/tree/5d7865aa90d47ddb7c137efb5e2b64028ba9e005). Before anything was changed, its code was read completely and run where possible. This page records what was found. The measured values come from [`tools/audit_original.py`](../tools/audit_original.py), which runs the original code from Git history on random weights:

```bash
python tools/audit_original.py
```

Environment of the audit: Apple M2, macOS 27.3.1, Python 3.13, PyTorch 2.16.0. The original pretraining and fine-tuning runs were not repeated.

## Suspected defects

| Suspicion | Verdict | Evidence |
|---|---|---|
| Next-sentence labels are random and there are no sentence pairs | **Confirmed** | One unchanged item was labelled "not next" in about half of 2,000 reads. Segment ids are always 0. The recorded loss, 0.6932, is ln 2: chance level |
| Padding is not masked | **Confirmed** | No `forward` takes a mask. Adding six padding tokens changed the outputs of real tokens by up to 0.25 |
| ReLU instead of GELU | **Confirmed** for the encoder | The MLM head already used GELU |
| Special tokens are inserted twice | **Confirmed** for pretraining | Sequences start with `[CLS][CLS]` and end with `[SEP][SEP]`. Fine-tuning is not affected |
| Sequences can exceed the maximum length | **Refuted** | A 400-word text gives exactly 128 tokens. The double special tokens waste two positions, nothing more |
| Embedding start values and normalization differ from BERT | **Partly** | Embeddings start as in Hugging Face's BERT (standard deviation 0.02). LayerNorm uses eps 1e-5 instead of 1e-12, and linear layers keep PyTorch's start values |
| The MLM head has two biases | **Confirmed** | `bias` and `predictions.bias`, 30,522 values each, are added together |
| Masking changes its input | **Partly** | `mask_tokens` does. The dataset passes a copy, so its data was safe |
| Masking tensors are created on the wrong device | **Partly** | On the Apple GPU it works without a special-token mask and fails with one. The original pipeline masks on the CPU and never hits this |
| The MLM probability is ignored | **Confirmed** | Asking for 0.99 still selected 15% of the tokens |
| Batches without selected tokens break training | **Confirmed** for the loss | The loss is NaN. At batch size 32 this was unlikely to happen |
| Scripts depend on notebook variables | **Confirmed** | Every script except `model.py` and `config.py` uses names it never defines |
| Metrics are averaged per batch | **Confirmed** | The last, smaller test batch counts double. The recorded 0.9317 fits a true accuracy from 93.16% to 93.37% |
| No held-out validation | **Confirmed** | All pretraining figures are training-set figures |
| 93.17% is not reproducible | **Confirmed** | It is a real notebook output, but there is no seed, no library version, no dataset revision and no saved model |
| No tests, packaging or CI | **Confirmed** | |

## Further defects

- **Warm-up covers 42% of training:** 10,000 of 24,064 steps. BERT used 1%.
- **Weight decay is applied to biases and LayerNorm.** BERT excludes both.
- **Untrained parts are used for prediction.** The second segment embedding and all positions from 128 on never receive a gradient, yet the next-sentence demo feeds real pairs.
- **No dropout before the classifier,** and no gradient clipping during fine-tuning.
- **Long paragraphs are cut.** Each contributes at most its first 124 tokens. On the validation part of WikiText-2 this drops about a quarter of the text.
- **Dead code:** the class `Attention` is a second, unused copy of the attention layer.
- **The MLM demo fails** unless a sentence has exactly one `[MASK]`.
- **Documentation:** the README described named entity recognition as a classification of `[CLS]`, which it is not. It listed tasks that were never implemented, did not name its datasets, and showed two figures of the BERT paper without credit.

## What was right

The core of the encoder was correct, and the new model is built on it: attention scaling, head reshaping, the order of residual connections and LayerNorm, the pooler, weight tying, the 80/10/10 replacement rule, and the label convention for next sentences.

## What was done

The confirmed defects in the model, the masking, the sentence pairs, the metrics and the validation have tests for the correct behaviour. The scripts that depended on a notebook were replaced by a package with CI. The corrected model is compared with Hugging Face's BERT at every stage; see [correctness.md](correctness.md). The old figures are kept, with their limits, in [history.md](history.md).
