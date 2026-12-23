# BERT: Implementation, Inference Optimization and INT8 Quantization

[![CI](https://github.com/eunsolch/BERT-pytorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eunsolch/BERT-pytorch/actions/workflows/ci.yml?query=branch%3Amain)

BERT in PyTorch, checked against Hugging Face at every stage, exported to ONNX, quantized to INT8, and measured on a laptop CPU. The question behind it: **what does INT8 really gain on this processor, and what does it cost?**

This is a learning and engineering project. The classifier's weights are a [public checkpoint](#credits) that was pretrained and fine-tuned by others. This project did not train them.

## Results at a glance

BERT-base news classifier on an Apple M2 with 8 GB, CPU only, 4 threads. Accuracy on all 7,600 test texts of AG News.

<!-- overview -->
| Variant | One text of 64 tokens | Texts per second, batch 8 of 128 tokens | Model file | Process memory | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 27.1 ms | 37 | 438 MB | 621 MB | 94.78% | 0.9478 |
| ONNX Runtime FP32 | 33.9 ms | 15 | 438 MB | 635 MB | 94.78% | 0.9478 |
| ONNX Runtime INT8 | 12.6 ms | 42 | 110 MB | 189 MB | 93.95% | 0.9394 |
<!-- end -->

Latency is the median of 60 samples and does not include tokenization, which takes about 0.06 ms per text. Process memory is read after five passes of one text of 128 tokens.

- **Against the same model in ONNX Runtime, INT8 is 2.5 to 2.9 times faster** in all 12 combinations of batch size and length. This is the gain inside one runtime. Part of it reflects that ONNX Runtime's FP32 kernels are slow on this Mac, as the next two points show.
- **Against plain PyTorch, the gain depends on the input:** 3.0 times for one text of 32 tokens, only 1.1 times for eight texts of 256. INT8 was faster in every round in 10 of the 12 combinations. In the other two, one round of six went the other way.
- **Exporting to ONNX without quantizing does not pay here.** ONNX Runtime FP32 is slower than PyTorch in 11 of 12 combinations, by up to 2.5 times.
- **The model file is 4.0 times smaller.** The process needs 3.3 times less memory than PyTorch after one text of 128 tokens, and 2.5 times less after a batch of eight.
- **The price is 63 more wrong answers in 7,600:** 0.83 percentage points, with a 95% interval from 0.49 to 1.17. The target set beforehand was at most 1.0. The measured value meets it, but the interval does not rule out a larger loss.
- **INT8 also separates its answers less.** The median distance between the two highest scores is half as large. In a study of 50 texts, [the inputs of two of the 74 linear layers](#where-the-change-in-the-scores-comes-from) caused almost all of the change in the scores.
- **Exploratory follow-up: with [these two layers left in FP32](#follow-up-two-layers-back-in-fp32-exploratory), the accuracy comes back on this test set.** That file gives 7,202 right answers, FP32 7,203 and INT8 7,140. It has 124 MB and is 8 to 9% slower than INT8. Against PyTorch it is 2.0 times faster for one text of 64 tokens, but only about as fast for eight texts of 128 or 256. The idea came from the same test set, so this still needs confirmation on other data.

The tables above, under [Speed](#speed) and in the follow-up are generated from the [raw data](docs/results). Tests recompute them and the measured numbers in this text, for the [main results](tests/test_results.py) and for the [follow-up](tests/test_mixed_results.py).

## How it works

```mermaid
flowchart TB
    weights["Public BERT weights<br/>pinned by revision and SHA-256"]
    weights --> load["interop.py: rename each key<br/>a missing, unknown or misshapen key is an error"]
    load --> model["model.py: BERT in PyTorch, FP32"]
    model --> parity["Compared with Hugging Face<br/>at every stage"]
    model --> fp32["export.py: ONNX, FP32<br/>any batch size and length"]
    fp32 --> int8["quantize.py: ONNX, INT8<br/>linear layers and embeddings"]
    fp32 --> mixed["Exploratory: INT8 with<br/>two linear layers in FP32"]
    model --> measure["Same weights, same inputs, 4 threads requested:<br/>accuracy, latency, memory"]
    fp32 --> measure
    int8 --> measure
    mixed --> measure
```

**The model.** [`model.py`](src/bert_pytorch/model.py) contains the whole network: embeddings, attention, feed-forward layers, pooler, and heads for masked language modelling (MLM), next sentence prediction (NSP) and classification. Every token attends to every other token on both sides, and a mask hides only the padding.

**INT8.** Dynamic quantization stores each weight matrix in 8 bits with a single scale. The inputs of each linear layer are converted while the model runs, using the range of the current batch. No calibration data is needed.

**INT8 is not everywhere.** In the INT8 file, all 74 linear products and the 3 embedding tables are stored in 8 bits, and [a check](docs/results/onnx/operators.json) confirms that no linear product stays in FP32. The 24 products inside attention, softmax, GELU and LayerNorm still run in FP32. In a profile of the INT8 file at 128 tokens, the integer products, including the conversion of their inputs, took 66% of the time. The other third is work that this configuration leaves in FP32. In the FP32 file, matrix products take 88%.

## Correctness

| Check | Result |
|---|---|
| Random tiny models against Hugging Face, every stage, with and without padding | Within 1e-10 in float64 and 1e-5 in float32 |
| Real BERT-base weights, every encoder layer, up to 512 tokens | Largest difference 6.0e-05, limit 1e-04 |
| Real BERT-base weights, class logits | Largest difference 6.5e-06, limit 1e-04 |
| Real BERT-Tiny weights, MLM and NSP logits | Largest differences 5.1e-05 and 1.4e-06, limits 2e-04 and 1e-04 |
| ONNX FP32 against PyTorch on AG News | All 7,600 predictions identical |
| Known mistakes: wrong LayerNorm eps, ReLU, approximate GELU, no padding mask, doubled MLM bias | Each one fails the comparison, as it should |

The limits were written down before the first comparison and were not changed. Details: [docs/correctness.md](docs/correctness.md).

## Speed

Median / 95th percentile in ms. A ratio above 1 means that INT8 is faster.

<!-- latency -->
| Batch | Tokens | PyTorch FP32 | ONNX Runtime FP32 | ONNX Runtime INT8 | INT8 against ONNX FP32 | INT8 against PyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 32 | 20.4 / 20.9 | 18.1 / 18.5 | 6.8 / 7.4 | 2.67x | 3.01x |
| 1 | 64 | 27.1 / 27.3 | 33.9 / 34.3 | 12.6 / 12.6 | 2.70x | 2.16x |
| 1 | 128 | 37.6 / 37.7 | 65.8 / 66.0 | 24.9 / 25.0 | 2.65x | 1.51x |
| 1 | 256 | 62.0 / 62.5 | 133.5 / 140.3 | 53.7 / 76.8 | 2.49x | 1.16x (no clear difference) |
| 4 | 32 | 37.6 / 37.8 | 64.5 / 64.7 | 23.5 / 23.6 | 2.74x | 1.60x |
| 4 | 64 | 59.6 / 59.9 | 126.6 / 128.9 | 46.3 / 46.5 | 2.73x | 1.29x |
| 4 | 128 | 115.5 / 116.0 | 260.4 / 267.3 | 96.6 / 96.9 | 2.70x | 1.20x |
| 4 | 256 | 235.0 / 239.0 | 572.7 / 596.8 | 209.7 / 211.9 | 2.74x | 1.13x |
| 8 | 32 | 58.2 / 58.5 | 126.4 / 128.5 | 46.1 / 46.3 | 2.74x | 1.26x |
| 8 | 64 | 111.0 / 111.3 | 251.3 / 260.3 | 92.3 / 127.3 | 2.73x | 1.20x (no clear difference) |
| 8 | 128 | 215.5 / 219.1 | 550.4 / 569.1 | 189.2 / 199.3 | 2.90x | 1.14x |
| 8 | 256 | 478.2 / 479.1 | 1209.0 / 1244.4 | 428.0 / 432.5 | 2.82x | 1.11x |
<!-- end -->

![Median latency by sequence length for batch sizes 1, 4 and 8. INT8 is lowest everywhere, PyTorch is second except at one text of 32 tokens, and ONNX Runtime FP32 rises most steeply.](docs/results/m2/latency.png)

**Why the lead over PyTorch shrinks.** INT8 processes 4,700 to 5,550 tokens per second whatever the input. PyTorch goes from 1,570 with one short text to 4,750 with large batches. On a Mac, PyTorch hands its matrix products to Apple's Accelerate library, which ONNX Runtime does not use. The likely reason is that this library only pays off with large matrices; this project did not measure inside it.

**"No clear difference"** is a rule set before measuring: "faster" needs a ratio above 1 in all six rounds. In round 4 the first two INT8 measurements were 37 to 38% slower than in the other rounds. The recorded conditions show no reason, so they stay in the results. In round 5, four of ten samples for eight texts of 64 tokens were slow as well. There the share of time on performance cores was 91%, just above the limit of 90%.

**A fair opponent.** The PyTorch model here is at most 4% slower than Hugging Face's faster version in the two cases measured: 27.0 ms against 26.8 ms for one text of 64 tokens, and 216 ms against 208 ms for eight of 128. Against that version, INT8's lead in the second case would be about 1.10 instead of 1.14.

**Padding can matter more than INT8.** For 504 real news texts in batches of 8, INT8 handled 41 texts per second when everything was padded to 128 tokens, as this project's first version did. Padding only to the longest text of a batch gave 69, and sorting by length first gave 102. Sorting needs all texts in advance, so it suits stored texts and not live requests.

How the measurements were made, with all rules fixed before the final run: [docs/benchmark.md](docs/benchmark.md). All results, including memory and the spread between rounds: [docs/results](docs/results).

## Accuracy

![Confusion matrices of PyTorch FP32 and ONNX Runtime INT8. INT8 puts more texts into the class World.](docs/results/m2/confusion.png)

INT8 changes 191 of 7,600 predictions: 119 right answers become wrong, 56 wrong ones become right, and 16 stay wrong in another way. Most changes go one way: 133 of the 191 move to *World*, and only one leaves it. Its precision falls from 0.962 to 0.913 while its recall rises.

Keeping the embeddings in FP32 did not help: that variant made 5 more errors and its file is 65% larger.

### Where the change in the scores comes from

Accuracy alone hides part of the change. The median distance between the two highest scores falls from 6.10 to 3.01, so a confidence threshold chosen for the FP32 model does not fit the INT8 model.

To find the reason, the INT8 arithmetic was [repeated in PyTorch](benchmarks/int8_error.py), with the rounding switched on for single parts. This was measured on 50 test texts, where the average size of an FP32 score is 2.9:

| Rounded to 8 bits | Mean change of the scores |
|---|---|
| Everything | 1.233 |
| Only the weights of the linear layers | 0.068 |
| Only the inputs of two linear layers | 1.159 |
| Everything except the inputs of these two | 0.076 |

The two are the second feed-forward layers of encoder layers 10 and 11. A few of their inputs are extremely large, up to 188 and 342, while 99.9% stay below about 4. One scale has to cover both, so its steps are coarse, and 93% of the inputs of these layers are rounded to 0. In the first eight encoder layers it is 15 to 27%. ONNX Runtime gives almost the same scores as this second calculation, so the change comes from this kind of rounding and not from a fault in the file.

**This study explains the shift of the scores, but not the 63 extra errors.** INT8 changed none of these 50 predictions. Whether the two layers also cause the errors is the question of the follow-up.

### Follow-up: two layers back in FP32 (exploratory)

> The idea for this experiment came from results on the same test set that judges it. A good result is a hint and not an independent confirmation.

One more file was built from the FP32 model. It is like the INT8 file, but these two layers keep their weights and inputs in FP32. [The rules and the expected result](docs/mixed_precision.md) were pushed before the file existed. Only this one variant was tried. Speed and memory of all four models were measured again side by side, so the times differ slightly from those above:

<!-- mixed_overview -->
| Model | Right answers of 7,600 | Accuracy | Macro F1 | Model file | Process memory | One text of 64 tokens | Eight texts of 128 tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 7,203 | 94.78% | 0.9478 | 438 MB | 621 MB | 27.7 ms | 227 ms |
| ONNX Runtime FP32 | 7,203 | 94.78% | 0.9478 | 438 MB | 635 MB | 34.0 ms | 532 ms |
| ONNX Runtime INT8 | 7,140 | 93.95% | 0.9394 | 110 MB | 189 MB | 12.6 ms | 190 ms |
| INT8 with two FP32 layers | 7,202 | 94.76% | 0.9476 | 124 MB | 205 MB | 13.7 ms | 207 ms |
<!-- end -->

![Accuracy, file size, process memory and time of the four models. INT8 with two FP32 layers reaches 94.76% on this test set, against 94.78% for FP32, and is close to INT8 in size, memory and time.](docs/results/mixed/m2/tradeoff.png)

- **The two layers cause almost all of the net loss on this test set.** The two INT8 files differ in nothing else. INT8 makes 63 more errors than FP32, and this file makes one more, with a 95% interval from -0.17 to +0.15 points for the difference in accuracy. The models are still not identical: 45 predictions differ, 20 right answers are lost and 19 are gained.
- **Most of the savings against ONNX Runtime FP32 stay.** The file is 3.5 times smaller instead of 4.0, and the model runs 2.3 to 2.6 times faster. It is 8 to 9% slower than INT8.
- **Against PyTorch, only short single texts gain clearly:** 2.0 times for one text of 64 tokens and 1.4 times for 128. For eight texts of 128 or 256 tokens the measured lead is 1.10 and 1.07. By the rules this is "faster", but PyTorch was slower in these measurements than in the main ones. In the three rounds without that slowdown, picked after seeing the data, the lead is 1.05 and 1.04, which is about the same speed.

All results, the proof that these layers really run in FP32, and what was not tested: [docs/mixed_precision.md](docs/mixed_precision.md).

## Which one to use

| Situation on a Mac like this one | Choice |
|---|---|
| Short texts one at a time, or little memory | **INT8**, if about 1 point of accuracy is acceptable and no FP32 threshold is reused |
| The same, but the accuracy should stay close to FP32 | **INT8 with two FP32 layers** is a candidate. Test it on your own labelled texts first, because its result here is exploratory |
| Large batches of long texts | **PyTorch FP32**. INT8 is only 1.1 times faster and less accurate |
| Accuracy must not change | **PyTorch FP32** |
| ONNX without quantization | Not for speed on this machine. Useful where PyTorch cannot be installed |

## Install

Python 3.11 or later. The model alone needs only PyTorch, NumPy and safetensors.

```bash
git clone https://github.com/eunsolch/BERT-pytorch.git
cd BERT-pytorch
pip install -e ".[data,onnx]"
python -m bert_pytorch.models    # downloads the weights and writes four ONNX files, about 1.3 GB in total
```

## Example

```python
from bert_pytorch import hub
from bert_pytorch.models import load_classifier
from bert_pytorch.text import TextEncoder, collate

encode = TextEncoder(hub.fetch(hub.AG_NEWS_BERT) / "tokenizer.json")
texts = ["The home team won the final after extra time.", "The chip maker presented a faster memory for data centres."]
batch = collate([encode(text, max_length=128) for text in texts])

for name in ("onnx-fp32", "onnx-int8"):
    classify = load_classifier(name, threads=4)
    print(name, [classify.labels[scores.argmax()] for scores in classify(*batch)])
# onnx-fp32 ['Sports', 'Sci/Tech']
# onnx-int8 ['World', 'Sci/Tech']
```

The first answer of INT8 is wrong. This sentence was made up for the example, and its result led to the analysis [above](#where-the-change-in-the-scores-comes-from).

The PyTorch model takes the same weights:

```python
import torch
from bert_pytorch import hub
from bert_pytorch.interop import load_checkpoint
from bert_pytorch.model import BertForSequenceClassification

model = load_checkpoint(BertForSequenceClassification, hub.fetch(hub.AG_NEWS_BERT))
with torch.inference_mode():
    logits = model(torch.tensor([[101, 7592, 2088, 102]]))
print(tuple(logits.shape))
# (1, 4)
```

## Reproduce

```bash
pip install -c constraints.txt -e ".[data,onnx,reference,bench,test]"    # the versions used here, Python 3.12 or later

pytest                   # no downloads
pytest tests/external    # real checkpoints, about 460 MB

```

To measure everything on your own Mac, after `python -m bert_pytorch.models`:

```bash
OUT=artifacts/my-mac    # ignored by Git; the published results stay untouched
mkdir -p $OUT/correctness
BERT_PARITY_REPORT=$OUT/correctness/checkpoint_parity.json pytest tests/external
for backend in pytorch onnx-fp32 onnx-int8 onnx-int8-linear; do
  python -m bert_pytorch.evaluate --backend $backend --out $OUT/ag_news
done
python -m bert_pytorch.models --inspect $OUT/onnx/operators.json
python -m benchmarks.int8_error --out $OUT/onnx

python -m benchmarks.run --out $OUT/m2       # mains power, other programs closed
python -m benchmarks.memory --out $OUT/m2
for name in tokenization reference padding; do python -m benchmarks.extras $name --out $OUT/m2; done

python -m benchmarks.report --results $OUT --changes    # writes tables.md and the figures there
```

The follow-up with two layers in FP32 builds on these results:

```bash
python -m bert_pytorch.models --inspect $OUT/mixed/onnx/operators.json --mixed
python -m bert_pytorch.evaluate --backend onnx-int8-mixed --out $OUT/mixed/ag_news
python -m benchmarks.run --plan mixed --out $OUT/mixed/m2
python -m benchmarks.memory --plan mixed --out $OUT/mixed/m2
python -m benchmarks.report --results $OUT --changes
```

If `benchmarks.run` is interrupted, the same command continues it. It refuses a folder whose results come from other code, another machine or other versions.

## Training code

The repository also contains MLM and NSP data preparation and a training loop: sentence pairs from real neighbouring sentences, masking by BERT's 80/10/10 rule, validation, and checkpoints that resume exactly. **It is tested as software only.** `python -m bert_pytorch.training` runs it on a tiny made-up corpus in well under a minute. No BERT was pretrained with it, and it makes no claim about language understanding.

## Structure

```
src/bert_pytorch/   model, weight loading, data, training, evaluation, ONNX export, quantization
benchmarks/         latency, memory, side experiments, and the report made from them
tests/              offline tests; tests/external needs downloads
docs/               audit, correctness, measuring protocol, results, mixed-precision follow-up, history
tools/              runs the original code to document its defects
```

[CI](.github/workflows/ci.yml) runs the offline tests on Linux and on Apple Silicon, including parity with Hugging Face, ONNX export and INT8. One more job follows the [install command](#install) with the newest version of every package and runs a tiny model from a text to a label. CI never checks speed.

## Limits

- **One laptop, one model, one dataset.** Other processors have other kernels, and the order of the variants can change. No server CPU, phone or accelerator was tested.
- **One kind of INT8.** This is ONNX Runtime's dynamic quantization with one scale per matrix. Static quantization, one scale per channel, INT8 in PyTorch and Core ML were not tested and may be faster or more accurate.
- **Not the same hardware path.** Four threads were requested for every variant, but Apple's Accelerate library may ignore this and may use other units of the chip than ONNX Runtime does.
- **Other processors can give other INT8 scores.** On older x86 processors without VNNI instructions, ONNX Runtime [cuts off intermediate sums at 16 bits](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html). A CI run on Linux showed this effect with the tiny test model. What it does to the accuracy of the real model was not measured.
- **INT8 predictions can depend on neighbours.** The input range is taken from the whole batch. With batches of 8, 6 to 8 of 504 predictions differed from those for single texts. The accuracy above is for single texts. For the file with two FP32 layers this was not measured.
- **INT8 was not tuned.** Its settings were chosen before any accuracy was measured. The checkpoint was trained on all training texts, so no clean data was left to compare settings with.
- **The follow-up is not independent.** Its two layers were chosen after INT8 had lost accuracy on this test set. Its accuracy may look better here than on new texts.
- **The checkpoint is a recent upload by a single account.** Its author reports 7,200 correct answers; this project counted 7,203 with its own code.
- **Not included:** named entity recognition, question answering, pretraining results, a GPU version, and the model files themselves.

## Where this started

The first version of this repository was a notebook with a training run on Colab. An [audit](docs/audit.md) of it confirmed, among other things, random next-sentence labels, no padding mask, ReLU instead of GELU, and a doubled bias. Its encoder arithmetic was right and is still the core of the model. The old numbers, including a test accuracy of 93.17%, are kept in [docs/history.md](docs/history.md). They come from another model and cannot be compared with the ones above.

## Credits

- **BERT:** Devlin, Chang, Lee and Toutanova, [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805). NSP pairs follow the algorithm of [Google's code](https://github.com/google-research/bert).
- **Classifier weights:** [`finetunes/multiberts-seed_0-ag_news`](https://huggingface.co/finetunes/multiberts-seed_0-ag_news), Apache-2.0, fine-tuned from [MultiBERTs](https://arxiv.org/abs/2106.16163) by Sellam et al.
- **BERT-Tiny:** [`google/bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2), Apache-2.0, from [Turc et al.](https://arxiv.org/abs/1908.08962)
- **Data:** [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) in the version of [Zhang, Zhao and LeCun](https://arxiv.org/abs/1509.01626), and [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) by [Merity et al.](https://arxiv.org/abs/1609.07843) No dataset text is stored here.
- **Reference and runtime:** Hugging Face [Transformers](https://github.com/huggingface/transformers) and [ONNX Runtime](https://github.com/microsoft/onnxruntime).

The code is under the [MIT License](LICENSE).
