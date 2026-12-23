# Measured results

Everything here comes from the raw files in this folder. `python -m benchmarks.report` writes the tables and figures. A test fails if a table differs from the raw data, or if the figures were drawn from older data. How the measurements were made: [benchmark.md](../benchmark.md).

The exploratory follow-up with two layers in FP32 has its own session and page: [mixed_precision.md](../mixed_precision.md). It changed none of the results below.

## Accuracy on AG News

All 7,600 test texts, one at a time, at most 128 tokens:

<!-- accuracy -->
| Variant | File | Correct | Accuracy | Macro precision | Macro recall | Macro F1 | Change in points (95% interval) | Predictions changed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 438.0 MB | 7203 of 7600 | 94.78% | 0.9482 | 0.9478 | 0.9478 |  |  |
| ONNX Runtime FP32 | 438.0 MB | 7203 of 7600 | 94.78% | 0.9482 | 0.9478 | 0.9478 | 0 | 0 (0 lost, 0 gained) |
| ONNX Runtime INT8 | 110.0 MB | 7140 of 7600 | 93.95% | 0.9402 | 0.9395 | 0.9394 | -0.83 (-1.17 to -0.49) | 191 (119 lost, 56 gained) |
| ONNX Runtime INT8, float embeddings | 181.5 MB | 7135 of 7600 | 93.88% | 0.9398 | 0.9388 | 0.9387 | -0.89 (-1.24 to -0.55) | 197 (123 lost, 55 gained) |
<!-- end -->

By class, PyTorch FP32 and INT8:

<!-- classes -->
| Class | Precision FP32 | INT8 | Recall FP32 | INT8 | F1 FP32 | INT8 |
| --- | --- | --- | --- | --- | --- | --- |
| World | 0.9619 | 0.9134 | 0.9563 | 0.9716 | 0.9591 | 0.9416 |
| Sports | 0.9874 | 0.9914 | 0.9874 | 0.9753 | 0.9874 | 0.9833 |
| Business | 0.9407 | 0.9434 | 0.9016 | 0.8863 | 0.9207 | 0.9140 |
| Sci/Tech | 0.9030 | 0.9127 | 0.9458 | 0.9247 | 0.9239 | 0.9187 |
<!-- end -->

![Confusion matrices of PyTorch FP32 and ONNX Runtime INT8](m2/confusion.png)

How sure each variant is. The margin is the distance between the two highest scores of a text:

<!-- margins -->
| Variant | 5% of texts below | 25% below | Median | 75% below | Texts with a margin under 1 |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 1.41 | 4.30 | 6.10 | 7.40 | 3.3% |
| ONNX Runtime FP32 | 1.41 | 4.30 | 6.10 | 7.40 | 3.3% |
| ONNX Runtime INT8 | 0.42 | 1.76 | 3.01 | 4.22 | 12.4% |
| ONNX Runtime INT8, float embeddings | 0.43 | 1.72 | 3.01 | 4.20 | 12.5% |
<!-- end -->

## Where the change in the INT8 scores comes from

This was examined after the accuracy was known. The published INT8 file was not changed because of it, but it led to the [follow-up](../mixed_precision.md) with a new file. The arithmetic of the INT8 file was repeated in PyTorch, where the rounding can be switched on for single parts. The scores are compared with FP32 for 50 test texts, without using their labels. For comparison, the average size of an FP32 score is 2.9.

<!-- int8_error -->
| What is rounded to 8 bits | Mean change of the scores |
| --- | --- |
| ONNX Runtime INT8 | 1.236 |
| This calculation, everything in 8 bits | 1.233 |
| Only the weights of linear layers | 0.068 |
| Only the embeddings | 0.020 |
| Only the inputs of linear layers | 1.162 |
| Only the inputs of two layers | 1.159 |
| Everything except the inputs of these two | 0.076 |
<!-- end -->

The second calculation agrees with ONNX Runtime: the scores differ by 0.08 on average. So the change comes from this kind of rounding and not from a fault in the file or the runtime.

INT8 changed none of these 50 predictions. The study explains the shift of the scores, but not the 63 extra errors. Whether the same two layers also cause these was tested later, in the [follow-up](../mixed_precision.md).

"These two" are the second feed-forward layers of encoder layers 10 and 11. Their inputs contain a few very large values. Dynamic quantization stretches its 256 steps over the whole range, so the steps become coarse and most ordinary values are rounded to 0:

<!-- int8_layers -->
| Encoder layer | Largest input | 99.9% of inputs below | One INT8 step | Inputs rounded to 0 | Mean change of the scores if only this input is rounded |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 | 3.0 | 0.04 | 24% | 0.005 |
| 2 | 8 | 2.3 | 0.02 | 27% | 0.004 |
| 3 | 7 | 2.2 | 0.02 | 24% | 0.004 |
| 4 | 6 | 2.0 | 0.02 | 23% | 0.003 |
| 5 | 7 | 1.9 | 0.02 | 21% | 0.003 |
| 6 | 6 | 1.8 | 0.02 | 20% | 0.003 |
| 7 | 8 | 1.8 | 0.02 | 19% | 0.003 |
| 8 | 6 | 1.9 | 0.02 | 15% | 0.003 |
| 9 | 82 | 2.0 | 0.22 | 54% | 0.027 |
| 10 | 188 | 3.6 | 0.61 | 93% | 0.435 |
| 11 | 342 | 3.9 | 0.96 | 93% | 0.329 |
| 12 | 7 | 2.6 | 0.02 | 3% | 0.004 |
<!-- end -->

"Largest" is taken over all 50 texts. The three columns after it are medians over the texts.

## Latency

Median / 95th percentile in ms, 60 samples per cell. The last two columns are the median ratio over six rounds; above 1 means that INT8 is faster.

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

Lowest and highest ratio over the six rounds. "Faster" needs a ratio above 1 in every round:

<!-- ratios -->
| Batch | Tokens | INT8 against ONNX FP32 | INT8 against PyTorch | ONNX FP32 against PyTorch |
| --- | --- | --- | --- | --- |
| 1 | 32 | 2.65 to 2.71, faster | 2.97 to 3.05, faster | 1.11 to 1.14, faster |
| 1 | 64 | 2.69 to 2.71, faster | 2.15 to 2.16, faster | 0.80 to 0.80, slower |
| 1 | 128 | 2.65 to 2.65, faster | 1.51 to 1.51, faster | 0.57 to 0.57, slower |
| 1 | 256 | 1.81 to 2.57, faster | 0.84 to 1.16, no clear difference | 0.45 to 0.47, slower |
| 4 | 32 | 2.74 to 2.75, faster | 1.59 to 1.60, faster | 0.58 to 0.58, slower |
| 4 | 64 | 2.73 to 2.74, faster | 1.28 to 1.29, faster | 0.47 to 0.47, slower |
| 4 | 128 | 2.64 to 2.75, faster | 1.19 to 1.20, faster | 0.43 to 0.45, slower |
| 4 | 256 | 2.67 to 2.82, faster | 1.11 to 1.14, faster | 0.40 to 0.43, slower |
| 8 | 32 | 2.74 to 2.74, faster | 1.26 to 1.27, faster | 0.46 to 0.46, slower |
| 8 | 64 | 1.99 to 2.80, faster | 0.88 to 1.20, no clear difference | 0.43 to 0.44, slower |
| 8 | 128 | 2.82 to 2.97, faster | 1.13 to 1.15, faster | 0.38 to 0.41, slower |
| 8 | 256 | 2.73 to 2.84, faster | 1.11 to 1.13, faster | 0.39 to 0.41, slower |
<!-- end -->

Measurements repeated because of the conditions described in the protocol:

<!-- rejected -->
| Variant | Measurements used | Rejected | Reasons |
| --- | --- | --- | --- |
| PyTorch FP32 | 72 | 0 | none |
| ONNX Runtime FP32 | 72 | 0 | none |
| ONNX Runtime INT8 | 72 | 0 | none |
<!-- end -->

![Latency by sequence length for batch sizes 1, 4 and 8](m2/latency.png)

![Sequences per second at 128 tokens](m2/throughput.png)

## Memory

Physical footprint of a fresh process, median of three:

<!-- memory -->
| Variant | Model file | After loading | After one text of 128 tokens | After eight | Peak while loading |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 438 MB | 610 MB | 621 MB | 703 MB | 610 MB |
| ONNX Runtime FP32 | 438 MB | 631 MB | 635 MB | 657 MB | 631 MB |
| ONNX Runtime INT8 | 110 MB | 176 MB | 189 MB | 276 MB | 176 MB |
<!-- end -->

![Model file, process memory and accuracy of the three variants](m2/size_memory_accuracy.png)

The accuracy intervals in this figure are for each variant alone. The three variants saw the same texts, so the change in the accuracy table, which compares them text by text, is the right figure for the loss.

## Tokenization

Tokenizing one text takes 0.056 ms, the median of three passes over all 7,600 texts. It is not part of the latencies above.

## Forming batches from real texts

504 AG News texts in batches of 8. "Fixed 128" is what the original code did. The variants ran one after another here, so compare within a column and not across.

<!-- padding -->
| Padding | Share of padding | PyTorch FP32, texts/s | ONNX Runtime FP32, texts/s | ONNX Runtime INT8, texts/s | INT8 predictions that differ from single texts |
| --- | --- | --- | --- | --- | --- |
| fixed 128 | 59% | 37 | 14 | 41 | 8 |
| longest in batch | 33% | 59 | 24 | 69 | 6 |
| sorted by length | 1% | 84 | 36 | 102 | 8 |
<!-- end -->

## Files

| File | Content |
|---|---|
| `m2/latency.jsonl` | Every timing sample with its round, order and conditions, including rejected blocks |
| `m2/latency.csv` | Statistics per cell |
| `m2/figures.json` | Which raw files the figures were drawn from |
| `m2/memory.json` | File sizes and all memory runs |
| `m2/tokenization.json`, `m2/padding.json`, `m2/reference.json` | The three side experiments |
| `m2/environment.json` | Machine, versions, settings and commit |
| `ag_news/*.json` | Metrics and confusion matrix per variant |
| `ag_news/*_predictions.csv` | Predicted class and margin per row of the test file |
| `ag_news/changes.json` | How predictions differ from PyTorch FP32 |
| `onnx/operators.json` | Operators and weight types of each file, and what ran in INT8 |
| `onnx/int8_error.json` | Which rounding changes the scores, and by how much |
| `correctness/checkpoint_parity.json` | Differences from Hugging Face at every stage |
| `mixed/` | The follow-up with two layers in FP32, [described on its page](../mixed_precision.md#files) |

AG News texts are not included. The dataset's licence is listed as unknown, and its source allows non-commercial use only.
