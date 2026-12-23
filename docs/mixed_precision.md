# Follow-up: INT8 with two layers left in FP32

> **This is an exploratory experiment.** Its idea comes from results on the AG News test set, and it is judged on the same test set. A good result is a hint, not an independent confirmation.

## Question

INT8 makes 63 more errors than FP32 on 7,600 texts. A [study of 50 texts](results/README.md#where-the-change-in-the-int8-scores-comes-from) showed that the inputs of two of the 74 linear layers cause almost all of the change in the scores. It did not show that they cause the errors. So: **if exactly these two layers stay in FP32, does the accuracy come back, and what is left of the savings?**

## Answer

Added on 23 December 2026, after the measurements. The protocol below is unchanged.

**On this test set, yes: the accuracy comes back. Most of the savings against ONNX Runtime FP32 stay. Of the small lead over PyTorch for large batches, little is left.**

<!-- mixed_overview -->
| Model | Right answers of 7,600 | Accuracy | Macro F1 | Model file | Process memory | One text of 64 tokens | Eight texts of 128 tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 7,203 | 94.78% | 0.9478 | 438 MB | 621 MB | 27.7 ms | 227 ms |
| ONNX Runtime FP32 | 7,203 | 94.78% | 0.9478 | 438 MB | 635 MB | 34.0 ms | 532 ms |
| ONNX Runtime INT8 | 7,140 | 93.95% | 0.9394 | 110 MB | 189 MB | 12.6 ms | 190 ms |
| INT8 with two FP32 layers | 7,202 | 94.76% | 0.9476 | 124 MB | 205 MB | 13.7 ms | 207 ms |
<!-- end -->

Speed and memory of all four models were measured side by side in a new session, so the times differ slightly from the main results in the [README](../README.md#speed). The accuracy of the first three models is the published one; only the new file was evaluated. Process memory is read after one text of 128 tokens.

Words used below: "mixed" is INT8 with two FP32 layers. The "main session" is the earlier one behind the main results; the protocol calls it the published session.

- **Accuracy:** 7,202 right answers, against 7,203 with FP32 and 7,140 with INT8. By the rules below this is "recovered".
- **Price:** the file has 124.1 MB instead of 110.0, which is still 3.5 times smaller than FP32. It is 8 to 9% slower than INT8, and the process needs 205 MB instead of 189.
- **Against PyTorch:** by the rules it is faster in all six settings. The gain is clear for one text of 64 or 128 tokens: 2.0 and 1.4 times. For eight texts of 128 or 256 tokens this session probably [overstates the lead](#against-pytorch), and "about the same speed" is the safer reading.
- **Not shown:** that this holds for other texts, models or tasks. The experiment was chosen after INT8 had lost accuracy on this very test set. A confirmation needs labelled texts that played no part in it, and none were used here.

## Protocol

Written on 23 December 2026 and pushed before the new file was built. The rules are also [code](../benchmarks/mixed_rules.py) with [tests](../tests/test_mixed_rules.py).

### What is tested

One new file, `onnx-int8-mixed`. It is made from the same FP32 file and with the same settings as the published INT8 file, with one exception: the second feed-forward layers of encoder layers 10 and 11 (`bert.layers.9.ffn.linear2` and `bert.layers.10.ffn.linear2`) keep their weights and inputs in FP32. The other 72 linear layers and the 3 embedding tables stay in 8 bits.

It is compared with the published PyTorch FP32, ONNX FP32 and ONNX INT8 models, identified by their SHA-256.

**One variant, one accuracy run, one speed session, one memory session.** No other choice of layers is tried, whatever comes out. The file is built again only if the check of its precision fails, and that check comes before any accuracy is measured. There is no preview on part of the test set. If the accuracy run crashes, it may be started again only with the same file and code, and this is reported.

### Rules

| Question | Rule |
|---|---|
| Does accuracy improve over INT8? | The 95% interval of the paired difference lies above 0 |
| Is it recovered? | **"Recovered"**: it improves, and the interval against FP32 stays above −0.25 points. **"Partly recovered"**: it only improves. Otherwise **"not recovered"** |
| Is it still worse than FP32? | Written only if an exact sign test on the changed answers gives p < 0.05. Few answers may differ, and the interval is unreliable then |
| Is speed kept? | In each of six settings: faster than ONNX FP32 in every round, and the median ratio to INT8 over the rounds is at most 1.15 |
| Overall answer | "Yes" if accuracy is recovered and speed is kept. It is always given together with the comparison with PyTorch |
| Against PyTorch | "Faster" needs every round, as before. If the median ratio is from 0.95 to 1.05, it is called "about the same speed" whatever the rounds say |

The size needs no rule, because it can be calculated: 124.1 MB, 3.5 times smaller than FP32.

The interval covers chance in the choice of texts. It does not cover that the experiment was chosen after seeing this test set.

"63 more errors" is a net number: INT8 loses 119 right answers and gains 56. The report therefore says how many of the 119 return, how many of the 56 stay, and how many errors are new.

### Expected before the measurement

The two layers do 1/18 of the multiplications in the encoder's linear layers. If this share takes as long as in the published ONNX FP32 run, then:

| Batch | Tokens | Slower than INT8 by | PyTorch time / mixed time |
|---|---|---|---|
| 1 | 64 | 9% | 1.97x |
| 1 | 128 | 9% | 1.38x |
| 1 | 256 | 8% | 1.07x |
| 8 | 64 | 10% | 1.10x |
| 8 | 128 | 11% | 1.03x |
| 8 | 256 | 10% | 1.01x |

The speed rule is therefore expected to pass and guards against surprises. **The open questions are the accuracy, and whether the lead over PyTorch survives for large batches.**

### How it is measured

- **Accuracy:** as in [benchmark.md](benchmark.md): all 7,600 texts, one at a time, at most 128 tokens, 4 threads. The three published models keep their published predictions.
- **Speed:** all four models in one new session, with the limits, pauses and rejection rules of [benchmark.md](benchmark.md). Batch sizes 1 and 8; 64 tokens (half of the news texts have 50 or fewer), 128 and 256. The 256-token settings show speed only, because accuracy is measured with at most 128.
- **Order:** eight rounds of 10 samples. Every model takes each position twice, and directly follows every other model twice within the rounds. "Every round" now means eight instead of six.
- **Memory:** as before, three fresh processes per model, after one text and after eight texts of 128 tokens.
- **Two sessions are never mixed.** Statements about the three published models keep the published session. The new model is compared only within the new session. If a verdict about the published models differs between the two, that is said.

## Results

One file, one accuracy run, one speed session and one memory session, as planned. Nothing had to be built or started again. The numbers and tables come from the [raw files](results/mixed), and [a test](../tests/test_mixed_results.py) recomputes them. Another test there fails if the protocol above or the rules differ from what was pushed before the file existed.

### By the rules

<!-- mixed_answer -->
| Question | Measured | Answer by the rules |
| --- | --- | --- |
| Does accuracy improve over INT8? | +0.82 points (+0.49 to +1.14) | yes |
| Is it recovered? | -0.01 points (-0.17 to +0.15) against FP32; the interval must stay above -0.25 | **recovered** |
| Is it still worse than FP32? | 20 answers lost, 19 gained, p = 1.00 | not shown |
| Is speed kept? | 2.3 to 2.6 times faster than ONNX FP32; 1.08 to 1.09 times the time of INT8, at most 1.15 allowed | **yes**, in 6 of 6 settings |
| Overall | Accuracy recovered, speed kept | **yes** |
| Against PyTorch | PyTorch time / mixed time: 1.07 to 2.01 | faster in 6 of 6 settings |
<!-- end -->

### Precision

This was checked before any accuracy was measured. The [record](results/mixed/onnx/operators.json) lists all 74 linear layers with their weights and the kernel that ran.

- **In the file:** the two layers have float32 weights that are identical to those of the FP32 file. The other 72 have int8 weights. All 358 constants that the file shares with the published INT8 file are identical, so the two files differ only in these two layers.
- **When it runs:** ONNX Runtime executed the two layers as `MatMul` with float32 inputs, and the other 72 with its two integer kernels.

### Accuracy

<!-- mixed_answers -->
| Group of texts | Number | With two FP32 layers |
| --- | --- | --- |
| FP32 right, INT8 wrong | 119 | 101 right again |
| FP32 wrong, INT8 right | 56 | 9 still right |
| Both right | 7,084 | 2 new errors |
| Both wrong | 341 | 10 newly right |
| **Net difference between FP32 and INT8** | **63** | **62 recovered** |
<!-- end -->

**The two layers cause almost all of the net loss on this test set.** The two files differ in nothing else, and 62 of the net 63 errors disappear. Of the 119 answers that INT8 lost, 18 stay wrong. Of the 56 that INT8 had gained, 47 are lost again. 30 of these 56 were texts about *World*, so many of them were probably a side effect of the push towards that class, described below.

Against FP32, 45 predictions differ: 20 right answers are lost, 19 are gained, and 6 are wrong in another way. This difference cannot be told from chance (p = 1.00). It does not prove that the two models are equally good: the interval allows a loss of up to 0.17 points.

By class, for PyTorch FP32, INT8 and the new file ("mixed"):

<!-- mixed_classes -->
| Class | Precision FP32 | INT8 | mixed | Recall FP32 | INT8 | mixed | F1 FP32 | INT8 | mixed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| World | 0.9619 | 0.9134 | 0.9575 | 0.9563 | 0.9716 | 0.9595 | 0.9591 | 0.9416 | 0.9585 |
| Sports | 0.9874 | 0.9914 | 0.9874 | 0.9874 | 0.9753 | 0.9884 | 0.9874 | 0.9833 | 0.9879 |
| Business | 0.9407 | 0.9434 | 0.9416 | 0.9016 | 0.8863 | 0.8995 | 0.9207 | 0.9140 | 0.9201 |
| Sci/Tech | 0.9030 | 0.9127 | 0.9055 | 0.9458 | 0.9247 | 0.9432 | 0.9239 | 0.9187 | 0.9239 |
<!-- end -->

INT8 pushed texts towards *World*: 133 of its 191 changed predictions went there, and one left. With the new file 22 of 45 go there and 7 leave, so a small push remains.

The margin is the distance between the two highest scores of a text. With INT8 its median was half as large; now it is almost that of FP32:

<!-- mixed_margins -->
| Variant | 5% of texts below | 25% below | Median | 75% below | Texts with a margin under 1 |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 1.41 | 4.30 | 6.10 | 7.40 | 3.3% |
| ONNX Runtime FP32 | 1.41 | 4.30 | 6.10 | 7.40 | 3.3% |
| ONNX Runtime INT8 | 0.42 | 1.76 | 3.01 | 4.22 | 12.4% |
| INT8 with two FP32 layers | 1.38 | 4.29 | 6.09 | 7.41 | 3.5% |
<!-- end -->

### Speed

Median / 95th percentile in ms, 80 samples per cell:

<!-- mixed_latency -->
| Batch | Tokens | PyTorch FP32 | ONNX Runtime FP32 | ONNX Runtime INT8 | INT8 with two FP32 layers |
| --- | --- | --- | --- | --- | --- |
| 1 | 64 | 27.7 / 30.4 | 34.0 / 38.3 | 12.6 / 14.0 | 13.7 / 13.9 |
| 1 | 128 | 38.7 / 44.5 | 65.9 / 66.3 | 25.0 / 28.4 | 27.1 / 27.7 |
| 1 | 256 | 64.6 / 84.6 | 134.6 / 155.0 | 53.9 / 55.1 | 58.0 / 59.0 |
| 8 | 64 | 115.5 / 128.9 | 251.3 / 297.5 | 92.7 / 111.5 | 101.0 / 117.0 |
| 8 | 128 | 227.4 / 279.5 | 531.8 / 585.7 | 189.6 / 211.2 | 207.2 / 245.8 |
| 8 | 256 | 497.0 / 570.2 | 1190.8 / 1287.0 | 428.8 / 503.4 | 464.3 / 506.4 |
<!-- end -->

Median ratio over the eight rounds, with the lowest and the highest in brackets:

<!-- mixed_ratios -->
| Batch | Tokens | Mixed time / INT8 time | ONNX FP32 time / mixed time | PyTorch time / mixed time |
| --- | --- | --- | --- | --- |
| 1 | 64 | 1.08 (1.07 to 1.11) | 2.48 (2.46 to 2.64) | 2.01 (1.96 to 2.19) |
| 1 | 128 | 1.09 (1.02 to 1.09) | 2.43 (2.42 to 2.44) | 1.43 (1.38 to 1.56) |
| 1 | 256 | 1.08 (1.07 to 1.08) | 2.32 (2.30 to 2.43) | 1.11 (1.07 to 1.35) |
| 8 | 64 | 1.09 (1.00 to 1.11) | 2.49 (2.48 to 2.67) | 1.13 (1.10 to 1.25) |
| 8 | 128 | 1.09 (1.09 to 1.18) | 2.56 (2.30 to 2.65) | 1.10 (1.04 to 1.29) |
| 8 | 256 | 1.08 (1.01 to 1.09) | 2.56 (2.44 to 2.72) | 1.07 (1.03 to 1.18) |
<!-- end -->

![Time of PyTorch divided by the time of each ONNX model in six settings. INT8 and INT8 with two FP32 layers are faster than PyTorch everywhere, clearly for one short text and only slightly for eight long ones. ONNX Runtime FP32 is slower everywhere.](results/mixed/m2/speed.png)

### Against PyTorch

By the rules, the new file is faster than PyTorch in all six settings: it won every round, counting accepted measurements only. **Three points weaken this result.**

**1. PyTorch was slower than before.** Its median was 2 to 6% higher than in the main session, while that of INT8 changed by at most 0.6%. The last column uses only the calm rounds. These are rounds 1, 4 and 6, in which PyTorch was at most 2% slower than in the main session in every setting.

<!-- mixed_sessions -->
| Batch | Tokens | PyTorch FP32, time against the main session | ONNX Runtime FP32, time against the main session | ONNX Runtime INT8, time against the main session | PyTorch time / mixed time, all rounds | calm rounds only |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | +2.2% | +0.3% | +0.6% | 2.01x | 1.97x |
| 1 | 128 | +2.9% | +0.0% | +0.4% | 1.43x | 1.39x |
| 1 | 256 | +4.2% | +0.8% | +0.4% | 1.11x | 1.07x |
| 8 | 64 | +4.1% | +0.0% | +0.5% | 1.13x | 1.10x |
| 8 | 128 | +5.5% | -3.4% | +0.2% | 1.10x | 1.05x |
| 8 | 256 | +3.9% | -1.5% | +0.2% | 1.07x | 1.04x |
<!-- end -->

In the calm rounds the lead for eight texts of 128 and 256 tokens is 1.05 and 1.04, which the rules would call "about the same speed". This selection was made after seeing the data and is not part of the rules. It picks rounds in which PyTorch was fast, so it tends to lower the lead.

**2. The rejection rule removed slow measurements of the INT8 files only.** 7 of 199 measurements ran too much on the slower cores and were repeated, as the protocol demands. PyTorch's slow rounds stayed within the limit and count:

<!-- mixed_rejected -->
| Model | Measurements used | Rejected and repeated | Reasons |
| --- | --- | --- | --- |
| PyTorch FP32 | 48 | 0 | none |
| ONNX Runtime FP32 | 48 | 0 | none |
| ONNX Runtime INT8 | 48 | 4 | 75 to 88% of the CPU time on performance cores, at least 90% needed (4) |
| INT8 with two FP32 layers | 48 | 3 | 77 to 86% of the CPU time on performance cores, at least 90% needed (3) |
<!-- end -->

This matters for one text of 256 tokens. With the rejected first attempts instead of the repeats, PyTorch would have won one round there against the new file (ratio 0.96) and one against INT8 (0.84). Both verdicts would then be "no clear difference". The other verdicts on this page, including "speed is kept", would stay the same.

**3. The cause is not known.** Other work on the Mac is possible. In rounds 5, 7 and 8 the share of PyTorch's CPU time on the fast cores fell to 94 to 95% in some settings, against at least 98.6% in the main session. Rounds 2 and 3 were slow without this sign.

**INT8 itself:** in the main session, INT8 against PyTorch was "no clear difference" for one text of 256 tokens and for eight of 64, because of one slow round each. Here INT8 was faster in all eight rounds of both, again counting accepted measurements only. The published verdicts stay as they are.

### Compared with the expectation

<!-- mixed_expected -->
| Batch | Tokens | Slower than INT8: expected | measured | PyTorch time / mixed time: expected | measured |
| --- | --- | --- | --- | --- | --- |
| 1 | 64 | 9% | 8% | 1.97x | 2.01x |
| 1 | 128 | 9% | 9% | 1.38x | 1.43x |
| 1 | 256 | 8% | 8% | 1.07x | 1.11x |
| 8 | 64 | 10% | 9% | 1.10x | 1.13x |
| 8 | 128 | 11% | 9% | 1.03x | 1.10x |
| 8 | 256 | 10% | 8% | 1.01x | 1.07x |
<!-- end -->

The slowdown against INT8 is as expected or slightly smaller. The larger lead over PyTorch comes mostly from PyTorch's slower rounds. For eight texts of 256 tokens these explain only about half of it; the rest is that the new file was slightly faster than expected.

### Memory

Physical footprint of a fresh process, median of three:

<!-- mixed_memory -->
| Variant | Model file | After loading | After one text of 128 tokens | After eight | Peak while loading |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 438 MB | 610 MB | 621 MB | 703 MB | 610 MB |
| ONNX Runtime FP32 | 438 MB | 631 MB | 635 MB | 657 MB | 631 MB |
| ONNX Runtime INT8 | 110 MB | 176 MB | 189 MB | 276 MB | 176 MB |
| INT8 with two FP32 layers | 124 MB | 200 MB | 205 MB | 294 MB | 200 MB |
<!-- end -->

### What was not done

- No other choice of layers was tried, and no other texts were used.
- Every accuracy number is for single texts. Whether padding or other texts in a batch change predictions was not measured for this file.
- The accuracy is measured with at most 128 tokens. The settings with 256 tokens show speed only.
- In other models, or in the same model trained on other data, other layers may be the sensitive ones.

### Files

| File in [results/mixed](results/mixed) | Content |
|---|---|
| `onnx/operators.json` | Weight type and executed kernel of each linear layer, and the comparison with the other two files |
| `ag_news/onnx-int8-mixed.json`, `..._predictions.csv` | Metrics, confusion matrix, predicted class and margin per text |
| `ag_news/changes.json` | What happened to the answers that INT8 lost and gained |
| `m2/latency.jsonl`, `m2/latency.csv` | Every timing sample, and the statistics |
| `m2/memory.json`, `m2/environment.json` | Memory runs, machine, versions, settings and commit |
| `m2/figures.json` | Which raw files the figures were drawn from |
