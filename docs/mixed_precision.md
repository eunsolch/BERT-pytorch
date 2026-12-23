# Follow-up: INT8 with two layers left in FP32

> **This is an exploratory experiment.** Its idea comes from results on the AG News test set, and it is judged on the same test set. A good result is a hint, not an independent confirmation.

## Question

INT8 makes 63 more errors than FP32 on 7,600 texts. A [study of 50 texts](results/README.md#where-the-change-in-the-int8-scores-comes-from) showed that the inputs of two of the 74 linear layers cause almost all of the change in the scores. It did not show that they cause the errors. So: **if exactly these two layers stay in FP32, does the accuracy come back, and what is left of the savings?**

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
