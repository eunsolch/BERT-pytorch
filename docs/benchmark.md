# How accuracy and speed are measured

This page was written before the final runs. Its limits are not changed afterwards: a limit that is missed is reported as missed.

*Added on 23 December 2026:* an exploratory follow-up measured a fourth model with the same limits, but in its own session with eight rounds. Its rules are in [mixed_precision.md](mixed_precision.md). Nothing below was changed for it.

## What is compared

One classifier, one set of weights, three ways to run it on the CPU:

| Variant | What runs |
|---|---|
| PyTorch FP32 | The model in `src/bert_pytorch/model.py`, evaluation and inference mode |
| ONNX Runtime FP32 | The same model, exported to ONNX |
| ONNX Runtime INT8 | That file after dynamic quantization, with one scale per matrix. Linear layers: signed 8-bit weights around zero. Embeddings: unsigned 8-bit with an offset, turned back into float32 after the lookup |

The INT8 settings were chosen before any accuracy was measured and are not tuned. There is no clean data to tune them on: the public checkpoint was trained on the whole training part of AG News, and tuning on the test part would make the result look better than it is. A second INT8 file with float embeddings is reported for size and accuracy only.

**The three variants do not use the same hardware path.** On a Mac, PyTorch hands matrix products to Apple's Accelerate library. ONNX Runtime's Mac build does not use Accelerate and brings its own kernels. Two ratios are therefore reported and never merged:

- **INT8 against ONNX Runtime FP32:** what quantization gains inside one runtime.
- **INT8 against PyTorch FP32:** what switching from the plain PyTorch model gains in practice.

## Accuracy

- All 7,600 test texts of AG News at a pinned revision, at most 128 tokens.
- One text at a time and without padding. INT8 takes the range of an activation from the whole batch, so other texts or padding could change a prediction.
- PyTorch FP32 must land within 15 correct answers of the 7,200 that the checkpoint's author reports. Otherwise nothing else is measured until the reason is known.
- **Target for INT8:** at most 1.0 percentage point below FP32. This is a target, not a promise.

## Speed

- **Grid:** batch sizes 1, 4 and 8, sequence lengths 32, 64, 128 and 256. Every sequence is filled with real token ids and has no padding. AG News texts are mostly shorter than 128 tokens, so 256 shows how the time grows and is not a typical input.
- **Timed:** from token ids in memory to logits as a NumPy array, including input checks. Loading and tokenization are not included; tokenization is measured on its own.
- **Order:** six rounds. Each round runs the three variants in a different one of their six possible orders. Every variant starts as a fresh process in every round, runs each cell 5 times without timing and then 10 times with timing. That gives 60 samples per cell. The order of the cells changes per round and is the same for all variants in a round.
- **Threads:** 4 for every variant, set explicitly. Apple's library may ignore this setting.
- **Conditions:** mains power and low-power mode off. Before each block, at least 20 seconds of rest and thermal state "nominal" (level 0); otherwise the run stops. This Mac has no fan.
- **Pauses:** after each cell, a block rests as long as the cell took, at most 20 seconds. After a rejected cell it rests 20 seconds.
- **Rejected measurements:** right after a cell is timed, and before the pause, the conditions are read. The cell is repeated only if the Mac was not on mains power, if low-power mode was on, if the thermal state was "serious" or worse (level 2), or if less than 90% of the CPU time of the timed runs was spent on performance cores. The measured speed plays no part. After four failed attempts the run stops and that block is measured again as a whole. Rejected samples stay in the raw file, and their number is published.
- **Reported:** median, 95th percentile and interquartile range of the 60 samples, sequences and tokens per second, and the ratio of medians in each round.
- **"Faster" is only written** if the ratio is above 1 in all six rounds.

**Changes before the final run.** One trial round was run on battery with other programs open, and its numbers were discarded. It showed that the long ONNX Runtime FP32 block heated the Mac to the thermal state "serious", so the pauses were added. A code review then showed that the conditions were read too late and for a whole block, which hides a disturbed short cell. They are now judged for every cell. The limits themselves were not changed. The review also corrected the description of the INT8 embeddings above; the file did not change.

**After the final run** no rule or limit was changed. One description was made more careful: the first ratio above used to say "everything else equal", which ignored that it also depends on how good ONNX Runtime's FP32 kernels are.

## Memory

- The size of the model file is the main result.
- Process memory is macOS's physical footprint, the figure Activity Monitor shows. It is read in a fresh process after loading and again after inference, three times per variant, for one text of 128 tokens and for eight. The ONNX Runtime process never imports PyTorch.
- The peak includes loading the weights and says little about inference. It is reported separately.

## What this cannot show

One laptop, one model, one dataset, one runtime version. Other processors use other kernels, and another machine can order the three variants differently.
