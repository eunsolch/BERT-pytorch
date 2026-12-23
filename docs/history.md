# Results of the original notebook

These numbers were reported by the first version of this repository, commit [`5d7865a`](https://github.com/eunsolch/BERT-pytorch/tree/5d7865aa90d47ddb7c137efb5e2b64028ba9e005). They are real outputs of [its notebook](https://github.com/eunsolch/BERT-pytorch/blob/5d7865aa90d47ddb7c137efb5e2b64028ba9e005/bert.ipynb). **They are not results of the current code and are not compared with its results anywhere.**

One run on Google Colab with an A100, without a fixed seed. No weights or library versions were saved, and the only log is the output kept in the notebook, so it cannot be repeated exactly.

| Figure | Value | What it is |
|---|---|---|
| MLM loss | 4.156 | Training set (WikiText-2), epoch 47, with dropout on |
| MLM accuracy | 35.7% | Training set, averaged per batch |
| "Perplexity" | 63.8 | Exponential of the training MLM loss. Not comparable with the perplexity of a language model |
| NSP loss | 0.693 | Chance level, because the labels were random |
| NSP accuracy | 50.6% | Chance level |
| Fine-tuning accuracy | 99.4% | Training set (AG News), epoch 8 |
| Test accuracy | 93.17% | AG News, 7,600 texts, averaged per batch, padding not masked |

The model had ReLU activations and no attention mask, so it is not BERT in the strict sense. [audit.md](audit.md) lists its defects.

The accuracy on the project's current pages comes from another model: a public checkpoint, pretrained and fine-tuned by others. The two numbers do not measure an improvement made here.
