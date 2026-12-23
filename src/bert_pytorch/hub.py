"""The external files this project uses, each pinned by revision and SHA-256.

Nothing is downloaded on import. Files go to Hugging Face's cache (``HF_HOME``).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    kind: str  # "model" or "dataset"
    files: dict[str, str]  # {file: SHA-256}


# BERT-base (MultiBERTs, seed 0) fine-tuned on AG News by its uploader, Apache-2.0. Not trained here.
AG_NEWS_BERT = Source(
    "finetunes/multiberts-seed_0-ag_news",
    "2330d2c6bb9cb4eca769f3063d63329cbf1793d1",
    "model",
    {
        "config.json": "9a4070ddcbf9b9bdd0b1424c9081dcc0ac249c54cdacaed42272bf4962269588",
        "tokenizer.json": "79ea220416a57ca8acdf069d71875d5d2ddadef66021aeb6c120a7c546c04344",
        "model.safetensors": "3d7abc44679d5454e48f72f819d641aa8ec1613090f0bbe8aa4ab44d20501169",
    },
)
# Google's smallest BERT, Apache-2.0. Has the MLM and NSP heads that the classifier lacks.
BERT_TINY = Source(
    "google/bert_uncased_L-2_H-128_A-2",
    "30b0a37ccaaa32f332884b96992754e246e48c5f",
    "model",
    {
        "config.json": "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
        "model.safetensors": "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
    },
)
# Its licence is listed as "unknown" and the source allows non-commercial use only, so its text is never republished.
AG_NEWS = Source(
    "fancyzhx/ag_news",
    "eb185aade064a813bc0b7f42de02595523103ca4",
    "dataset",
    {"data/test-00000-of-00001.parquet": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb"},
)
# Articles for sentence pairs, CC BY-SA. Only the small validation part, to check the pair builder on real text.
WIKITEXT = Source(
    "Salesforce/wikitext",
    "b08601e04326c79dfdd32d625aee71d232d685c3",
    "dataset",
    {"wikitext-2-raw-v1/validation-00000-of-00001.parquet": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"},
)


def _download(repo_id: str, filename: str, revision: str, repo_type: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError('downloading needs the "data" extra: pip install -e ".[data]"') from exc
    return hf_hub_download(repo_id, filename, revision=revision, repo_type=repo_type)


def fetch(source: Source) -> Path:
    """Download what is not cached yet, check every file, and return the folder."""
    folder = None
    for name, expected in source.files.items():
        path = Path(_download(source.repo, name, source.revision, source.kind))
        with path.open("rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != expected:
            raise ValueError(f"{name} of {source.repo} has changed: SHA-256 is {found}, expected {expected}")
        folder = path.parents[name.count("/")]
    return folder
