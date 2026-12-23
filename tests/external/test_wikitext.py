"""The sentence-pair builder on real articles. Downloads 0.7 MB once."""
import random

import pyarrow.parquet as pq

from bert_pytorch import hub
from bert_pytorch.data.nsp import build_pairs, documents_from_wikitext


def test_pairs_from_real_articles():
    path = hub.fetch(hub.WIKITEXT) / "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
    documents = documents_from_wikitext(pq.read_table(path)["text"].to_pylist(), str.split)
    assert len(documents) == 60  # the number of articles its authors give for this part
    pairs = build_pairs(documents, 125, random.Random(0))
    random_share = sum(p.label for p in pairs) / len(pairs)
    print(f"{len(pairs)} pairs, {random_share:.1%} random")
    assert len(pairs) > 1000 and 0.45 < random_share < 0.6
