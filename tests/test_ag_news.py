"""The dataset loader refuses a file that is not the expected one. No download."""
import pytest

pa = pytest.importorskip("pyarrow", reason='needs the "data" extra')
import pyarrow.parquet as pq  # noqa: E402

from bert_pytorch.data import ag_news  # noqa: E402


def write(path, labels, names=("World", "Sports", "Business", "Sci/Tech")):
    table = pa.table({"text": [f"text {i}" for i in range(len(labels))], "label": labels})
    info = '{"info": {"features": {"label": {"names": [%s], "_type": "ClassLabel"}}}}' % ", ".join(f'"{n}"' for n in names)
    pq.write_table(table.replace_schema_metadata({"huggingface": info}), path)
    return path


def test_a_balanced_file_is_read(tmp_path):
    texts, labels = ag_news.read(write(tmp_path / "f.parquet", [0, 1, 2, 3] * 5), per_class=5)
    assert texts[2] == "text 2" and labels[:4] == [0, 1, 2, 3] and len(texts) == 20


def test_unexpected_contents_are_refused(tmp_path):
    with pytest.raises(ValueError, match="per class"):
        ag_news.read(write(tmp_path / "f.parquet", [0, 1, 2, 2]), per_class=1)
    with pytest.raises(ValueError, match="label order"):
        ag_news.read(write(tmp_path / "f.parquet", [0, 1, 2, 3], names=("Sports", "World", "Business", "Sci/Tech")), per_class=1)
