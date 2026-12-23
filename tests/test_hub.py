"""Downloads are pinned by revision and hash. Nothing is downloaded here."""
import hashlib

import pytest

from bert_pytorch import hub


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    asked = []

    def download(repo_id, filename, revision, repo_type):
        asked.append((repo_id, filename, revision, repo_type))
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"content")
        return str(path)

    monkeypatch.setattr(hub, "_download", download)
    return asked


def source(digest):
    return hub.Source("someone/model", "a" * 40, "model", {"config.json": digest})


def test_files_are_requested_at_the_pinned_revision(fake_hub, tmp_path):
    folder = hub.fetch(source(hashlib.sha256(b"content").hexdigest()))
    assert folder == tmp_path and fake_hub == [("someone/model", "config.json", "a" * 40, "model")]


def test_a_changed_file_is_refused(fake_hub):
    with pytest.raises(ValueError, match="config.json .* has changed"):
        hub.fetch(source("0" * 64))


def test_every_source_names_a_full_revision_and_hashes():
    for s in (hub.AG_NEWS_BERT, hub.BERT_TINY, hub.AG_NEWS, hub.WIKITEXT):
        assert len(s.revision) == 40 and s.files and all(len(h) == 64 for h in s.files.values())
