"""Which files are built. The real models are not needed for this."""
import pytest

from bert_pytorch import models


@pytest.fixture
def built(monkeypatch, tmp_path):
    pytest.importorskip("onnx", reason='needs the "onnx" extra')
    pytest.importorskip("onnxscript", reason='needs the "onnx" extra')
    pytest.importorskip("onnxruntime", reason='needs the "onnx" extra')
    from bert_pytorch import export, hub, interop, quantize

    made = []

    def write(path, **options):
        made.append((path.name, options))
        path.write_bytes(b"new")

    monkeypatch.setenv("BERT_ARTIFACTS", str(tmp_path))
    monkeypatch.setattr(hub, "fetch", lambda source: tmp_path)
    monkeypatch.setattr(interop, "load_checkpoint", lambda *a: None)
    monkeypatch.setattr(export, "export_onnx", lambda model, path, labels: write(path))
    monkeypatch.setattr(quantize, "quantize", lambda source, target, **options: write(target, **options))
    return tmp_path, made


def test_existing_files_are_left_alone_on_request(built):
    folder, made = built
    for name in ("fp32.onnx", "int8.onnx", "int8_linear.onnx"):
        (folder / name).write_bytes(b"old")
    models.build(missing_only=True)
    assert made == [("int8_mixed.onnx", {"keep_float": ["bert.layers.9.ffn.linear2", "bert.layers.10.ffn.linear2"]})]
    assert (folder / "fp32.onnx").read_bytes() == b"old"


def test_a_full_build_makes_every_file(built):
    folder, made = built
    models.build()
    assert [name for name, _ in made] == list(models.ONNX_FILES.values()) and len(made) == 4
    assert dict(made)["int8.onnx"] == {} and dict(made)["int8_linear.onnx"] == {"embeddings": False}


def test_describing_the_mixed_file_never_builds_anything(built):
    with pytest.raises(SystemExit):
        models.main(["--mixed"])
    assert built[1] == []


def test_every_variant_says_what_it_is():
    assert set(models.PRECISIONS) == set(models.ONNX_FILES) and len(set(models.PRECISIONS.values())) == 4
    assert models.PRECISIONS["onnx-int8-mixed"] == "int8, float32: bert.layers.9.ffn.linear2, bert.layers.10.ffn.linear2"
