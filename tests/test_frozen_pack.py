"""AX-04. Signed-inventory checks must survive corrupt and interrupted imports."""

import hashlib
import io

import pytest

from evoninfer import frozen_pack as pack


def identity(data):
    return len(data), hashlib.sha256(data).hexdigest()


def test_exact_mixed_reconstruction(monkeypatch):
    monkeypatch.setattr(pack, "CHUNK", 50)
    source = bytes(range(150))
    delta = (
        pack.MAGIC
        + pack.RECORD.pack(pack.INSERT, 0, 4)
        + b"GGUF"
        + pack.RECORD.pack(pack.SCALES, 50, 100)
        + b"abcd"
        + pack.RECORD.pack(pack.COPY, 0, 50)
    )
    expected = b"GGUFab" + source[52:100] + b"cd" + source[102:] + source[:50]
    out = io.BytesIO()
    pack.reconstruct(
        io.BytesIO(source), io.BytesIO(delta), out, identity(expected)
    )
    assert out.getvalue() == expected


@pytest.mark.parametrize(
    "kind,offset,count",
    [
        (0, 0, 1),
        (1, 0, 0),
        (1, 0, 101),
        (1, 2**64 - 1, 1),
        (2, 1, 1),
        (3, 0, 49),
    ],
)
def test_untrusted_offsets(kind, offset, count):
    data = pack.MAGIC + pack.RECORD.pack(kind, offset, count)
    with pytest.raises(ValueError, match="range"):
        pack.reconstruct(
            io.BytesIO(), io.BytesIO(data), io.BytesIO(), identity(bytes(100))
        )


@pytest.fixture
def model(tmp_path, monkeypatch):
    base, ngram, delta, dest = (
        tmp_path / n for n in ("base", "ngram", "delta", "pack")
    )
    base.write_bytes(b"base")
    ngram.write_bytes(b"table")
    delta.write_bytes(
        pack.MAGIC
        + pack.RECORD.pack(pack.COPY, 0, 4)
        + pack.RECORD.pack(pack.INSERT, 0, 1)
        + b"!"
    )
    for key, data in (
        ("BASE", b"base"),
        ("NGRAM", b"table"),
        ("EXPERT", b"base!"),
    ):
        monkeypatch.setattr(pack, key, identity(data))
    monkeypatch.setattr(pack, "DELTA", identity(delta.read_bytes()))
    return base, ngram, delta, dest


def test_publish_once_without_duplicate_ngram(model):
    base, ngram, _, dest = model
    assert pack.install(*model).read_bytes() == b"base!"
    assert not (dest / pack.SECOND).samefile(ngram)
    (dest / pack.SECOND).write_bytes(b"other")
    assert ngram.read_bytes() == b"table"
    with pytest.raises(FileExistsError):
        pack.install(*model)
    assert base.read_bytes() == b"base"


@pytest.mark.parametrize("index", [0, 1, 2])
def test_corrupt_input_never_activated(model, index):
    src = model[index]
    src.write_bytes(src.read_bytes()[:-1] + b"?")
    with pytest.raises(ValueError):
        pack.install(*model)
    assert not model[-1].exists()


@pytest.mark.parametrize("error", ["short", "extra", "disk"])
def test_interrupted_install_is_recoverable(model, monkeypatch, error):
    base, ngram, delta, dest = model
    original = delta.read_bytes()
    with monkeypatch.context() as patch:
        if error == "disk":

            def fail(fd):
                raise OSError("disk full")

            patch.setattr(pack.os, "fsync", fail)
        else:
            delta.write_bytes(
                original[:-1] if error == "short" else original + b"x"
            )
        with pytest.raises((ValueError, OSError)):
            pack.install(*model)
    assert not dest.exists()
    assert set(dest.parent.iterdir()) == {base, ngram, delta}
    delta.write_bytes(original)
    assert pack.install(*model).read_bytes() == b"base!"
