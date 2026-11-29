import base64
import struct

import pytest

import fillcopy
import templates
import tpack


def test_pack_build_save_search(tmp_path) -> None:
    (tmp_path / "a.py").write_text("def alpha(self, x):\n    return self.value + x\n")
    (tmp_path / "b.py").write_text("def beta(self, y):\n    return self.value + y\n")
    pack = tpack.build(tmp_path, min_fill=4, min_count=1, max_n=8)
    assert pack["templates"]
    assert pack["fills"]
    out = tmp_path / "x.tpack"
    assert tpack.save(pack, out) > 0
    loaded = tpack.load(out)
    hits = tpack.search(loaded, b"def")
    assert hits


def test_pack_diff(tmp_path) -> None:

    def row(text: bytes, count: int) -> dict:
        return {
            "key": [{"f": base64.b64encode(text).decode("ascii")}],
            "count": count,
            "files": [],
        }

    a = {"templates": [row(b"def ", 1)], "fills": [{"value": "x", "count": 1}]}
    b = {
        "templates": [row(b"def ", 2), row(b"while ", 1)],
        "fills": [{"value": "x", "count": 2}, {"value": "y", "count": 1}],
    }
    d = tpack.diff(a, b)
    assert [r["key"] for r in d["added"]] == [row(b"while ", 1)["key"]]
    assert not d["removed"]
    assert len(d["changed"]) == 1
    assert d["changed"][0]["before"]["count"] == 1
    assert d["changed"][0]["after"]["count"] == 2
    assert [r["value"] for r in d["fills_added"]] == ["y"]
    assert d["fills_changed"][0]["after"]["value"] == "x"

    path = tmp_path / "x.tpack"
    tpack.save(b, path)
    assert len(tpack.digest(path)) == 64


def test_pack_lib_parses(tmp_path) -> None:
    source = "def alpha(self, x):\n    return self.value + x\n"
    (tmp_path / "a.py").write_text(source * 2)
    pack = tpack.build(tmp_path, min_fill=4, min_count=1, max_n=8)
    lib = tpack.lib_from_pack(pack)
    assert lib
    assert all(key[0].startswith((b"F", b"H")) for key in lib)
    events = fillcopy.parse(source.encode(), lib, 4, 8)
    assert any(isinstance(event, templates.Hit) for event in events)


def test_concept_codec_roundtrip(tmp_path) -> None:
    train = tmp_path / "train"
    train.mkdir()
    (train / "a.py").write_text("def alpha(self, x):\n    return self.value + x\n" * 10)
    target = tmp_path / "target.py"
    target.write_bytes(
        b"def beta(self, long_name):\n    return self.value + long_name\n"
    )
    pack = tmp_path / "lib.tpack"
    tpack.run_fit(train, pack, min_fill=4, min_count=1, max_n=8)
    blob = tmp_path / "target.cmlc"
    out = tmp_path / "out.py"
    tpack.run_codec("encode", pack, train, target, blob, 4, 8)
    tpack.run_codec("decode", pack, train, blob, out, 4, 8)
    assert out.read_bytes() == target.read_bytes()


def test_concept_codec_refuses_tamper(tmp_path) -> None:
    train = tmp_path / "train"
    train.mkdir()
    (train / "a.py").write_text("def alpha(self, x):\n    return self.value + x\n" * 10)
    target = tmp_path / "target.py"
    target.write_bytes(
        b"def beta(self, long_name):\n    return self.value + long_name\n"
    )
    pack = tmp_path / "lib.tpack"
    tpack.run_fit(train, pack, min_fill=4, min_count=1, max_n=8)
    blob = tmp_path / "target.cmlc"
    tpack.run_codec("encode", pack, train, target, blob, 4, 8)
    box = bytearray(blob.read_bytes())
    start = 8 + struct.unpack_from("<I", box, 4)[0]
    box[start] ^= 1
    blob.write_bytes(box)
    with pytest.raises(SystemExit):
        tpack.run_codec("decode", pack, train, blob, tmp_path / "out.py", 4, 8)
