import hashlib
from pathlib import Path

import pytest
import torch

import bytecodec
import cml
import cmlz
import structlm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cmlz uses cuda")

DATA = b"def foo(self, x):\n    return self.value + x\n" * 6
UNITS = (b"def ", b"self", b"return ", b" = ", b"\n", b"    ")


def make_pack(tmp_path: Path) -> Path:
    entries = tuple(
        cml.Entry(unit, 1, 0, (f"fit:{i}",)) for i, unit in enumerate(UNITS)
    )
    path = tmp_path / "pack.bin"
    path.write_bytes(cml.pack_bytes(cml.Pack(entries, cml.Config())))
    return path


def make_struct(tmp_path: Path, pack: Path, rope: bool = False) -> tuple[Path, dict]:
    cfg = {
        "pack": str(pack),
        "units": len(UNITS),
        "d": 16,
        "layers": 1,
        "heads": 4,
        "seq": 16,
        "byte_only": False,
        "factor": False,
        "modern": False,
        "dropout": 0.0,
        "rope": rope,
    }
    model = (
        structlm.RopeTrunk(len(UNITS) + 256, 16, 1, 4, 16, 0.0)
        if rope
        else cml.Trunk(len(UNITS) + 256, 16, 1, 4, 16)
    )
    path = tmp_path / "struct.pt"
    torch.save({"cfg": cfg, "state": model.state_dict()}, path)
    return path, cfg


def make_events(tmp_path: Path, pack: Path) -> Path:
    cfg = {
        "d": 16,
        "layers": 1,
        "heads": 4,
        "seq": 16,
        "vocab": len(UNITS) + 256,
        "event_context": True,
        "pack": str(pack),
    }
    model = cml.Trunk(len(UNITS) + 256, 16, 1, 4, 16)
    path = tmp_path / "events.pt"
    torch.save({"cfg": cfg, "state": model.state_dict()}, path)
    return path


def make_byte(tmp_path: Path) -> Path:
    cfg = bytecodec.ByteConfig(d=16, layers=1, heads=4, seq=16, steps=0)
    model = cml.Trunk(256, 16, 1, 4, 16)
    path = tmp_path / "byte.pt"
    bytecodec.save_model(path, model, cfg, 0.0)
    return path


def test_struct_roundtrip_embeds_model_and_pack(tmp_path: Path) -> None:
    pack = make_pack(tmp_path)
    model, _ = make_struct(tmp_path, pack)
    stream, header = cmlz.encode(model, DATA, embed_model=True, embed_pack=True)
    assert header["mode"] == "struct"
    got, back = cmlz.decode(stream)
    assert got == DATA
    assert back["digest"] == hashlib.sha256(DATA).hexdigest()


def test_struct_rope_roundtrip(tmp_path: Path) -> None:
    pack = make_pack(tmp_path)
    model, _ = make_struct(tmp_path, pack, rope=True)
    stream, _ = cmlz.encode(model, DATA, embed_model=True, embed_pack=True)
    got, _ = cmlz.decode(stream)
    assert got == DATA


def test_events_roundtrip_embeds_models(tmp_path: Path) -> None:
    pack = make_pack(tmp_path)
    model = make_events(tmp_path, pack)
    byte = make_byte(tmp_path)
    stream, header = cmlz.encode(
        model, DATA, embed_model=True, embed_pack=True, byte_model_path=byte
    )
    assert header["mode"] == "events"
    assert header["n_spans"] > 0
    got, _ = cmlz.decode(stream)
    assert got == DATA


def test_gap_context_does_not_hurt_the_ideal_bound() -> None:
    bounds = cmlz.parse_bounds(DATA, UNITS)
    assert bounds["spans"] > 0
    assert bounds["order1_bits_per_span"] <= bounds["order0_bits_per_span"] + 1e-9
    assert bounds["order1_bpb"] <= bounds["order0_bpb"] + 1e-9


def test_corrupt_payload_fails_the_digest(tmp_path: Path) -> None:
    pack = make_pack(tmp_path)
    model, _ = make_struct(tmp_path, pack)
    stream, _ = cmlz.encode(model, DATA, embed_model=True, embed_pack=True)
    header, payload = cmlz.unframe(stream)
    header["digest"] = "0" * 64
    with pytest.raises(ValueError):
        cmlz.decode(cmlz.frame(header, payload))
