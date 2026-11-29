import os
from pathlib import Path

import pytest
import torch

import cml
import portfolio

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="portfolio struct arm uses cuda"
)

DATA = b"def foo(self, x):\n    return self.value + x\n" * 6
UNITS = (b"def ", b"self", b"return ", b" = ", b"\n", b"    ")


def make_model(tmp_path: Path) -> Path:
    entries = tuple(
        cml.Entry(unit, 1, 0, (f"fit:{i}",)) for i, unit in enumerate(UNITS)
    )
    pack = tmp_path / "pack.bin"
    pack.write_bytes(cml.pack_bytes(cml.Pack(entries, cml.Config())))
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
        "rope": False,
    }
    model = cml.Trunk(len(UNITS) + 256, 16, 1, 4, 16)
    path = tmp_path / "model.pt"
    torch.save({"cfg": cfg, "state": model.state_dict()}, path)
    return path


def test_portfolio_picks_the_smaller_arm(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    blob, m = portfolio.encode(model, DATA)
    assert m["stream_bytes"] == min(m["struct_bytes"], m["gzip_bytes"]) + 10
    assert m["arm"] in ("struct", "gzip")
    got, mode = portfolio.decode(blob)
    assert got == DATA
    assert mode == m["arm"]


def test_portfolio_falls_back_to_gzip(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    data = os.urandom(256)
    blob, m = portfolio.encode(model, data)
    assert m["arm"] == "gzip"
    got, mode = portfolio.decode(blob)
    assert got == data
    assert mode == "gzip"
