import json
from pathlib import Path

import mcp_server
import memory
import tpack


def test_mcp_tools(tmp_path: Path) -> None:
    versions = [b"a\nneedle\n", b"a\nneedle\nb\n"]
    blob = memory.encode_chain(versions, "x.py", ["c0", "c1"], memory.ChainConfig())
    (tmp_path / "x.py.cmlh").write_bytes(blob)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "stats": {"exact": True},
                "files": [{"path": "x.py", "file": "x.py.cmlh"}],
            }
        )
    )
    index = mcp_server.Index(tmp_path)
    init = mcp_server.handle(index, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "repo-memory"
    tools = mcp_server.handle(
        index, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    )
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"repo_search", "repo_read", "repo_versions", "repo_diff"} <= names
    search = mcp_server.handle(
        index,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "repo_search", "arguments": {"query": "needle"}},
        },
    )
    assert "x.py:2" in search["result"]["content"][0]["text"]
    read = mcp_server.handle(
        index,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "repo_read", "arguments": {"path": "x.py"}},
        },
    )
    assert read["result"]["content"][0]["text"] == versions[-1].decode()


def test_mcp_resources(tmp_path: Path) -> None:
    versions = [b"a\nneedle\n", b"a\nneedle\nb\n"]
    blob = memory.encode_chain(versions, "x.py", ["c0", "c1"], memory.ChainConfig())
    (tmp_path / "x.py.cmlh").write_bytes(blob)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "stats": {"exact": True},
                "files": [{"path": "x.py", "file": "x.py.cmlh", "versions": 2}],
            }
        )
    )
    index = mcp_server.Index(tmp_path)
    init = mcp_server.handle(index, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert "resources" in init["result"]["capabilities"]

    listed = mcp_server.handle(
        index, {"jsonrpc": "2.0", "id": 2, "method": "resources/list"}
    )
    assert listed["result"]["resources"][0]["uri"] == "repo://x.py"

    latest = mcp_server.handle(
        index,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "repo://x.py"},
        },
    )
    assert latest["result"]["contents"][0]["text"] == versions[-1].decode()

    first = mcp_server.handle(
        index,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": {"uri": "repo://x.py@0"},
        },
    )
    assert first["result"]["contents"][0]["text"] == versions[0].decode()

    templates = mcp_server.handle(
        index, {"jsonrpc": "2.0", "id": 5, "method": "resources/templates/list"}
    )
    assert templates["result"]["resourceTemplates"][0]["uriTemplate"] == (
        "repo://{path}@{version}"
    )
    bad = mcp_server.handle(
        index,
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "resources/read",
            "params": {"uri": "repo://x.py@9"},
        },
    )
    assert bad["error"]["code"] == -32602


def test_mcp_pack_resources(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def alpha(x):\n    return x\n")
    pack = tpack.build(tmp_path, min_fill=4, min_count=1, max_n=8)
    path = tmp_path / "repo.tpack"
    tpack.save(pack, path)
    packs = mcp_server.Packs([path])

    listed = mcp_server.handle(
        None, {"jsonrpc": "2.0", "id": 1, "method": "resources/list"}, packs=packs
    )
    uris = {r["uri"] for r in listed["result"]["resources"]}
    assert uris == {"template://", "template://repo.tpack"}

    tools = mcp_server.handle(
        None, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, packs=packs
    )
    names = {t["name"] for t in tools["result"]["tools"]}
    assert len(mcp_server.TOOLS) == 5
    assert names == {t["name"] for t in mcp_server.TOOLS} | {
        "pack_search",
        "concept_roundtrip",
    }

    read = mcp_server.handle(
        None,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "template://repo.tpack"},
        },
        packs=packs,
    )
    text = read["result"]["contents"][0]["text"]
    assert json.loads(text)["templates"]

    sha = tpack.digest(path)
    pinned = mcp_server.handle(
        None,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": {"uri": f"template://repo.tpack@{sha}"},
        },
        packs=packs,
    )
    assert pinned["result"]["contents"][0]["text"] == text

    bad = mcp_server.handle(
        None,
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "template://repo.tpack@" + "0" * 64},
        },
        packs=packs,
    )
    assert bad["error"]["code"] == -32602

    search = mcp_server.handle(
        None,
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "pack_search",
                "arguments": {"pack": "repo.tpack", "query": "def"},
            },
        },
        packs=packs,
    )
    assert "template" in search["result"]["content"][0]["text"]


def test_mcp_concept_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    data = b"def alpha(x):\n    return x + 1\n"
    (src / "a.py").write_bytes(data)
    pack_path = tmp_path / "repo.tpack"
    tpack.save(tpack.build(src, min_fill=4, min_count=1, max_n=8), pack_path)
    idx = tmp_path / "idx"
    idx.mkdir()
    blob = memory.encode_chain([data], "a.py", ["c0"], memory.ChainConfig())
    (idx / "a.py.cmlh").write_bytes(blob)
    (idx / "manifest.json").write_text(
        json.dumps(
            {
                "stats": {"exact": True},
                "files": [{"path": "a.py", "file": "a.py.cmlh"}],
            }
        )
    )
    out = mcp_server.handle(
        mcp_server.Index(idx),
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "concept_roundtrip",
                "arguments": {"pack": "repo.tpack", "path": "a.py"},
            },
        },
        packs=mcp_server.Packs([pack_path]),
    )
    row = json.loads(out["result"]["content"][0]["text"])
    assert row["exact"] is True
    assert row["bytes"] == len(data)
    assert row["frame"] > 0


def test_mcp_global_ranges(tmp_path: Path) -> None:
    versions = [b"a\n", b"b\n", b"c\n"]
    blob = memory.encode_chain(versions, "repo", [], memory.ChainConfig())
    (tmp_path / "repo.cmlh").write_bytes(blob)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "stats": {"exact": True, "global": True},
                "files": [
                    {
                        "path": "a.py",
                        "file": "repo.cmlh",
                        "ranges": [[0, 1]],
                        "versions": 1,
                    },
                    {
                        "path": "b.py",
                        "file": "repo.cmlh",
                        "ranges": [[1, 2], [2, 3]],
                        "versions": 2,
                    },
                ],
            }
        )
    )
    index = mcp_server.Index(tmp_path)
    header, got = index.versions("b.py")
    assert got == versions[1:]
    assert header["sizes"] == [2, 2]
    assert index.latest("b.py") == b"c\n"


def test_mcp_pointer_provenance(tmp_path: Path) -> None:
    import pytest

    if not __import__("torch").cuda.is_available():
        pytest.skip("byte codec uses cuda")
    import codec
    import pointer

    data = b"def f(x):\n    return x + 1\n" * 8
    full = codec.build_lexicon(data * 4, size=8, min_count=2, cap=4)
    lex = codec.Lexicon(full.units[:8])
    cfg = pointer.PointerConfig(
        d=32, layers=1, heads=4, seq=32, active=8, steps=2, batch=2
    )
    model, losses = pointer.train_pointer(pointer.elements(data, lex), lex.units, cfg)
    run = tmp_path / "tiny-run"
    pointer.save_model(run / "model.pt", model, cfg, losses)
    (run / "lexicon.bin").write_bytes(lex.blob())
    (run / "metrics.json").write_text("{}")
    idx = tmp_path / "idx"
    idx.mkdir()
    blob = memory.encode_chain([data], "a.py", ["c0"], memory.ChainConfig())
    (idx / "a.py.cmlh").write_bytes(blob)
    (idx / "manifest.json").write_text(
        json.dumps(
            {
                "stats": {"exact": True},
                "files": [{"path": "a.py", "file": "a.py.cmlh"}],
            }
        )
    )
    index = mcp_server.Index(idx)
    runs = mcp_server.Runs([run])
    listed = mcp_server.handle(
        index, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, runs=runs
    )
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"pointer_roundtrip", "pointer_provenance"} <= names
    out = mcp_server.handle(
        index,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pointer_provenance",
                "arguments": {"run": "tiny-run", "path": "a.py", "limit": 3},
            },
        },
        runs=runs,
    )
    row = json.loads(out["result"]["content"][0]["text"])
    assert row["exact"] is True and row["bytes"] == len(data)
    assert row["tags"] and len(row["tags"]) <= 3
    assert all(t[2].startswith("copy@") or t[2] == "~neural" for t in row["tags"])
    out = mcp_server.handle(
        index,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "pointer_complete",
                "arguments": {"run": "tiny-run", "prompt": "def f(x):"},
            },
        },
        runs=runs,
    )
    row = json.loads(out["result"]["content"][0]["text"])
    assert row["run"] == "tiny-run" and isinstance(row["ok"], bool)
    assert all(t[2].startswith("copy@") or t[2] == "~neural" for t in row["tags"])
    if row["ok"]:
        __import__("ast").parse(row["text"])
