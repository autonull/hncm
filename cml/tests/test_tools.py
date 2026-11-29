import difflib
import subprocess
from pathlib import Path

import pytest

import memory
import tools


def ud(a: str, b: str, name: str) -> str:
    return (
        "\n".join(
            difflib.unified_diff(
                a.splitlines(),
                b.splitlines(),
                fromfile=name,
                tofile=name,
                lineterm="",
            )
        )
        + "\n"
    )


def test_patch_guard_exact_and_reject(tmp_path: Path) -> None:
    base = tmp_path / "old.py"
    new = tmp_path / "new.py"
    base.write_text("alpha\nbeta\n")
    new.write_text("alpha\nBETA\ngamma\n")
    diff = tmp_path / "p.diff"
    diff.write_text(
        "\n".join(
            difflib.unified_diff(
                base.read_text().splitlines(),
                new.read_text().splitlines(),
                fromfile=str(base),
                tofile=str(new),
                lineterm="",
            )
        )
        + "\n"
    )
    assert tools.run_patch(base, diff, new, 0) == 0
    with pytest.raises(SystemExit):
        tools.run_patch(base, diff, base, 0)


def test_patch_guard_breadth(tmp_path: Path) -> None:
    base = tmp_path / "a.py"
    base.write_text("alpha\nbeta\n")
    new = tmp_path / "new.py"
    new.write_text("alpha\nBETA\ngamma\n")
    empty = tmp_path / "empty.diff"
    empty.write_text("")
    assert tools.run_patch(base, empty, base, 0) == 0
    bad = tmp_path / "bad.diff"
    bad.write_text("not a diff\n")
    with pytest.raises(SystemExit):
        tools.run_patch(base, bad, base, 0)
    other = ud("alpha\nbeta\n", "alpha\nBETA\n", "a.py") + ud(
        "gamma\n", "GAMMA\n", "b.py"
    )
    multi = tmp_path / "multi.diff"
    multi.write_text(other)
    with pytest.raises(SystemExit):
        tools.run_patch(base, multi, new, 0)
    old = "\n".join(f"line{i}" for i in range(20)) + "\n"
    changed = old.replace("line1\n", "LINE1\n").replace("line18\n", "LINE18\n")
    lines = list(
        difflib.unified_diff(
            old.splitlines(),
            changed.splitlines(),
            fromfile="a.py",
            tofile="a.py",
            lineterm="",
        )
    )
    head = lines[:2]
    hunks: list[list[str]] = []
    for line in lines[2:]:
        if line.startswith("@@"):
            hunks.append([line])
        else:
            hunks[-1].append(line)
    reordered = tmp_path / "reordered.diff"
    reordered.write_text("\n".join(head + hunks[1] + hunks[0]) + "\n")
    backing = tmp_path / "old.py"
    backing.write_text(old)
    wanted = tmp_path / "wanted.py"
    wanted.write_text(changed)
    try:
        assert tools.run_patch(backing, reordered, wanted, 0) == 0
    except SystemExit:
        pass


def test_logdelta_roundtrip(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    versions = [f"run {i}\ncommon line\n".encode() * 20 for i in range(3)]
    for i, v in enumerate(versions):
        (logs / f"run{i}.log").write_bytes(v)
    out = tmp_path / "logs.cmlh"
    assert tools.run_logdelta(logs, out, tmp_path / "r.md", tmp_path / "j.json") == 0
    header, back = memory.load_chain(out)
    assert back == versions


def _git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return p.stdout.decode().strip()


def test_tree_delta_roundtrip(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "a@b")
    _git(repo, "config", "user.name", "a")
    (repo / "a.py").write_text("alpha\nbeta\n" * 10)
    (repo / "b.txt").write_text("gone\n" * 10)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "a")
    before = _git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("alpha\nBETA\n" * 12)
    (repo / "b.txt").unlink()
    (repo / "c.py").write_text("new\n" * 5)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "b")
    after = _git(repo, "rev-parse", "HEAD")

    blob, manifest, payloads = tools._tree_delta(repo, before, after)
    assert tools._verify_tree(repo, manifest, payloads)
    assert {row["path"] for row in manifest["files"]} == {"a.py", "b.txt", "c.py"}
    parsed, decoded = tools._split_delta(blob)
    assert parsed == manifest
    assert decoded == payloads
