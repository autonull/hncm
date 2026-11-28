"""Small exact products: patch guard, log deltas, and commit deltas."""

from __future__ import annotations

import gzip
import json
import random
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import codec
import memory


def run_patch(base: Path, diff: Path, expect: Path | None, strip: int = 0) -> int:
    """Apply a unified diff to `base`; refuse unless it equals `expect`."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out"
        p = subprocess.run(
            ["patch", "-s", f"-p{strip}", "-o", str(out), str(base), str(diff)],
            capture_output=True,
        )
        if p.returncode:
            raise SystemExit(f"patch: apply failed: {p.stderr.decode()[:300]}")
        got = out.read_bytes()
    if expect is not None and got != expect.read_bytes():
        raise SystemExit("patch: result is not byte-exact with --expect")
    print(f"patch: exact ({len(got):,} B)")
    return 0


def run_logdelta(directory: Path, out: Path, report: Path, data_out: Path) -> int:
    """Chain a directory of CI logs oldest-to-newest and verify every byte."""
    logs = sorted(directory.glob("*.log"))
    if not logs:
        raise SystemExit(f"logdelta: no *.log in {directory}")
    versions = [p.read_bytes() for p in logs]
    cfg = memory.ChainConfig()
    t0 = time.perf_counter()
    blob = memory.encode_chain(versions, "logs", [p.name for p in logs], cfg)
    header, back = memory.decode_chain(blob)
    if back != versions:
        raise SystemExit("logdelta: round-trip failed")
    raw = sum(len(v) for v in versions)
    gz = len(gzip.compress(b"".join(versions), 9))
    stored = gzip.compress(blob, 9)
    data = stored if len(stored) < len(blob) else blob
    ratio = raw / max(len(data), 1)
    gz_ratio = raw / max(gz, 1)
    memory.write_chain(out, data)
    stats = {
        "logs": [p.name for p in logs],
        "versions": len(versions),
        "raw_bytes": raw,
        "chain_bytes": len(data),
        "compressed": len(stored) < len(blob),
        "gzip_bytes": gz,
        "ratio": ratio,
        "gzip_ratio": gz_ratio,
        "vs_gzip": gz / max(len(data), 1),
        "exact": True,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    data_out.parent.mkdir(parents=True, exist_ok=True)
    data_out.write_text(json.dumps({"stats": stats, "header": header}, indent=1) + "\n")
    lines = [
        "# Log delta: exact CI log history",
        "",
        f"- {len(logs)} logs, {raw:,} B raw",
        f"- chain **{len(data):,} B = {ratio:.1f}x**; gzip {gz:,} B "
        f"({gz_ratio:.1f}x); the chain is **{gz / max(len(data), 1):.1f}x better**",
        f"- all versions decoded and every SHA-256 checked; "
        f"{stats['seconds']:.1f} s CPU",
        "",
        "| log | versions | raw B |",
        "|---|---:|---:|",
    ]
    for p, v in zip(logs, versions):
        lines.append(f"| `{p.name}` | 1 | {len(v):,} |")
    lines += ["", f"Chain written to `{out}`.", ""]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print(
        f"logdelta: {len(logs)} logs, {raw:,} B -> {len(data):,} B "
        f"({ratio:.1f}x, {gz / max(len(data), 1):.1f}x better than gzip), exact"
    )
    print(f"logdelta: {out}")
    print(f"logdelta: {report}")
    return 0


def _cat(repo: Path, sha: str, path: str) -> bytes:
    p = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", f"{sha}:{path}"],
        capture_output=True,
    )
    if p.returncode:
        raise SystemExit(f"repo-delta: {sha}:{path}: {p.stderr.decode()[:200]}")
    return p.stdout


DELTA_MAGIC = b"CMLD"


def _tree(repo: Path, rev: str) -> dict[str, str]:
    raw = memory._git(repo, ["ls-tree", "-r", "-z", "--full-tree", rev])
    rows = {}
    for item in raw.split(b"\0"):
        if not item:
            continue
        meta, _, path = item.partition(b"\t")
        kind = meta.split(b" ")[1]
        if kind == b"blob":
            rows[path.decode("utf-8", "surrogateescape")] = meta.split(b" ")[2].decode()
    return rows


def _blob(repo: Path, sha: str) -> bytes:
    return memory._git(repo, ["cat-file", "blob", sha])


def _delta(old: bytes, new: bytes, cfg: memory.ChainConfig) -> bytes:
    arm = memory._arm(cfg, len(old), len(new))
    tokens = codec.delta_parse(new, old, cfg.window, cfg.min_match, cfg.cap, cfg.depth)
    payload = arm.encode(new, old, tokens)
    if memory._arm(cfg, len(old), len(new)).decode(payload, len(new), old) != new:
        raise SystemExit("repo-delta: round-trip failed")
    return payload


def _tree_delta(repo: Path, before: str, after: str) -> tuple[bytes, dict, list[bytes]]:
    """One exact container for every blob that changed between two commits."""
    cfg = memory.ChainConfig()
    old_tree = _tree(repo, before)
    new_tree = _tree(repo, after)
    rows = []
    payloads = []
    raw = delta = 0
    for path in sorted(old_tree.keys() | new_tree.keys()):
        old_sha = old_tree.get(path)
        new_sha = new_tree.get(path)
        if old_sha == new_sha:
            continue
        old = _blob(repo, old_sha) if old_sha else b""
        new = _blob(repo, new_sha) if new_sha else b""
        payload = _delta(old, new, cfg)
        rows.append(
            {
                "path": path,
                "old": old_sha,
                "new": new_sha,
                "old_len": len(old),
                "new_len": len(new),
                "payload": len(payload),
            }
        )
        payloads.append(payload)
        raw += len(new)
        delta += len(payload)
    manifest = {"before": before, "after": after, "files": rows, "raw": raw}
    header = json.dumps(manifest, separators=(",", ":")).encode()
    blob = DELTA_MAGIC + struct.pack("<I", len(header)) + header + b"".join(payloads)
    return blob, manifest, payloads


def _split_delta(blob: bytes) -> tuple[dict, list[bytes]]:
    if blob[:4] != DELTA_MAGIC:
        raise SystemExit("repo-delta: bad container")
    size = struct.unpack_from("<I", blob, 4)[0]
    manifest = json.loads(blob[8 : 8 + size])
    pos = 8 + size
    payloads = []
    for row in manifest["files"]:
        n = row["payload"]
        payloads.append(blob[pos : pos + n])
        pos += n
    return manifest, payloads


def _verify_tree(repo: Path, manifest: dict, payloads: list[bytes]) -> bool:
    """Apply the container to the old tree and check every new blob SHA."""
    cfg = memory.ChainConfig()
    want = _tree(repo, manifest["after"])
    for row, payload in zip(manifest["files"], payloads):
        old = _blob(repo, row["old"]) if row["old"] else b""
        back = memory._arm(cfg, row["old_len"], row["new_len"]).decode(
            payload, row["new_len"], old
        )
        if row["new"]:
            if want.get(row["path"]) != row["new"]:
                return False
            if back != _blob(repo, row["new"]):
                return False
        elif row["path"] in want:
            return False
    return True


def _pairs(repo: Path) -> list[tuple[str, str]]:
    lines = memory._git(repo, ["rev-list", "--all", "--parents"]).decode().splitlines()
    out = []
    for line in lines:
        parts = line.split()
        out.extend((parent, parts[0]) for parent in parts[1:])
    return out


def run_repo_delta(
    repo: Path,
    path: str | None,
    before: str | None,
    after: str | None,
    out: Path | None,
    sample: int = 0,
    seed: int = 0,
) -> int:
    """Exact delta for one path, one commit pair, or a sampled campaign."""
    t0 = time.perf_counter()
    cfg = memory.ChainConfig()
    if sample:
        pairs = _pairs(repo)
        if not pairs:
            raise SystemExit("repo-delta: no commit pairs")
        rng = random.Random(seed)
        chosen = rng.sample(pairs, min(sample, len(pairs)))
        rows = []
        files = raw = delta = 0
        for index, (old_rev, new_rev) in enumerate(chosen, 1):
            blob, manifest, payloads = _tree_delta(repo, old_rev, new_rev)
            if not _verify_tree(repo, manifest, payloads):
                raise SystemExit(
                    f"repo-delta: verify failed {old_rev[:8]}..{new_rev[:8]}"
                )
            rows.append(
                {
                    "before": old_rev,
                    "after": new_rev,
                    "files": len(manifest["files"]),
                    "raw": manifest["raw"],
                    "delta": len(blob),
                    "exact": True,
                }
            )
            files += len(manifest["files"])
            raw += manifest["raw"]
            delta += len(blob)
            print(
                f"repo-delta: {index}/{len(chosen)} "
                f"{old_rev[:8]}..{new_rev[:8]}: {len(manifest['files'])} files",
                flush=True,
            )
        ratio = raw / max(delta, 1)
        report = memory.REPORTS / "REPO-DELTA.md"
        lines = [
            "# Repo delta: multi-file commit patches",
            "",
            f"- repo `{repo}`; {len(chosen)} sampled parent pairs, seed {seed}",
            f"- {files:,} changed files; {raw:,} B raw -> {delta:,} B delta "
            f"= **{ratio:.1f}x**",
            f"- verified exact on {len(chosen)}/{len(chosen)} pairs "
            f"({time.perf_counter() - t0:.1f} s CPU)",
            "",
            "| before | after | files | raw B | delta B |",
            "|---|---|---:|---:|---:|",
        ]
        for row in rows[:20]:
            lines.append(
                f"| `{row['before'][:8]}` | `{row['after'][:8]}` | "
                f"{row['files']} | {row['raw']:,} | {row['delta']:,} |"
            )
        if len(rows) > 20:
            lines.append(f"| ... | | | | {len(rows) - 20} more |")
        lines += ["", f"Took {time.perf_counter() - t0:.1f} s CPU.", ""]
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("\n".join(lines))
        (memory.REPORTS / "repo-delta.json").write_text(
            json.dumps(
                {
                    "repo": str(repo),
                    "pairs": len(chosen),
                    "files": files,
                    "raw_bytes": raw,
                    "delta_bytes": delta,
                    "ratio": ratio,
                    "exact": True,
                    "seed": seed,
                    "rows": rows,
                },
                indent=1,
            )
            + "\n"
        )
        print("\n".join(lines))
        return 0
    if path:
        if not (before and after and out):
            raise SystemExit("repo-delta: one path needs --before, --after, --out")
        old = _cat(repo, before, path)
        new = _cat(repo, after, path)
        payload = _delta(old, new, cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
        ratio = len(new) / max(len(payload), 1)
        print(
            f"repo-delta: {path} {before[:8]}..{after[:8]}: "
            f"{len(new):,} B -> {len(payload):,} B ({ratio:.1f}x), exact"
        )
        print(f"repo-delta: {out}")
        return 0
    if not (before and after and out):
        raise SystemExit("repo-delta: pass --path or --sample, with commits")
    blob, manifest, payloads = _tree_delta(repo, before, after)
    if not _verify_tree(repo, manifest, payloads):
        raise SystemExit("repo-delta: verify failed")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    out.with_name(out.name + ".json").write_text(json.dumps(manifest, indent=1) + "\n")
    ratio = manifest["raw"] / max(len(blob), 1)
    print(
        f"repo-delta: {before[:8]}..{after[:8]}: {len(manifest['files'])} files, "
        f"{manifest['raw']:,} B -> {len(blob):,} B ({ratio:.1f}x), exact"
    )
    print(f"repo-delta: {out} (+ .json manifest)")
    return 0
