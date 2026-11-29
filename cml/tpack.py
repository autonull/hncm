"""Template Pack: exact code structure as an inspectable, searchable artifact.

A pack stores template keys (fixed bytes and typed holes), their counts,
provenance, and the fill values seen in a repo.  It is not a compression
artifact; it is a structural memory for audit, search, and install.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cml
import fillcopy
import templates

TEXT = {".py", ".md", ".toml", ".json", ".txt", ".cfg", ".ini", ".yaml", ".yml"}
SKIP = {
    "runs",
    "reports",
    "__pycache__",
    ".git",
    ".venv",
    ".pytest_cache",
    "node_modules",
}


def _files(root: Path, max_bytes: int) -> list[Path]:
    out: list[Path] = []
    total = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT:
            continue
        if any(part in SKIP or part.startswith(".") for part in path.parts):
            continue
        size = path.stat().st_size
        if total + size > max_bytes:
            break
        out.append(path)
        total += size
    return out


def _enc(key: tuple[bytes, ...]) -> list[dict[str, str]]:
    return [
        {"f": base64.b64encode(e[1:]).decode("ascii")}
        if e.startswith(b"F")
        else {"h": e[1:].decode("ascii")}
        for e in key
    ]


def _dec(e: dict[str, str]) -> bytes:
    if "f" in e:
        return base64.b64decode(e["f"])
    return b"H" + e["h"].encode("ascii")


def build(
    root: Path,
    min_fill: int = 8,
    min_count: int = 3,
    max_n: int = 6,
    max_bytes: int = 2_000_000,
) -> dict:
    files = _files(root, max_bytes)
    if not files:
        raise SystemExit(f"tpack: no text files under {root}")
    raws = {rel: (root / rel).read_bytes() for rel in files}
    train = b"\n".join(raws.values())
    lib = fillcopy.induce(train, min_fill, min_count, max_n)
    counts: Counter[tuple[bytes, ...]] = Counter()
    prov: dict[tuple[bytes, ...], set[str]] = defaultdict(set)
    fills: Counter[bytes] = Counter()
    for rel, raw in raws.items():
        name = str(rel)
        for event in fillcopy.parse(raw, lib, min_fill, max_n):
            if not isinstance(event, templates.Hit):
                continue
            counts[event.key] += 1
            prov[event.key].add(name)
            fills.update(event.fills)
    order = sorted(counts, key=lambda key: (-counts[key], key))
    return {
        "root": str(root),
        "files": len(files),
        "bytes": len(train),
        "templates": [
            {
                "key": _enc(key),
                "count": counts[key],
                "files": sorted(prov[key])[:8],
            }
            for key in order
        ],
        "fills": [
            {"value": value.decode("latin-1"), "count": count}
            for value, count in fills.most_common(20_000)
        ],
    }


def _show(key: list[dict[str, str]]) -> str:
    out = []
    for element in key:
        if "f" in element:
            out.append(_dec(element).decode("utf-8", "replace"))
        else:
            out.append(f"<{element['h']}>")
    return "".join(out)


def _score(row: dict) -> int:
    fixed = b"".join(_dec(e) for e in row["key"] if "f" in e)
    return row["count"] * len(fixed.strip())


def save(pack: dict, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, separators=(",", ":")) + "\n")
    return out.stat().st_size


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lib_from_pack(pack: dict) -> dict[tuple[bytes, ...], int]:
    def key(row: dict) -> tuple[bytes, ...]:
        return tuple(b"F" + _dec(e) if "f" in e else _dec(e) for e in row["key"])

    return {key(row): row["count"] for row in pack["templates"]}


def fills_from_pack(pack: dict) -> set[bytes]:
    return {row["value"].encode("latin-1") for row in pack["fills"]}


def _key_id(row: dict) -> str:
    return json.dumps(row["key"], sort_keys=True, separators=(",", ":"))


def diff(a: dict, b: dict) -> dict:
    """Exact set diff: template keys and fill values, with count changes."""
    before = {_key_id(row): row for row in a["templates"]}
    after = {_key_id(row): row for row in b["templates"]}
    fills_before = {row["value"]: row for row in a["fills"]}
    fills_after = {row["value"]: row for row in b["fills"]}
    return {
        "added": [after[i] for i in after.keys() - before.keys()],
        "removed": [before[i] for i in before.keys() - after.keys()],
        "changed": [
            {"before": before[i], "after": after[i]}
            for i in before.keys() & after.keys()
            if (before[i]["count"], before[i]["files"])
            != (after[i]["count"], after[i]["files"])
        ],
        "fills_added": [fills_after[v] for v in fills_after.keys() - fills_before],
        "fills_removed": [fills_before[v] for v in fills_before.keys() - fills_after],
        "fills_changed": [
            {"before": fills_before[v], "after": fills_after[v]}
            for v in fills_before.keys() & fills_after.keys()
            if fills_before[v]["count"] != fills_after[v]["count"]
        ],
    }


def search(pack: dict, query: bytes, limit: int = 20) -> list[dict]:
    hits = []
    for row in pack["templates"]:
        fixed = b"".join(_dec(e) for e in row["key"] if "f" in e)
        if query in fixed:
            hits.append(
                {
                    "kind": "template",
                    "text": fixed[:160].decode("utf-8", "replace"),
                    "count": row["count"],
                    "files": row["files"],
                }
            )
        if len(hits) >= limit:
            break
    for row in pack["fills"]:
        value = row["value"].encode("latin-1")
        if query in value:
            hits.append(
                {
                    "kind": "fill",
                    "text": value[:160].decode("utf-8", "replace"),
                    "count": row["count"],
                    "files": [],
                }
            )
        if len(hits) >= limit:
            break
    return hits[:limit]


def run_diff(a_path: Path, b_path: Path) -> int:
    a = load(a_path)
    b = load(b_path)
    d = diff(a, b)
    lines = [
        "# Template Pack diff",
        "",
        f"- A `{a_path}`: {len(a['templates']):,} templates, "
        f"{len(a['fills']):,} fills, sha256 `{digest(a_path)[:16]}`",
        f"- B `{b_path}`: {len(b['templates']):,} templates, "
        f"{len(b['fills']):,} fills, sha256 `{digest(b_path)[:16]}`",
        "",
        "| kind | added | removed | changed |",
        "|---|---:|---:|---:|",
        f"| template | {len(d['added'])} | {len(d['removed'])} | {len(d['changed'])} |",
        f"| fill | {len(d['fills_added'])} | {len(d['fills_removed'])} | "
        f"{len(d['fills_changed'])} |",
        "",
    ]
    for title, rows, render in [
        ("Added templates", d["added"], lambda r: _show(r["key"])),
        ("Removed templates", d["removed"], lambda r: _show(r["key"])),
        (
            "Changed templates",
            d["changed"],
            lambda r: (
                f"{_show(r['after']['key'])} "
                f"({r['before']['count']} -> {r['after']['count']})"
            ),
        ),
        ("Added fills", d["fills_added"], lambda r: r["value"]),
        ("Removed fills", d["fills_removed"], lambda r: r["value"]),
        (
            "Changed fills",
            d["fills_changed"],
            lambda r: (
                f"{r['after']['value']} "
                f"({r['before']['count']} -> {r['after']['count']})"
            ),
        ),
    ]:
        lines += [f"## {title}", ""]
        if not rows:
            lines += ["- none", ""]
            continue
        for row in rows[:20]:
            text = render(row).replace("\n", "\\n")[:120]
            lines.append(f"- `{text}`")
        if len(rows) > 20:
            lines.append(f"- ... {len(rows) - 20} more")
        lines.append("")
    text = "\n".join(lines)
    cml.write_text(cml.REPORTS / "TPACK-DIFF.md", text)
    cml.write_json(
        cml.REPORTS / "tpack-diff.json",
        {
            "a": str(a_path),
            "b": str(b_path),
            "a_sha256": digest(a_path),
            "b_sha256": digest(b_path),
            "summary": {
                "templates": {
                    "added": len(d["added"]),
                    "removed": len(d["removed"]),
                    "changed": len(d["changed"]),
                },
                "fills": {
                    "added": len(d["fills_added"]),
                    "removed": len(d["fills_removed"]),
                    "changed": len(d["fills_changed"]),
                },
            },
            "diff": d,
        },
    )
    print(text)
    return 0


def run_score(pack_path: Path, repo: Path, max_bytes: int = 2_000_000) -> int:
    import codebench

    pack = load(pack_path)
    lib = lib_from_pack(pack)
    fills = fills_from_pack(pack)
    files = [
        path
        for path in sorted(repo.rglob("*.py"))
        if ".venv" not in path.parts and "__pycache__" not in path.parts
    ]
    if len(files) < 6:
        raise SystemExit(f"tpack score: need at least 6 .py files under {repo}")

    def crc(path: Path) -> int:
        return zlib.crc32(str(path.relative_to(repo)).encode())

    a_files = [p for p in files if crc(p) % 2 == 0]
    b_files = [p for p in files if crc(p) % 2 == 1]
    b_test = b_files[::3] or b_files[-1:]
    b_train = [p for p in b_files if p not in b_test]
    a_train: list[Path] = []
    total = 0
    for path in a_files:
        total += path.stat().st_size
        if total > max_bytes:
            break
        a_train.append(path)
    a_data = b"\n".join(p.read_bytes() for p in a_train)
    b_train_data = b"\n".join(p.read_bytes() for p in b_train)
    test_data = b"\n".join(p.read_bytes() for p in b_test)

    import bytecodec

    model = bytecodec.load_model(cml.RUNS / codebench.TRUNK / "model.pt")
    costs = bytecodec.literal_bits(bytecodec.FastByteCodec(model), test_data)
    own_lib = fillcopy.induce(b_train_data, 8, 3, 6)
    arms = {
        "empty": codebench.measure(b_train, b_test, repo, lib={}, costs=costs),
        "own": codebench.measure(b_train, b_test, repo, lib=own_lib, costs=costs),
        "install": codebench.measure(
            b_train,
            b_test,
            repo,
            lib=lib,
            pack_fills=fills,
            costs=costs,
        ),
    }
    gain = arms["empty"]["literal_bpb"] - arms["install"]["literal_bpb"]
    own_gain = arms["empty"]["literal_bpb"] - arms["own"]["literal_bpb"]
    net = arms["empty"]["pack_bpb"] - arms["install"]["pack_bpb"]
    lines = [
        "# Pack install transfer",
        "",
        f"- installed pack `{pack_path}` (sha256 `{digest(pack_path)[:16]}`): "
        f"{len(lib):,} templates, {len(fills):,} fills",
        f"- repo `{repo}`: A {len(a_train)} files/{len(a_data):,} B (pack source); "
        f"B train {len(b_train)} files/{len(b_train_data):,} B, "
        f"B test {len(b_test)} files/{len(test_data):,} B",
        "- scores: frozen trunk literal bits; the pack table is not charged.",
        "",
        "| arm | coverage | exact lines | literal share | literal bpb | "
        "decisions/B | net bpb |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("empty", "own", "install"):
        row = arms[name]
        lines.append(
            f"| {name} | {row['coverage']:.3f} | {row['exact_lines']:.3f} | "
            f"{row['literal_share']:.3f} | {row['literal_bpb']:.3f} | "
            f"{row['decisions_per_byte']:.3f} | {row['pack_bpb']:.3f} |"
        )
    lines += [
        "",
        f"- install literal gain vs empty: **{gain:+.3f} bpb** "
        f"(gate >= 0.15: {'pass' if gain >= 0.15 else 'miss'})",
        f"- B's own pack literal gain: {own_gain:+.3f} bpb",
        f"- install vs B's own pack: {gain - own_gain:+.3f} bpb",
        f"- net bpb after flat fill costs: {net:+.3f} bpb (negative for short fills)",
        "",
    ]
    text = "\n".join(lines)
    cross = Path(pack["root"]).resolve() != repo.resolve()
    stem = "TPACK-SCORE-CROSS" if cross else "TPACK-SCORE"
    cml.write_text(cml.REPORTS / f"{stem}.md", text)
    cml.write_json(
        cml.REPORTS / f"{stem.lower()}.json",
        {
            "pack": str(pack_path),
            "pack_sha256": digest(pack_path),
            "pack_root": pack["root"],
            "repo": str(repo),
            "cross": cross,
            "a_files": len(a_train),
            "a_bytes": len(a_data),
            "b_train_files": len(b_train),
            "b_test_files": len(b_test),
            "test_bytes": len(test_data),
            "arms": arms,
            "gain_vs_empty": gain,
            "own_gain": own_gain,
            "gain_vs_own": gain - own_gain,
            "net_bpb": net,
        },
    )
    print(text)
    return 0


def memory_bytes(path: Path) -> bytes:
    """Raw memory for fill pointers: a file, or every text file under a root."""
    if path.is_dir():
        files = _files(path, 1 << 40)
        return b"\n".join((path / rel).read_bytes() for rel in files)
    return path.read_bytes()


def _order(lib: dict[tuple[bytes, ...], int]) -> list[tuple[bytes, ...]]:
    return sorted(lib, key=lambda key: (-lib[key], key))


def order(pack: dict) -> list[tuple[bytes, ...]]:
    return _order(lib_from_pack(pack))


def run_fit(
    repo: Path,
    out: Path,
    min_fill: int = 8,
    min_count: int = 3,
    max_n: int = 6,
    max_bytes: int = 2_000_000,
) -> int:
    pack = build(repo, min_fill, min_count, max_n, max_bytes)
    size = save(pack, out)
    print(
        f"concept-codec: fit {pack['files']} files/{pack['bytes']:,} B -> "
        f"{len(pack['templates']):,} templates, {size:,} B pack",
        flush=True,
    )
    return 0


MAGIC = b"CMLC"


def pack_container(
    blob: bytes,
    data: bytes,
    pack_path: Path,
    min_fill: int,
    max_n: int,
) -> bytes:
    """A self-describing frame: magic, header, then the fill-copy blob."""
    header = json.dumps(
        {
            "version": 1,
            "length": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "pack_sha": digest(pack_path),
            "min_fill": min_fill,
            "max_n": max_n,
        },
        separators=(",", ":"),
    ).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + blob


def unpack_container(box: bytes) -> tuple[dict, bytes]:
    if box[:4] != MAGIC:
        raise SystemExit("concept-codec: bad magic")
    size = struct.unpack_from("<I", box, 4)[0]
    return json.loads(box[8 : 8 + size]), box[8 + size :]


def _decode(blob: bytes, order: list[tuple[bytes, ...]], memory: bytes) -> bytes:
    try:
        return fillcopy.decode(blob, order, memory)
    except Exception as exc:
        raise SystemExit(f"concept-codec: corrupt frame: {exc}") from exc


def run_codec(
    op: str,
    pack_path: Path,
    memory_path: Path | None = None,
    input_path: Path | None = None,
    out_path: Path | None = None,
    min_fill: int = 8,
    max_n: int = 6,
) -> int:
    """Encode, decode, or score one file with an installed concept pack."""
    pack = load(pack_path)
    lib = lib_from_pack(pack)
    order = _order(lib)
    memory = memory_bytes(memory_path) if memory_path else b""
    if input_path is None or (op != "score" and out_path is None):
        raise SystemExit("concept-codec: encode/decode need --in and --out")
    if op in ("encode", "score"):
        data = input_path.read_bytes()
        blob, stats = fillcopy.encode(data, lib, memory, min_fill, max_n)
        box = pack_container(blob, data, pack_path, min_fill, max_n)
        if op == "encode":
            out_path.write_bytes(box)
            print(
                f"concept-codec: {len(data):,} B -> {len(box):,} B "
                f"({len(box) / max(len(data), 1):.3f} B/B), "
                f"{stats.decisions / max(len(data), 1):.3f} decisions/B",
                flush=True,
            )
            return 0
        header, raw = unpack_container(box)
        back = _decode(raw, order, memory)
        if (
            len(back) != header["length"]
            or hashlib.sha256(back).hexdigest() != header["sha256"]
        ):
            raise SystemExit("concept-codec: digest mismatch")
        n = max(len(data), 1)
        lines = [
            "# Concept codec: exact templates, fills, and memory",
            "",
            f"- pack `{pack_path}`: {len(lib):,} templates; memory {len(memory):,} B",
            f"- file `{input_path}`: {n:,} B; frame {len(box):,} B "
            f"({len(box) / n:.3f} B/B)",
            f"- fixed {stats.fixed_bytes / n:.3f}, fill "
            f"{stats.fill_bytes / n:.3f}, literal "
            f"{stats.literal_bytes / n:.3f}",
            f"- fill pointers: local {stats.local_bytes / n:.3f}, pack "
            f"{stats.pack_bytes / n:.3f}, literal "
            f"{stats.literal_fill_bytes / n:.3f}",
            f"- {stats.decisions / n:.3f} decisions/B; "
            f"{n / max(stats.decisions, 1):.2f} B/decision",
            f"- round-trip {'OK' if stats.roundtrip else 'FAIL'}; "
            f"digest OK; table {stats.table_bytes:,} B",
            "",
            "## Read",
            "",
            "- every fixed byte is a template emission; every fill is an "
            "exact local or memory pointer, or a literal run.",
            "- the frame carries the length, the SHA-256, and the pack "
            "SHA; a tampered or mis-installed frame is refused.",
            f"- the table is charged once ({stats.table_bytes:,} B); on a "
            "small file it dominates. This is an exact structural product, "
            "not a ratio win below the break-even.",
            "",
            f"Took {stats.seconds} s CPU.",
            "",
        ]
        text = "\n".join(lines)
        cml.write_text(cml.REPORTS / "CONCEPT-CODEC.md", text)
        cml.write_json(
            cml.REPORTS / "concept-codec.json",
            {
                "pack": str(pack_path),
                "memory": len(memory),
                "frame": len(box),
                "header": header,
                "stats": stats.as_dict(),
            },
        )
        print(text)
        return 0
    box = input_path.read_bytes()
    header, blob = unpack_container(box)
    back = _decode(blob, order, memory)
    if (
        len(back) != header["length"]
        or hashlib.sha256(back).hexdigest() != header["sha256"]
    ):
        raise SystemExit("concept-codec: digest mismatch")
    out_path.write_bytes(back)
    print(f"concept-codec: {len(box):,} B -> {len(back):,} B", flush=True)
    return 0


def run(
    repo: Path,
    out: Path,
    search_text: str = "",
    min_fill: int = 8,
    min_count: int = 3,
    max_n: int = 6,
    max_bytes: int = 2_000_000,
    diff_paths: tuple[Path, Path] | None = None,
    score_pack: Path | None = None,
) -> int:
    if diff_paths is not None:
        return run_diff(*diff_paths)
    if score_pack is not None:
        return run_score(score_pack, repo, max_bytes)
    pack = build(repo, min_fill, min_count, max_n, max_bytes)
    size = save(pack, out)
    hits = search(pack, search_text.encode(), 20) if search_text else []
    top = sorted(pack["templates"], key=_score, reverse=True)[:20]
    lines = [
        "# Template Pack",
        "",
        f"- root `{pack['root']}`: {pack['files']:,} files, {pack['bytes']:,} B",
        f"- templates {len(pack['templates']):,}; fills {len(pack['fills']):,}; "
        f"pack {size:,} B",
        f"- min fill {min_fill} B, min count {min_count}, max n {max_n}, "
        f"budget {max_bytes:,} B",
        "",
        "| count | fixed text | files |",
        "|---:|---|---|",
        *[
            f"| {row['count']} | `{_show(row['key'])[:100]}` | "
            f"{', '.join(row['files'][:3])} |"
            for row in top
        ],
        "",
    ]
    if search_text:
        lines += ["## Search", ""]
        for hit in hits:
            lines.append(
                f"- **{hit['kind']}** {hit['text']!r} x{hit['count']} "
                f"{', '.join(hit['files'][:3])}"
            )
        lines += [""]
    text = "\n".join(lines)
    cml.write_text(cml.REPORTS / "TPACK.md", text)
    cml.write_json(cml.REPORTS / "tpack.json", {"pack": str(out), "size": size})
    print(text)
    return 0
