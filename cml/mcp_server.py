"""Minimal MCP stdio server for an exact repo-memory index.

Tools: repo_files, repo_search, repo_read, repo_versions, repo_diff.
Resources: every file as `repo://<path>` (latest) or `repo://<path>@<n>`.
With `--pack`, also serves Template Packs as `template://<name>`
(pinned version `template://<name>@<sha256>`) plus `pack_search` and
`concept_roundtrip` (exact encode/decode of one indexed file).
With `--run`, also serves the installed pointer pack: `pointer_roundtrip`,
`pointer_provenance` (byte tags), and `pointer_complete` (best valid
program or refusal).
Every read decodes the exact chain and checks its SHA; search is exact text.
Run: `uv run cml mcp --index <repo-index>`.
"""

from __future__ import annotations

import difflib
import gzip
import json
import sys
from pathlib import Path
from urllib.parse import quote, unquote

import fillcopy
import memory
import tpack

PROTOCOL = "2024-11-05"
TOOLS = [
    {
        "name": "repo_files",
        "description": "List the files in the exact repo-memory index.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "repo_search",
        "description": "Exact text search over the latest version; returns path:line hits.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "repo_read",
        "description": "Read one file version exactly (default: latest).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "version": {"type": "integer", "default": -1},
            },
            "required": ["path"],
        },
    },
    {
        "name": "repo_versions",
        "description": "List the versions of one file with sizes and blob SHAs.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "repo_diff",
        "description": "Exact unified diff between two versions of one file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "before": {"type": "integer", "default": 0},
                "after": {"type": "integer", "default": -1},
            },
            "required": ["path"],
        },
    },
]


PACK_TOOLS = [
    {
        "name": "pack_search",
        "description": "Exact search over the fixed text and fills of a Template Pack.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pack": {"type": "string"},
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["pack", "query"],
        },
    },
    {
        "name": "concept_roundtrip",
        "description": (
            "Encode and decode one indexed file with a Template Pack; "
            "exact or refusal, with the decision count."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pack": {"type": "string"},
                "path": {"type": "string"},
                "version": {"type": "integer", "default": -1},
                "min_fill": {"type": "integer", "default": 8},
                "max_n": {"type": "integer", "default": 6},
            },
            "required": ["pack", "path"],
        },
    },
]


POINTER_TOOLS = [
    {
        "name": "pointer_roundtrip",
        "description": (
            "Encode and decode one indexed file with an installed pointer pack; "
            "exact or refusal, with the copy fraction and B/decision."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run": {"type": "string"},
                "path": {"type": "string"},
                "version": {"type": "integer", "default": -1},
            },
            "required": ["run", "path"],
        },
    },
    {
        "name": "pointer_provenance",
        "description": (
            "Decode one indexed file and tag every byte span `copy@offset` or "
            "`~neural` (offset into the installed pack); exact or refusal."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run": {"type": "string"},
                "path": {"type": "string"},
                "version": {"type": "integer", "default": -1},
                "limit": {"type": "integer", "default": 200},
            },
            "required": ["run", "path"],
        },
    },
    {
        "name": "pointer_complete",
        "description": (
            "Return the best valid program for a prompt with the installed "
            "pointer pack, or refuse; every byte tagged `copy@offset` or "
            "`~neural`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run": {"type": "string"},
                "prompt": {"type": "string"},
                "min_emit": {"type": "integer", "default": 32},
                "max_steps": {"type": "integer", "default": 48},
                "penalty": {"type": "number", "default": 0.5},
            },
            "required": ["run", "prompt"],
        },
    },
]


class Packs:
    def __init__(self, paths: list[Path]):
        self.paths = {}
        for path in paths:
            if path.name in self.paths:
                raise SystemExit(f"mcp: duplicate pack name {path.name}")
            self.paths[path.name] = path
        self._packs = {}

    def pack(self, name: str) -> dict:
        if name not in self._packs:
            self._packs[name] = tpack.load(self.paths[name])
        return self._packs[name]

    def resolve(self, name: str, version: str = "") -> tuple[dict, str]:
        if name not in self.paths:
            raise KeyError(name)
        sha = tpack.digest(self.paths[name])
        if version and version != sha:
            raise ValueError(f"pack {name}: hash {version} != {sha}")
        return self.pack(name), sha

    def listing(self) -> str:
        rows = [
            {
                "name": name,
                "uri": _pack_uri(name),
                "sha256": tpack.digest(path),
                "bytes": path.stat().st_size,
                "files": self.pack(name)["files"],
                "templates": len(self.pack(name)["templates"]),
                "fills": len(self.pack(name)["fills"]),
            }
            for name, path in sorted(self.paths.items())
        ]
        return json.dumps(rows, indent=1)

    def search(self, name: str, query: bytes, limit: int = 20) -> list[dict]:
        return tpack.search(self.pack(name), query, limit)


class Runs:
    def __init__(self, paths: list[Path]):
        self.paths = {}
        for path in paths:
            if path.name in self.paths:
                raise SystemExit(f"mcp: duplicate run name {path.name}")
            self.paths[path.name] = path
        self._runs = {}

    def load(self, name: str):
        if name not in self.paths:
            raise KeyError(name)
        if name not in self._runs:
            import pointer

            self._runs[name] = pointer.load_run(self.paths[name])
        return self._runs[name]


class Index:
    def __init__(self, root: Path):
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.rows = {row["path"]: row for row in self.manifest["files"]}
        self.checkpoints = {c["index"]: c for c in self.manifest.get("checkpoints", [])}
        self._shared = None
        self._blob = None

    @staticmethod
    def _indices(row: dict) -> list[int]:
        return [i for start, end in row["ranges"] for i in range(start, end)]

    def _raw(self) -> bytes:
        if self._blob is None:
            blob = (self.root / "repo.cmlh").read_bytes()
            self._blob = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
        return self._blob

    def _global_at(self, index: int) -> bytes:
        if self._shared is not None:
            return self._shared[1][index]
        checkpoint = max((i for i in self.checkpoints if i <= index), default=None)
        if checkpoint is None:
            return memory.decode_slice(self._raw(), 0, index)[-1]
        item = self.checkpoints[checkpoint]
        seed = gzip.decompress((self.root / item["file"]).read_bytes())
        return memory.decode_slice(self._raw(), checkpoint, index, seed)[-1]

    def versions(self, path: str) -> tuple[dict, list[bytes]]:
        row = self.rows.get(path)
        if row is None:
            raise KeyError(path)
        if not self.manifest["stats"].get("global"):
            return memory.load_chain(self.root / row["file"])
        if self._shared is None:
            self._shared = memory.load_chain(self.root / "repo.cmlh")
        header, versions = self._shared
        indices = self._indices(row)
        head = dict(header)
        head["shas"] = [header["shas"][i] for i in indices]
        head["sizes"] = [header["sizes"][i] for i in indices]
        head["commits"] = (
            [header["commits"][i] for i in indices] if header["commits"] else []
        )
        return head, [versions[i] for i in indices]

    def version(self, path: str, version: int) -> bytes:
        row = self.rows.get(path)
        if row is None:
            raise KeyError(path)
        if not self.manifest["stats"].get("global"):
            versions = self.versions(path)[1]
            if version < 0:
                version += len(versions)
            if not 0 <= version < len(versions):
                raise ValueError(f"version {version} out of range")
            return versions[version]
        indices = self._indices(row)
        if version < 0:
            version += len(indices)
        if not 0 <= version < len(indices):
            raise ValueError(f"version {version} out of range")
        return self._global_at(indices[version])

    def latest(self, path: str) -> bytes:
        return self.version(path, -1)


def _text(content: str, error: bool = False) -> dict:
    return {
        "content": [{"type": "text", "text": content}],
        "isError": error,
    }


def _uri(path: str) -> str:
    return "repo://" + quote(path, safe="/")


def _pack_uri(name: str) -> str:
    return "template://" + quote(name, safe="")


def _parse_uri(uri: str) -> tuple[str, int]:
    if not uri.startswith("repo://"):
        raise ValueError(f"resource uri: {uri!r}")
    rest = unquote(uri[len("repo://") :])
    path, sep, tail = rest.rpartition("@")
    if sep and tail.isdigit():
        return path, int(tail)
    return rest, -1


def _parse_pack_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("template://"):
        raise ValueError(f"resource uri: {uri!r}")
    rest = unquote(uri[len("template://") :])
    name, sep, version = rest.rpartition("@")
    if sep and len(version) == 64 and all(c in "0123456789abcdef" for c in version):
        return name, version
    return rest, ""


def resources(index: Index | None, packs: Packs | None = None) -> dict:
    out = []
    if index is not None:
        out += [
            {
                "uri": _uri(path),
                "name": path,
                "mimeType": "text/plain",
                "description": (
                    f"exact latest version of {path} "
                    f"({index.rows[path]['versions']} versions)"
                ),
            }
            for path in sorted(index.rows)
        ]
    if packs is not None:
        out.append(
            {
                "uri": "template://",
                "name": "packs",
                "mimeType": "application/json",
                "description": "List the installed Template Packs with digests.",
            }
        )
        out += [
            {
                "uri": _pack_uri(name),
                "name": name,
                "mimeType": "application/json",
                "description": (
                    f"Template Pack {name}: "
                    f"{len(packs.pack(name)['templates'])} templates"
                ),
            }
            for name in sorted(packs.paths)
        ]
    return {"resources": out}


def resource_templates(index: Index | None, packs: Packs | None = None) -> dict:
    out = []
    if index is not None:
        out.append(
            {
                "uriTemplate": "repo://{path}@{version}",
                "name": "repo-file-version",
                "mimeType": "text/plain",
                "description": "One exact version of a file, checked by SHA-256.",
            }
        )
    if packs is not None:
        out.append(
            {
                "uriTemplate": "template://{path}@{hash}",
                "name": "template-pack-version",
                "mimeType": "application/json",
                "description": "One exact Template Pack pinned by SHA-256.",
            }
        )
    return {"resourceTemplates": out}


def read_resource(index: Index | None, uri: str, packs: Packs | None = None) -> dict:
    if uri.startswith("template://"):
        if packs is None:
            raise ValueError("no Template Packs loaded")
        name, version = _parse_pack_uri(uri)
        if not name:
            text = packs.listing()
        else:
            pack, _ = packs.resolve(name, version)
            text = json.dumps(pack, separators=(",", ":"))
        return {
            "contents": [{"uri": uri, "mimeType": "application/json", "text": text}]
        }
    if index is None:
        raise ValueError("no repo index loaded")
    path, version = _parse_uri(uri)
    text = index.version(path, version).decode("utf-8", "replace")
    return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]}


def call(
    index: Index | None,
    name: str,
    args: dict,
    packs: Packs | None = None,
    runs: Runs | None = None,
) -> dict:
    if name == "pack_search":
        if packs is None:
            return _text("pack_search: no Template Packs loaded", True)
        pack_name = str(args.get("pack", ""))
        query = str(args.get("query", ""))
        if not query:
            return _text("pack_search: empty query", True)
        limit = max(1, min(int(args.get("limit", 20)), 200))
        try:
            hits = packs.search(pack_name, query.encode(), limit)
        except KeyError:
            return _text(f"pack_search: unknown pack {pack_name!r}", True)
        return _text(json.dumps(hits, indent=1) if hits else f"no hit for {query!r}")
    if name == "concept_roundtrip":
        if packs is None:
            return _text("concept_roundtrip: no Template Packs loaded", True)
        if index is None:
            return _text("concept_roundtrip: no repo index loaded", True)
        try:
            pack = packs.pack(str(args.get("pack", "")))
            path = str(args.get("path", ""))
            data = index.version(path, int(args.get("version", -1)))
        except (KeyError, IndexError) as exc:
            return _text(f"concept_roundtrip: {type(exc).__name__}: {exc}", True)
        lib = tpack.lib_from_pack(pack)
        memory_bytes = b"\n".join(index.version(p, -1) for p in sorted(index.rows))
        blob, stats = fillcopy.encode(
            data,
            lib,
            memory_bytes,
            int(args.get("min_fill", 8)),
            int(args.get("max_n", 6)),
        )
        if fillcopy.decode(blob, tpack.order(pack), memory_bytes) != data:
            return _text("concept_roundtrip: decode mismatch", True)
        row = stats.as_dict()
        return _text(
            json.dumps(
                {
                    "pack": str(args.get("pack", "")),
                    "path": path,
                    "bytes": len(data),
                    "frame": len(blob),
                    "decisions": row["decisions"],
                    "decisions_per_byte": row["decisions"] / max(len(data), 1),
                    "B_per_decision": len(data) / max(row["decisions"], 1),
                    "exact": True,
                },
                indent=1,
            )
        )
    if name == "pointer_complete":
        if runs is None:
            return _text("pointer_complete: no pointer runs loaded", True)
        import pointer

        run = str(args.get("run", ""))
        try:
            model, lex, _ = runs.load(run)
        except KeyError as exc:
            return _text(f"pointer_complete: {type(exc).__name__}: {exc}", True)
        pc = pointer.PointerCodec(model, lex, half=True)
        res = pointer.complete(
            pc,
            str(args.get("prompt", "")).encode(),
            min_emit=max(1, int(args.get("min_emit", 32))),
            max_steps=max(1, int(args.get("max_steps", 48))),
            penalty=float(args.get("penalty", 0.5)),
        )
        return _text(
            json.dumps(
                {
                    "run": run,
                    "ok": res["ok"],
                    "emitted": res["emitted"],
                    "steps": res["steps"],
                    "tags": [[a, b, t] for a, b, t in res["tags"]],
                    "text": res["program"].decode("utf-8", "replace"),
                },
                indent=1,
            )
        )
    if name == "pointer_roundtrip":
        if runs is None:
            return _text("pointer_roundtrip: no pointer runs loaded", True)
        if index is None:
            return _text("pointer_roundtrip: no repo index loaded", True)
        import pointer

        run = str(args.get("run", ""))
        try:
            model, lex, _ = runs.load(run)
            path = str(args.get("path", ""))
            data = index.version(path, int(args.get("version", -1)))
        except (KeyError, IndexError) as exc:
            return _text(f"pointer_roundtrip: {type(exc).__name__}: {exc}", True)
        res = pointer.roundtrip(pointer.PointerCodec(model, lex, half=True), data)
        if not res["exact"]:
            return _text("pointer_roundtrip: decode mismatch", True)
        return _text(json.dumps({"run": run, "path": path, **res}, indent=1))
    if name == "pointer_provenance":
        if runs is None:
            return _text("pointer_provenance: no pointer runs loaded", True)
        if index is None:
            return _text("pointer_provenance: no repo index loaded", True)
        import pointer

        run = str(args.get("run", ""))
        try:
            model, lex, _ = runs.load(run)
            path = str(args.get("path", ""))
            data = index.version(path, int(args.get("version", -1)))
        except (KeyError, IndexError) as exc:
            return _text(f"pointer_provenance: {type(exc).__name__}: {exc}", True)
        pc = pointer.PointerCodec(model, lex, half=True)
        try:
            res = pointer.provenance(pc, data, max(1, int(args.get("limit", 200))))
        except ValueError as exc:
            return _text(f"pointer_provenance: {exc}", True)
        return _text(json.dumps({"run": run, "path": path, **res}, indent=1))
    if index is None:
        return _text(f"{name}: no repo index loaded", True)
    if name == "repo_files":
        return _text("\n".join(sorted(index.rows)))
    if name == "repo_search":
        query = str(args.get("query", ""))
        if not query:
            return _text("repo_search: empty query", True)
        limit = max(1, min(int(args.get("limit", 20)), 200))
        needle = query.encode()
        hits = []
        for path in sorted(index.rows):
            if len(hits) >= limit:
                break
            last = index.versions(path)[1][-1]
            at = last.find(needle)
            while at >= 0 and len(hits) < limit:
                line = last.count(b"\n", 0, at) + 1
                start = last.rfind(b"\n", 0, at) + 1
                end = last.find(b"\n", at)
                text = last[start : end if end >= 0 else len(last)]
                hits.append(f"{path}:{line}: {text.decode('utf-8', 'replace')[:160]}")
                at = last.find(needle, at + 1)
        return _text("\n".join(hits) if hits else f"no exact hit for {query!r}")
    if name == "repo_read":
        path = str(args.get("path", ""))
        version = int(args.get("version", -1))
        return _text(index.version(path, version).decode("utf-8", "replace"))
    if name == "repo_versions":
        path = str(args.get("path", ""))
        header, versions = index.versions(path)
        rows = [
            {"index": i, "bytes": len(v), "sha": header["shas"][i]}
            for i, v in enumerate(versions)
        ]
        return _text(json.dumps(rows, indent=1))
    if name == "repo_diff":
        path = str(args.get("path", ""))
        before = int(args.get("before", 0))
        after = int(args.get("after", -1))
        first = index.version(path, before)
        second = index.version(path, after)
        diff = difflib.unified_diff(
            first.decode("utf-8", "replace").splitlines(),
            second.decode("utf-8", "replace").splitlines(),
            fromfile=f"{path}@{before}",
            tofile=f"{path}@{after}",
            lineterm="",
        )
        return _text("\n".join(diff))
    return _text(f"unknown tool: {name}", True)


def handle(
    index: Index | None,
    req: dict,
    packs: Packs | None = None,
    runs: Runs | None = None,
) -> dict | None:
    method = req.get("method")
    rid = req.get("id")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": PROTOCOL,
                "capabilities": {
                    "tools": {},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {"name": "repo-memory", "version": "0.2"},
            },
        }
    if method == "tools/list":
        tools = (
            list(TOOLS)
            + (PACK_TOOLS if packs is not None else [])
            + (POINTER_TOOLS if runs is not None else [])
        )
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}}
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": rid, "result": resources(index, packs)}
    if method == "resources/templates/list":
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": resource_templates(index, packs),
        }
    if method == "resources/read":
        params = req.get("params") or {}
        try:
            result = read_resource(index, str(params.get("uri", "")), packs)
        except (KeyError, ValueError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32602, "message": str(exc)},
            }
        return {"jsonrpc": "2.0", "id": rid, "result": result}
    if method == "tools/call":
        params = req.get("params") or {}
        try:
            result = call(
                index,
                params.get("name", ""),
                params.get("arguments") or {},
                packs,
                runs,
            )
        except (KeyError, ValueError) as exc:
            result = _text(f"{type(exc).__name__}: {exc}", True)
        return {"jsonrpc": "2.0", "id": rid, "result": result}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if rid is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"method not found: {method}"},
    }


def run(
    index_dir: Path | None,
    pack_paths: list[Path] | None = None,
    run_paths: list[Path] | None = None,
) -> int:
    index = Index(index_dir) if index_dir is not None else None
    packs = Packs(pack_paths) if pack_paths else None
    runs = Runs(run_paths) if run_paths else None
    if index is None and packs is None and runs is None:
        raise SystemExit("mcp: pass --index, --pack or --run")
    parts = []
    if index is not None:
        parts.append(f"{len(index.rows)} files")
    if packs is not None:
        parts.append(f"{len(packs.paths)} packs")
    if runs is not None:
        parts.append(f"{len(runs.paths)} pointer runs")
    print(f"repo-memory MCP: {', '.join(parts)}", file=sys.stderr, flush=True)
    out = sys.stdout
    for line in sys.stdin:
        body = line
        if line.lower().startswith("content-length:"):
            n = int(line.split(":", 1)[1])
            body = sys.stdin.read(n)
        body = body.strip()
        if not body:
            continue
        try:
            req = json.loads(body)
        except json.JSONDecodeError:
            continue
        resp = handle(index, req, packs, runs)
        if resp is not None:
            out.write(json.dumps(resp) + "\n")
            out.flush()
    return 0
