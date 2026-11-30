# Template Pack: exact structural memory for a repo

A `.tpack` stores the repeated **structure** of a code repository:

- template keys: exact fixed bytes plus typed holes (identifiers, numbers,
  strings, dotted names, bracket groups);
- counts and provenance: which files use each template;
- fill values: the exact atoms that fill the holes.

The pack is inspectable and searchable. It is not a compressor: the
research codec reaches size parity only at a narrow frontier, and the pack
can be a large fraction of the source. The product value is **audit,
search, and installable structure**, not a smaller archive.

## Build

```bash
uv run cml tpack --repo path/to/repo --out repo.tpack
uv run cml tpack --repo path/to/repo --out repo.tpack --search "def "
```

## Diff

```bash
uv run cml tpack --diff a.tpack b.tpack
```

Reports exact added, removed, and changed template and fill sets. Equal
packs diff to zero. The report lands in `cml/reports/TPACK-DIFF.md`.

## Install score

```bash
uv run cml tpack --score --pack a.tpack --repo path/to/repo
```

Parses repo B with A's templates and fills, and compares the literal cost
against B's own pack and an empty pack. Reports coverage, exact lines,
literal bpb, and net bpb at flat fill ids in `cml/reports/TPACK-SCORE.md`.

On the `cml` source (disjoint file split): installed pack +0.163 literal
bpb over empty, within 0.002 of B's own pack. Net bpb is -0.038 because
short fills cost more than 21 bits; the pack table is not charged.

## MCP

```bash
uv run cml mcp --pack repo.tpack
uv run cml mcp --index repo-index --pack repo.tpack
```

Resources: `template://` (pack list), `template://<name>`, and the pinned
`template://<name>@<sha256>`. The `pack_search` tool searches fixed text
and fills. The five repo tools are unchanged.

## What it is for

- **Audit**: read the exact repeated shapes in a codebase and where they
  occur.
- **Style and boilerplate**: find the high-count templates that dominate
  a repo.
- **Installable structure**: the pack is a file you can diff, merge, and
  ship next to a frozen model.
- **Provenance**: every template lists source files; every fill is exact.

## Current status

Prototype. The pack is JSON, the search is literal, and the table is not
MDL-pruned per file. Diff, install score, and MCP resources are shipped.
A trained code LM and a cross-project install test remain; do not claim a
net size win until short-fill costs or the fill id budget improve.

## Evaluate
- **Unit:** install-score literal bpb and net bpb at flat fill ids.
- **Acceptance:** equal packs diff to zero; install +0.163 literal bpb over empty, within 0.002 of B's own pack.
- **Baseline:** empty pack and B's own pack; net -0.038 is not a size win at 21-bit fills.
- **Cost:** CPU; no model; JSON pack.
- **Fair read:** audit/search structure, not compression; prototype.
- **Evidence:** `cml/reports/TPACK-DIFF.md`, `TPACK-SCORE.md`.
