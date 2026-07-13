# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

Public dataset that normalizes messy, multilingual (EN/FR) free-text color
names to a strict 20-color base palette. The deliverable is
`data/colors_normalized.parquet` (38k rows), built by mapping each color
name's hex code to the perceptually closest palette anchor via CIEDE2000 in
CIELAB space.

## Commands

```bash
uv run build_dataset.py           # full pipeline: download (cached) → clean → assign → parquet
uv run --with numpy color_math.py # self-test: CIEDE2000 vs Sharma (2005) test pairs
```

Scripts use PEP 723 inline dependencies — always run them with `uv run`,
never add a requirements.txt or pyproject.toml for them.

## Structure

- `build_dataset.py` — pipeline entry point; owns `BASE_PALETTE` (the
  20-label contract: color-namer basic palette minus fuchsia, order fixed)
- `color_math.py` — pure-numpy vectorized sRGB→CIELAB and CIEDE2000; no
  external color libraries
- `data/raw/` — cached source downloads (gitignored); delete to force re-download
- `data/colors_normalized.parquet` — the dataset (zstd, committed)
- `assets/swatches/` — PNG palette swatches used by README.md (PNG, not SVG —
  SVG doesn't render in all our markdown viewers)

## Constraints & gotchas

- **Licensing**: only permissively-licensed sources (MIT or equivalent).
  The EPFL color thesaurus was deliberately excluded (CC BY-NC-SA is
  incompatible with commercial use of the dataset) — do not re-add it.
- Dedup priority when merging sources: `color-names` > `color-pedia` >
  `french-gist`; key is (`name`, `language`).
- color-pedia is noisy: names embedding hex codes are filtered by
  `JUNK_NAME_RE` (requires a digit in the hex token so words like "facade"
  survive). Keep that property if you touch the filter.
- The gist JSON is malformed — parse with `json.loads(..., strict=False)`;
  its hex codes lack the `#` prefix.
- Any change to cleaning, sources, or the palette must be followed by a
  rebuild (`uv run build_dataset.py` — it runs sanity assertions) and an
  update of the row counts quoted in README.md.

## Code style

- Vectorized numpy/pandas throughout — no Python-level loops over rows.
- Keep `color_math.py` dependency-free beyond numpy.
- Run `ruff check .` before committing.

Git identity, commit message format, and branch naming are defined in
`CLAUDE.local.md` (untracked).
