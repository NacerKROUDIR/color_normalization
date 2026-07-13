# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas>=2.2",
#     "numpy>=1.26",
#     "pyarrow>=15",
#     "huggingface_hub>=0.23",
# ]
# ///
"""Build the color-normalization dataset.

Downloads three permissively-licensed color-name sources, cleans and merges
them, then assigns every (name, hex) pair to the perceptually closest color
of a 20-color base palette using vectorized CIEDE2000 in CIELAB space.

Output: data/colors_normalized.parquet

Usage: uv run build_dataset.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from color_math import ciede2000, hex_to_rgb, rgb_to_lab

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "colors_normalized.parquet"

GIST_URL = (
    "https://gist.githubusercontent.com/angelodlfrtr/"
    "bc39dc5d63ee330ac432f81b5e03eec6/raw"
)

# Base palette: colorjs/color-namer lib/colors/basic.js (MIT), minus
# "fuchsia" which duplicates magenta's #FF00FF. Order is fixed and part of
# the dataset contract.
BASE_PALETTE: list[tuple[str, str]] = [
    ("black", "#000000"),
    ("blue", "#0000FF"),
    ("cyan", "#00FFFF"),
    ("green", "#008000"),
    ("teal", "#008080"),
    ("turquoise", "#40E0D0"),
    ("indigo", "#4B0082"),
    ("gray", "#808080"),
    ("purple", "#800080"),
    ("brown", "#A52A2A"),
    ("tan", "#D2B48C"),
    ("violet", "#EE82EE"),
    ("beige", "#F5F5DC"),
    ("gold", "#FFD700"),
    ("magenta", "#FF00FF"),
    ("orange", "#FFA500"),
    ("pink", "#FFC0CB"),
    ("red", "#FF0000"),
    ("white", "#FFFFFF"),
    ("yellow", "#FFFF00"),
]

HEX_RE = r"^#?([0-9A-Fa-f]{6})$"

# Junk-name filter (mostly color-pedia artifacts): names that embed a hex
# code ("deep purple #8041b0", "bbe197") or the word "hexadecimal" are data
# pollution, not real-world color names. The hex-token test requires at
# least one digit so genuine words spelled with a-f only ("facade") survive.
JUNK_NAME_RE = r"#|hexadecimal|\b(?=[0-9a-f]*[0-9])[0-9a-f]{6}\b"


def fetch_hf_file(repo_id: str, filename: str) -> Path:
    """Download one file from a HF dataset repo into data/raw/ (cached)."""
    target = RAW_DIR / filename
    if target.exists():
        return target
    from huggingface_hub import hf_hub_download

    print(f"  downloading {repo_id}/{filename} ...")
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=RAW_DIR,
    )
    return target


def fetch_gist() -> Path:
    target = RAW_DIR / "french_colors.json"
    if target.exists():
        return target
    print("  downloading gist french_colors.json ...")
    with urllib.request.urlopen(GIST_URL, timeout=60) as resp:
        target.write_bytes(resp.read())
    return target


def load_sources() -> pd.DataFrame:
    """Load all sources into one frame: name, hex, language, source.

    Row order encodes deduplication priority: curated color-names first,
    then color-pedia, then the French gist.
    """
    frames = []

    for split in ("train", "test"):
        path = fetch_hf_file("BatteRaquette58/color-names", f"colornames-{split}.parquet")
        df = pd.read_parquet(path, columns=["name", "hex"])
        df["language"] = "en"
        df["source"] = "color-names"
        frames.append(df)

    path = fetch_hf_file("boltuix/color-pedia", "color_pedia.parquet")
    df = pd.read_parquet(path, columns=["Color Name", "HEX Code"])
    df = df.rename(columns={"Color Name": "name", "HEX Code": "hex"})
    df["language"] = "en"
    df["source"] = "color-pedia"
    frames.append(df)

    # strict=False: the gist JSON contains raw control characters
    entries = json.loads(fetch_gist().read_text(encoding="utf-8"), strict=False)
    df = pd.DataFrame(entries)[["name", "hex"]]
    df["language"] = "fr"
    df["source"] = "french-gist"
    frames.append(df)

    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.dropna(subset=["name", "hex"]).copy()

    df["name"] = (
        df["name"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
    )
    df = df[df["name"].str.len() >= 2]

    junk = df["name"].str.contains(JUNK_NAME_RE, regex=True)
    if junk.any():
        print(f"  dropped {junk.sum()} rows with junk names (embedded hex codes)")
    df = df[~junk]

    hex_clean = df["hex"].astype(str).str.strip().str.extract(HEX_RE, expand=False)
    invalid = hex_clean.isna()
    if invalid.any():
        print(f"  dropped {invalid.sum()} rows with invalid hex codes")
    df = df[~invalid].copy()
    df["hex"] = "#" + hex_clean[~invalid].str.upper()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["name", "language"], keep="first")
    print(
        f"  cleaned: {n0} -> {len(df)} rows "
        f"({before_dedup - len(df)} duplicate names removed)"
    )
    return df.reset_index(drop=True)


def assign_base_colors(df: pd.DataFrame) -> pd.DataFrame:
    labels = np.array([name for name, _ in BASE_PALETTE])
    anchor_hex = np.array([hx for _, hx in BASE_PALETTE])

    lab_rows = rgb_to_lab(hex_to_rgb(df["hex"].to_numpy()))
    lab_anchors = rgb_to_lab(hex_to_rgb(anchor_hex))

    # Full (N, 20) distance matrix in one vectorized pass.
    t0 = time.perf_counter()
    dist = ciede2000(lab_rows[:, None, :], lab_anchors[None, :, :])
    nearest = dist.argmin(axis=1)
    print(
        f"  CIEDE2000 for {len(df):,} rows x {len(BASE_PALETTE)} anchors "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    df = df.copy()
    df["base_color"] = labels[nearest]
    df["base_hex"] = anchor_hex[nearest]
    df["delta_e"] = dist[np.arange(len(df)), nearest].round(3).astype(np.float32)
    return df


def sanity_check(df: pd.DataFrame) -> None:
    assert not df.isna().any().any(), "dataset contains nulls"
    assert df["hex"].str.fullmatch(r"#[0-9A-F]{6}").all(), "malformed hex"
    assert set(df["base_color"]) == {n for n, _ in BASE_PALETTE}, "missing labels"
    assert (df["delta_e"] >= 0).all()

    # Rows whose hex exactly equals a palette anchor must map to it at 0.
    anchors = dict((hx, name) for name, hx in BASE_PALETTE)
    exact = df[df["hex"].isin(anchors)]
    assert (exact["delta_e"] == 0).all(), "anchor hex with nonzero delta_e"
    assert (exact["base_hex"] == exact["hex"]).all(), "anchor hex mapped elsewhere"

    print("\nLabel distribution:")
    dist = df["base_color"].value_counts()
    for label, count in dist.items():
        print(f"  {label:<10} {count:>7,}  {100 * count / len(df):5.1f}%")

    print("\nSpot checks:")
    probes = ["rouge", "noir", "blanc", "burgundy", "navy blue", "ivory", "rose"]
    for probe in probes:
        rows = df[df["name"] == probe]
        for _, r in rows.iterrows():
            print(
                f"  {r['name']:<12} {r['hex']}  ({r['language']})"
                f" -> {r['base_color']:<9} dE={r['delta_e']:.2f}"
            )


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading sources...")
    df = load_sources()
    print("Cleaning...")
    df = clean(df)
    print("Assigning base colors (CIEDE2000)...")
    df = assign_base_colors(df)

    df = df[["name", "hex", "language", "source", "base_color", "base_hex", "delta_e"]]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, engine="pyarrow", compression="zstd", index=False)
    print(f"\nWrote {len(df):,} rows to {OUT_PATH.relative_to(ROOT)}")

    sanity_check(df)
    print("\nAll sanity checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
