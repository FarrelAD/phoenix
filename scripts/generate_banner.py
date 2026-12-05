#!/usr/bin/env python3
"""
Deterministic 21:9 dark pixel-art phoenix banner generator.

Reads a tabular CSV pixel grid (e.g., scripts/phoenix-grid.csv) where each cell
holds a single palette token, validates the 21:9 aspect ratio, and renders a
crisp nearest-neighbor upscaled PNG.

Usage:
    uv run python scripts/generate_banner.py
    uv run python scripts/generate_banner.py --input scripts/phoenix-grid.csv --scale 21
    uv run python scripts/generate_banner.py --flip --output assets/phoenix-banner.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image

# Curated dark-nuance phoenix palette anchored to GitHub Dark Mode (#0d1117)
PALETTE: dict[str, tuple[int, int, int]] = {
    ".": (13, 17, 23),  # #0d1117 - Deep obsidian background (GitHub dark)
    "s": (19, 23, 33),  # #131721 - Subtle dark ash/smoke wisp
    "a": (29, 20, 30),  # #1d141e - Dark crimson-tinted smoke
    "k": (24, 10, 16),  # #180a10 - Charred obsidian shadow / outline
    "d": (68, 14, 24),  # #440e18 - Deep charred crimson
    "r": (132, 22, 28),  # #84161c - Dark blood-red plumage
    "c": (196, 38, 28),  # #c4261c - Fiery crimson
    "o": (234, 88, 12),  # #ea580c - Blaze orange
    "m": (245, 158, 11),  # #f59e0b - Molten amber
    "y": (253, 224, 71),  # #fde047 - Scorching gold
    "p": (254, 243, 199),  # #fef3c7 - Luminous cream-gold facial plumage
    "w": (255, 251, 235),  # #fffbeb - White-hot eye / core highlight
}


def load_csv_grid(csv_path: Path) -> list[list[str]]:
    """Load and validate a rectangular 21:9 CSV pixel table."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = [[cell.strip() for cell in row] for row in csv.reader(f) if row]

    height = len(rows)
    assert height > 0, f"CSV grid {csv_path} must not be empty"
    width = len(rows[0])
    assert width > 0, f"CSV grid {csv_path} first row must not be empty"

    for y, row in enumerate(rows):
        assert len(row) == width, (
            f"Row {y} in {csv_path} has {len(row)} columns, expected {width}"
        )
        for x, token in enumerate(row):
            assert token in PALETTE, (
                f"Unknown palette token {token!r} at ({x}, {y}) in {csv_path}"
            )

    assert width * 9 == height * 21, (
        f"Grid {width}x{height} in {csv_path} is not an exact 21:9 aspect ratio"
    )
    return rows


def render_banner(
    csv_path: Path, scale: int = 16, flip: bool = False
) -> tuple[Image.Image, tuple[int, int]]:
    """Render the CSV pixel grid and upscale cleanly with NEAREST."""
    grid = load_csv_grid(csv_path)
    height = len(grid)
    width = len(grid[0])

    img = Image.new("RGB", (width, height))
    pixels = img.load()
    assert pixels is not None

    for y, row in enumerate(grid):
        for x, token in enumerate(row):
            pixels[x, y] = PALETTE[token]

    if flip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    if scale > 1:
        img = img.resize(
            (width * scale, height * scale),
            resample=Image.Resampling.NEAREST,
        )
    return img, (width, height)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a reproducible 21:9 dark pixel-art phoenix banner "
            "from a CSV grid."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("scripts/phoenix-grid.csv"),
        help="Input CSV pixel table (default: scripts/phoenix-grid.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/phoenix-banner.png"),
        help="Output PNG file path (default: assets/phoenix-banner.png).",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=16,
        help=(
            "Integer pixel block scale factor "
            "(default: 16 -> 1680x720 for 105x45 grid)."
        ),
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Mirror horizontally (default faces left; --flip faces right).",
    )
    args = parser.parse_args()

    if args.scale < 1:
        raise ValueError("--scale must be >= 1")

    banner, (gw, gh) = render_banner(
        csv_path=args.input, scale=args.scale, flip=args.flip
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    banner.save(args.output, format="PNG", optimize=True)
    print(
        f"Generated {args.output} from {args.input} "
        f"({banner.width}x{banner.height}, grid={gw}x{gh}, "
        f"block={args.scale}px, ratio={banner.width / banner.height:.4f})"
    )


if __name__ == "__main__":
    main()
