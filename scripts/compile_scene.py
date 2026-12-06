#!/usr/bin/env python3
"""
3D-to-CSV-to-PNG Scene Compiler for the Phoenix Banner.

Orchestrates the offline True 3D pipeline:
1. Loads `scene/scene.toml` (camera, articulated 3D pose, layers, style).
2. Invokes headless Blender 5.x (`scripts/blender_phoenix_rig.py`) to save
   `scene/phoenix.blend` + `scene/phoenix.glb` and render a cel-shaded 3D pass.
3. Quantizes the 3D render onto `scripts/phoenix-grid.csv` (exact 21:9).
4. Applies non-destructive pixel tweaks from `scripts/phoenix-overrides.csv`.
5. Renders the final crisp pixel-art banner at `assets/phoenix-banner.png`.

Usage:
    uv run python scripts/compile_scene.py
    uv run python scripts/compile_scene.py --preset soaring_three_quarter
    uv run python scripts/compile_scene.py --theme solar_gold
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

from generate_banner import PALETTE, render_banner
from PIL import Image, ImageEnhance


def find_blender_executable(configured: str = "") -> Path:
    """Locate Blender 5.x/4.x executable across config, env, PATH, and Program Files."""
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    if os.environ.get("BLENDER_PATH"):
        candidates.append(os.environ["BLENDER_PATH"])
    which_bl = shutil.which("blender")
    if which_bl:
        candidates.append(which_bl)

    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    found = sorted(
        glob.glob(
            os.path.join(prog_files, "Blender Foundation", "Blender*", "blender.exe")
        ),
        reverse=True,
    )
    candidates.extend(found)

    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return p

    raise FileNotFoundError(
        "Could not locate `blender.exe`. Set `BLENDER_PATH` or "
        "`blender.executable` in scene/scene.toml."
    )


def quantize_render_to_grid(
    render_img: Image.Image, grid_w: int, grid_h: int
) -> list[list[str]]:
    """Quantize a cel-shaded 3D render onto a discrete palette token grid."""
    img = render_img.convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(1.10)
    img = ImageEnhance.Sharpness(img).enhance(1.35)
    small = img.resize((grid_w, grid_h), resample=Image.Resampling.BOX)
    spx = small.load()
    assert spx is not None

    palette_items = list(PALETTE.items())
    grid: list[list[str]] = []

    for y in range(grid_h):
        row: list[str] = []
        for x in range(grid_w):
            r, g, b = spx[x, y]
            if r < 20 and g < 22 and b < 30 and (r - b) < 8:
                row.append(".")
                continue
            best_tok = "."
            best_dist = float("inf")
            for tok, (pr, pg, pb) in palette_items:
                if tok == "s" and (r - b) > 10:
                    continue
                dr, dg, db = r - pr, g - pg, b - pb
                dist = 2.0 * dr * dr + 4.0 * dg * dg + 3.0 * db * db
                if dist < best_dist:
                    best_dist = dist
                    best_tok = tok
            row.append(best_tok)
        grid.append(row)
    return grid


def apply_overrides(grid: list[list[str]], overrides_path: Path) -> int:
    """Apply sparse (x, y, token) pixel overrides on top of the quantized 3D grid."""
    if not overrides_path.is_file():
        return 0
    count = 0
    gh = len(grid)
    gw = len(grid[0]) if gh else 0
    with overrides_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid override row in {overrides_path}: {raw_line!r}"
                )
            x, y, tok = int(parts[0]), int(parts[1]), parts[2]
            if tok not in PALETTE:
                raise ValueError(f"Unknown token {tok!r} in {overrides_path}")
            if 0 <= x < gw and 0 <= y < gh:
                grid[y][x] = tok
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile 3D Blender Phoenix scene -> CSV grid -> Pixel-Art PNG."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("scene/scene.toml"),
        help="Path to scene TOML config (default: scene/scene.toml).",
    )
    parser.add_argument(
        "--blend-out",
        type=Path,
        default=Path("scene/phoenix.blend"),
        help="Output .blend file path (default: scene/phoenix.blend).",
    )
    parser.add_argument(
        "--glb-out",
        type=Path,
        default=Path("scene/phoenix.glb"),
        help="Output .glb file path (default: scene/phoenix.glb).",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=Path("scripts/phoenix-grid.csv"),
        help="Output CSV pixel table (default: scripts/phoenix-grid.csv).",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=Path("scripts/phoenix-overrides.csv"),
        help="Sparse pixel overrides CSV (default: scripts/phoenix-overrides.csv).",
    )
    parser.add_argument(
        "--banner-out",
        type=Path,
        default=Path("assets/phoenix-banner.png"),
        help="Output final banner PNG (default: assets/phoenix-banner.png).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="",
        help="Camera preset override (closeup_cutin, soaring_three_quarter).",
    )
    parser.add_argument(
        "--theme",
        type=str,
        default="",
        help="Style theme override (obsidian_fire, solar_gold, crimson_eclipse).",
    )
    parser.add_argument(
        "--preview-3d-out",
        type=Path,
        default=None,
        help="Optional path to also save the raw supersampled 3D cel-shaded render.",
    )
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.preset:
        cfg.setdefault("camera", {})["preset"] = args.preset
    if args.theme:
        cfg.setdefault("style", {})["theme"] = args.theme

    style = cfg.get("style", {})
    gw = int(style.get("grid_width", 105))
    gh = int(style.get("grid_height", 45))
    scale = int(style.get("pixel_scale", 16))
    assert gw * 9 == gh * 21, f"Grid {gw}x{gh} must have exact 21:9 aspect ratio"

    blender_exe = find_blender_executable(cfg.get("blender", {}).get("executable", ""))
    rig_script = Path(__file__).resolve().parent / "blender_phoenix_rig.py"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        render_png = tmp_path / "render_3d.png"
        params_json = tmp_path / "params.json"
        params_json.write_text(
            json.dumps(
                {
                    "config": cfg,
                    "blend_path": str(args.blend_out.resolve()),
                    "glb_path": str(args.glb_out.resolve()),
                    "render_path": str(render_png.resolve()),
                }
            ),
            encoding="utf-8",
        )

        cmd = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python",
            str(rig_script),
            "--",
            str(params_json),
        ]
        subprocess.run(cmd, check=True)

        if args.preview_3d_out is not None:
            args.preview_3d_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(render_png, args.preview_3d_out)

        with Image.open(render_png) as r_img:
            grid = quantize_render_to_grid(r_img, gw, gh)

    n_ov = apply_overrides(grid, args.overrides)

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(grid)

    banner, _ = render_banner(csv_path=args.csv_out, scale=scale)
    args.banner_out.parent.mkdir(parents=True, exist_ok=True)
    banner.save(args.banner_out, format="PNG", optimize=True)
    print(
        f"Compiled 3D scene ({blender_exe.name}) -> {args.csv_out} "
        f"({gw}x{gh}, overrides={n_ov}) -> {args.banner_out} "
        f"({banner.width}x{banner.height})"
    )


if __name__ == "__main__":
    main()
