#!/usr/bin/env python3
"""Bake a raw high-detail sculpt and starter mesh textures onto a game-ready GLB.

    python scripts/bake_highdetail.py --high SCULPT.glb --ref STARTER.glb --out DIR
                                      [--target-faces 40000] [--albedo-res 2048]
                                      [--orm-res 1024] [--normal-res 2048]
                                      [--views VIEWS_DIR] [--prep-only] [--json]

Aligns the high-detail sculpt to the starter mesh, removes dust specks, decimates to
the target triangle count, unwraps UVs with xatlas, and runs headless Blender Cycles
to bake colour and roughness/metal from the starter mesh plus a tangent normal map
from the raw sculpt. Pass `--views` to finish with Pixel Match (`scripts/photo_paint.py`).
The pure helpers live in `image_to_3dlab/highdetail_bake.py`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from image_to_3dlab.blender import DOWNLOAD_URL, find_blender
from image_to_3dlab.highdetail_bake import (
    DEFAULT_ALBEDO_RES,
    DEFAULT_BAKE_MARGIN,
    DEFAULT_CAGE_EXTRUSION,
    DEFAULT_MAX_RAY_DISTANCE,
    DEFAULT_NORMAL_RES,
    DEFAULT_ORM_RES,
    DEFAULT_TARGET_FACES,
    build_blender_bake_argv,
    build_blender_bake_script,
    prepare_bake_inputs,
)
from image_to_3dlab.print_export import DEFAULT_MIN_FACES, DEFAULT_MIN_FRACTION


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--high", type=Path, required=True, help="raw high-detail sculpt (.glb/.obj/.ply)")
    parser.add_argument("--ref", type=Path, required=True, help="textured starter mesh (.glb)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--target-faces", type=int, default=DEFAULT_TARGET_FACES)
    parser.add_argument("--albedo-res", type=int, default=DEFAULT_ALBEDO_RES)
    parser.add_argument("--orm-res", type=int, default=DEFAULT_ORM_RES)
    parser.add_argument("--normal-res", type=int, default=DEFAULT_NORMAL_RES)
    parser.add_argument("--cage-extrusion", type=float, default=DEFAULT_CAGE_EXTRUSION)
    parser.add_argument("--max-ray-distance", type=float, default=DEFAULT_MAX_RAY_DISTANCE)
    parser.add_argument("--margin", type=int, default=DEFAULT_BAKE_MARGIN)
    parser.add_argument("--min-fraction", type=float, default=DEFAULT_MIN_FRACTION)
    parser.add_argument("--min-faces", type=int, default=DEFAULT_MIN_FACES)
    parser.add_argument("--views", type=Path, help="optional .svviews directory for Pixel Match")
    parser.add_argument("--prep-only", action="store_true", help="only align, decimate and unwrap UVs")
    parser.add_argument("--json", action="store_true", help="print summary as JSON")
    args = parser.parse_args(argv)

    for label, path in (("--high", args.high), ("--ref", args.ref)):
        if not path.is_file():
            print(f"{label} file not found: {path}", file=sys.stderr)
            return 2

    prep = prepare_bake_inputs(
        args.high,
        args.ref,
        args.out,
        target_faces=args.target_faces,
        min_fraction=args.min_fraction,
        min_faces=args.min_faces,
    )
    summary = {"prep": prep.to_dict()}

    if not args.prep_only:
        blender_exe = find_blender()
        if blender_exe is None:
            print(f"Blender 4.2+ not found. Download it from {DOWNLOAD_URL}", file=sys.stderr)
            return 2

        baked_glb = args.out / "baked.glb"
        script_path = args.out / "_bake_highdetail_blender.py"
        script_path.write_text(
            build_blender_bake_script(
                low_uv_path=prep.low_uv_path,
                ref_path=args.ref,
                high_aligned_path=prep.high_aligned_path,
                out_glb_path=baked_glb,
                albedo_res=args.albedo_res,
                orm_res=args.orm_res,
                normal_res=args.normal_res,
                cage_extrusion=args.cage_extrusion,
                max_ray_distance=args.max_ray_distance,
                margin=args.margin,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(build_blender_bake_argv(blender_exe, script_path), check=False)
        finally:
            script_path.unlink(missing_ok=True)
        if proc.returncode != 0 or not baked_glb.is_file():
            print("Blender bake failed.", file=sys.stderr)
            return 1
        summary["baked_glb"] = str(baked_glb)

        if args.views is not None:
            if not args.views.is_dir():
                print(f"--views directory not found: {args.views}", file=sys.stderr)
                return 2
            pixelmatch_glb = args.out / "baked_pixelmatch.glb"
            photo_script = REPO / "scripts" / "photo_paint.py"
            proc = subprocess.run(
                [sys.executable, str(photo_script), str(baked_glb), str(args.views), str(pixelmatch_glb)],
                check=False,
            )
            if proc.returncode != 0 or not pixelmatch_glb.is_file():
                print("Pixel Match failed.", file=sys.stderr)
                return 1
            summary["pixelmatch_glb"] = str(pixelmatch_glb)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"prep  : {prep.high_faces:,} -> {prep.low_faces:,} tris ({prep.decimator}), "
              f"scale={prep.align_scale:.4f}, bbox_err={prep.bbox_max_err:.5f}")
        if "baked_glb" in summary:
            print(f"baked : {summary['baked_glb']}")
        if "pixelmatch_glb" in summary:
            print(f"final : {summary['pixelmatch_glb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
