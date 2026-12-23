#!/usr/bin/env python3
"""Transfer starter-mesh colours onto a high-detail sculpt as vertex colours (no UVs).

    python scripts/paint_vertex_colors.py --high SCULPT.glb --ref STARTER.glb --out OUT.glb
                                          [--srgb] [--json]

Aligns the high-detail sculpt to the starter mesh, transfers nearest-surface colour onto
every sculpt vertex (glTF-compliant linear ``COLOR_0`` by default), and exports a GLB
ready for full-res preview or colour 3D printing. Pure helpers live in
``image_to_3dlab/vertex_paint.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from image_to_3dlab.vertex_paint import paint_mesh_from_reference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--high", type=Path, required=True, help="high-detail sculpt (.glb/.obj/.ply)")
    parser.add_argument("--ref", type=Path, required=True, help="textured starter mesh (.glb)")
    parser.add_argument("--views", type=Path, help="optional .svviews directory for vertex Pixel Match")
    parser.add_argument("--out", type=Path, required=True, help="output GLB path")
    parser.add_argument("--srgb", action="store_true", help="write raw sRGB bytes instead of linear COLOR_0")
    parser.add_argument("--json", action="store_true", help="print summary as JSON")
    args = parser.parse_args(argv)

    for label, path in (("--high", args.high), ("--ref", args.ref)):
        if not path.is_file():
            print(f"{label} file not found: {path}", file=sys.stderr)
            return 2
    if args.views is not None and not args.views.is_dir():
        print(f"--views directory not found: {args.views}", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    print(f"[paint] aligning and transferring colours to {args.high.name}", flush=True)
    report = paint_mesh_from_reference(
        args.high,
        args.ref,
        args.out,
        views_dir=args.views,
        linear_output=not args.srgb,
    )
    elapsed = time.perf_counter() - t0
    if args.json:
        data = report.to_dict()
        data["elapsed_seconds"] = round(elapsed, 2)
        print(json.dumps(data, indent=2), flush=True)
    else:
        pm_note = (
            f", pixel_match={report.pixel_match_pct:.1f}% ({report.pixel_match_views} views)"
            if report.pixel_match_views
            else ""
        )
        print(
            f"[paint] {report.sculpt_vertices:,} verts, {report.sculpt_faces:,} tris, "
            f"mean_dist={report.mean_distance:.5f}{pm_note} in {elapsed:.1f}s",
            flush=True,
        )
        print(f"[done] {report.sculpt_faces:,}f -> {report.out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
