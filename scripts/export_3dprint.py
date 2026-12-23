#!/usr/bin/env python3
"""Export a mesh cleaned and scaled for 3D printing as indexed .3MF or binary .STL.

    python scripts/export_3dprint.py MODEL.glb [--out MODEL.3mf] [--format 3mf|stl]
                                              [--height-mm 150] [--min-fraction 0.005]
                                              [--no-rotate] [--json]

Drops tiny floating specks, turns closed parts outward, rotates glTF Y-up models to
slicer Z-up, scales uniformly to the requested height in millimetres, and rests the
base flat at Z = 0. Indexed .3MF is the default because it preserves exact vertex
sharing (no float32 quantization pinch edges like STL). The logic lives in
`image_to_3dlab/print_export.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from image_to_3dlab.print_export import (
    DEFAULT_HEIGHT_MM,
    DEFAULT_MIN_FACES,
    DEFAULT_MIN_FRACTION,
    SUPPORTED_FORMATS,
    export_for_3dprint,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path, help="input mesh (.glb, .obj, .ply, .stl)")
    parser.add_argument("--out", type=Path, help="output file path (default: MODEL_<height>mm.<format>)")
    parser.add_argument("--format", dest="fmt", choices=SUPPORTED_FORMATS, default="3mf",
                        help="output file format (default: 3mf)")
    parser.add_argument("--height-mm", type=float, default=DEFAULT_HEIGHT_MM,
                        help=f"target height in millimetres (default: {DEFAULT_HEIGHT_MM:g})")
    parser.add_argument("--min-fraction", type=float, default=DEFAULT_MIN_FRACTION,
                        help=f"drop parts smaller than this share of the main body (default: {DEFAULT_MIN_FRACTION})")
    parser.add_argument("--min-faces", type=int, default=DEFAULT_MIN_FACES,
                        help=f"absolute floor for kept parts in triangles (default: {DEFAULT_MIN_FACES})")
    parser.add_argument("--no-rotate", action="store_true",
                        help="keep the input's axes instead of rotating Y-up to Z-up")
    parser.add_argument("--json", action="store_true", help="print the export report as JSON")
    args = parser.parse_args(argv)

    if not args.model.is_file():
        print(f"File not found: {args.model}", file=sys.stderr)
        return 2

    height_tag = f"{args.height_mm:g}mm"
    out_path = args.out or args.model.with_name(f"{args.model.stem}_3dprint_{height_tag}.{args.fmt}")
    try:
        report = export_for_3dprint(
            args.model,
            out_path,
            height_mm=args.height_mm,
            fmt=args.fmt,
            min_fraction=args.min_fraction,
            min_faces=args.min_faces,
            y_up_to_z_up=not args.no_rotate,
        )
    except ValueError as exc:
        print(f"Can't export {args.model.name}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        w, d, h = report.dimensions_mm
        size_mb = report.file_bytes / 1_000_000
        print(f"wrote {report.output} ({size_mb:.2f} MB, {report.format.upper()})")
        print(f"  triangles : {report.input_faces:,} -> {report.output_faces:,} "
              f"(parts {report.parts_kept}/{report.parts_total}, dropped {report.parts_dropped})")
        print(f"  size (mm) : {w:.1f} x {d:.1f} x {h:.1f} (base Z={report.z_min_mm:.4f})")
        print(f"  watertight: {report.watertight} | volume: {report.volume_cm3:.1f} cm3")
        print(f"  edges     : {report.edges.open_edges} open, "
              f"{report.edges.non_manifold_edges} non-manifold "
              f"({report.edges.pinch_ratio * 100:.4f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
