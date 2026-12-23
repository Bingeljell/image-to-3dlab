#!/usr/bin/env python3
"""Refine a mesh into a high-detail sculpt using Ultra detail (MLX on Mac, PyTorch on NVIDIA).

    python scripts/ultra_detail_generate.py --mesh MODEL.glb --image FRONT.png --out OUT.glb
                                            [--mode best|fast] [--engine auto|mlx|torch]
                                            [--steps 15] [--cfg 4.0] [--seed 2026]
                                            [--target-faces 0] [--cull]

Checks the licence policy (`ultra-detail`), confirms the weights exist under
`ASSETFURNACE_MODELS/ultra-detail/` (or `vendor/ultra-detail/models/`), optionally
runs visibility culling on Pixal3D input meshes, dispatches to MLX on Apple Silicon
or `afultradetail_torch` on NVIDIA CUDA, and writes a `.provenance.json` sidecar
beside the output GLB. Pure helpers live in `image_to_3dlab/ultradetail_mlx.py` and
`image_to_3dlab/afultradetail_torch.py`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from image_to_3dlab import afultradetail_torch as aft
from image_to_3dlab import blender as _blender
from image_to_3dlab import host as _host
from image_to_3dlab import matte as _matte
from image_to_3dlab import ultradetail_mlx as ud


def _prepare_cutout(mesh_path: Path, image_path: Path, tmp_dir: Path) -> Path:
    """Return an RGBA cutout PNG, reusing `.svviews/view_000.png` or cutting out with `matte`."""
    from PIL import Image

    with Image.open(image_path) as raw:
        if _matte.is_matted(raw):
            if raw.mode == "RGBA":
                return image_path
            out = tmp_dir / f"{image_path.stem}_rgba.png"
            raw.convert("RGBA").save(out)
            return out

    sibling = mesh_path.with_suffix(".svviews") / "view_000.png"
    if sibling.is_file():
        with Image.open(sibling) as sv:
            if _matte.is_matted(sv):
                if sv.mode == "RGBA":
                    print(f"[matte] reusing existing cutout {sibling.name}", flush=True)
                    return sibling
                out = tmp_dir / f"{sibling.stem}_rgba.png"
                sv.convert("RGBA").save(out)
                return out

    with Image.open(image_path) as raw:
        cutout, model_used = _matte.cut_out(raw, allow_download=False)
    out = tmp_dir / f"{image_path.stem}_cutout.png"
    cutout.save(out)
    print(f"[matte] cut out {image_path.name} with {model_used}", flush=True)
    return out


def _maybe_cull(mesh_path: Path, tmp_dir: Path) -> Path:
    blender_exe = _blender.find_blender()
    if blender_exe is None:
        raise RuntimeError(f"Blender 4.2+ is required for --cull. Download it from {_blender.DOWNLOAD_URL}")
    cull_script = REPO / "scripts" / "blender_visibility_cull.py"
    culled = tmp_dir / f"{mesh_path.stem}_culled.glb"
    proc = subprocess.run(
        [str(blender_exe), "--background", "--python-exit-code", "1", "--factory-startup",
         "--python", str(cull_script), "--", str(mesh_path), str(culled)],
        check=False,
    )
    if proc.returncode != 0 or not culled.is_file():
        raise RuntimeError("Visibility culling failed.")
    return culled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mesh", type=Path, required=True, help="starter mesh (.glb/.obj/.ply)")
    parser.add_argument("--image", type=Path, required=True, help="front RGBA cutout PNG")
    parser.add_argument("--out", type=Path, required=True, help="output GLB path")
    parser.add_argument("--mode", choices=tuple(ud.MODES), default=ud.DEFAULT_MODE,
                        help="best = 1024 (sharpest, default); fast = 512 (quick preview)")
    parser.add_argument("--engine", choices=("auto", "mlx", "torch"), default="auto",
                        help="auto picks MLX on Apple Silicon and afultradetail_torch on NVIDIA")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-tokens", type=int, default=180_000)
    parser.add_argument("--target-faces", type=int, default=0,
                        help="0 keeps the full raw sculpt (default)")
    parser.add_argument("--cull", action="store_true",
                        help="run visibility culling first (recommended for Pixal3D meshes)")
    parser.add_argument("--dry-run", action="store_true",
                        help="check policy, files, and print the worker command without running")
    args = parser.parse_args(argv)

    choice = aft.choose_engine(_host.host_platform(), args.engine)

    for label, path in (("--mesh", args.mesh), ("--image", args.image)):
        if not path.is_file():
            print(f"{label} file not found: {path}", file=sys.stderr)
            return 2

    ud.check_policy()
    if choice.engine == "mlx":
        missing = ud.missing_requirements(args.mode)
        paths = ud.resolve_paths(args.mode)
        worker = REPO / "scripts" / "ultra_detail_mlx_worker.py"
    else:
        missing = aft.missing_torch_requirements(args.mode)
        paths = aft.resolve_torch_paths(args.mode)
        worker = REPO / "scripts" / "afultradetail_torch_worker.py"
    if missing:
        for line in missing:
            print(line, file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="ultra_detail_") as tmp:
        tmp_dir = Path(tmp)
        input_image = args.image if args.dry_run else _prepare_cutout(args.mesh, args.image, tmp_dir)
        input_mesh = _maybe_cull(args.mesh, tmp_dir) if (args.cull and not args.dry_run) else args.mesh
        if choice.engine == "mlx":
            cmd = ud.build_worker_argv(
                venv_python=paths["venv_python"],
                worker_script=worker,
                image_path=input_image,
                mesh_path=input_mesh,
                out_path=args.out,
                model_dir=paths["model_dir"],
                encoder_dir=paths["encoder_dir"],
                mode=args.mode,
                steps=args.steps,
                cfg=args.cfg,
                seed=args.seed,
                max_tokens=args.max_tokens,
                target_faces=args.target_faces,
            )
        else:
            cmd = aft.build_torch_worker_argv(
                python_exe=sys.executable,
                worker_script=worker,
                image_path=input_image,
                mesh_path=input_mesh,
                out_path=args.out,
                model_dir=paths["model_dir"],
                encoder_dir=paths["encoder_dir"],
                mode=args.mode,
                steps=args.steps,
                cfg=args.cfg,
                seed=args.seed,
                max_tokens=args.max_tokens,
                target_faces=args.target_faces,
            )
        if args.dry_run:
            print(" ".join(cmd))
            return 0

        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not args.out.is_file():
            print("Ultra detail run failed.", file=sys.stderr)
            return 1

    spec = ud.get_mode(args.mode)
    params = {
        "steps": spec.steps if args.steps is None else args.steps,
        "cfg": spec.cfg if args.cfg is None else args.cfg,
        "seed": args.seed,
        "target_faces": args.target_faces,
        "culled": bool(args.cull),
    }
    if choice.engine == "mlx":
        sidecar = ud.write_sidecar(args.mesh, args.out, mode=args.mode, parameters=params)
    else:
        sidecar = aft.write_torch_sidecar(args.mesh, args.out, mode=args.mode, parameters=params)
    print(f"wrote {args.out} (provenance: {sidecar})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
