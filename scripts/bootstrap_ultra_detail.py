#!/usr/bin/env python3
"""Install Ultra detail (Direct3D-V3 1.1, refine-only) weights and Apple Silicon MLX runtime.

    python scripts/bootstrap_ultra_detail.py                # Best (1024) + image encoder; asks first
    python scripts/bootstrap_ultra_detail.py --mode fast    # Fast (512) weights only; asks first
    python scripts/bootstrap_ultra_detail.py --yes          # for the studio's Setup page and agents
    python scripts/bootstrap_ultra_detail.py --dry-run      # print what would be fetched and exit

Follows `image_to_3dlab/models_home.py`: weights land under `ASSETFURNACE_MODELS/ultra-detail/`
when a models folder is set, otherwise `vendor/ultra-detail/models/`:

    mlx-1024/           Best mode weights (~2.8 GB, MIT)
    dinov3-vith16plus/  Meta DINOv3 ViT-H/16+ encoder (~3.1 GB FP32, DINOv3 License, gated)
    mlx-512/            Fast mode weights (~2.8 GB, MIT, optional)

Only the MIT refine route is used; VecShape and Qwen-Image-2.1-Turbo are never downloaded.
Nothing downloads without `--yes` or an explicit yes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from image_to_3dlab import host as _host
from image_to_3dlab import models_home as _models_home

ROUTE_DIR = "ultra-detail"
MLX_REPO_URL = "https://github.com/dgrauet/Direct3D-V3-mlx.git"
MLX_WEIGHTS_REPO = "dgrauet/direct3d-v3-1.1-mlx"
DINOV3_REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
MLX_HOME = REPO / "vendor" / "direct3d-v3-mlx"

COMMON_MLX_FILES = (
    "LICENSE",
    "README.md",
    "config.json",
    "model_index.json",
    "split_model.json",
)
BEST_FILES = (
    *COMMON_MLX_FILES,
    "shape_transformers_1024.safetensors",
    "shape_transformers_1024_config.json",
)
FAST_FILES = (
    *COMMON_MLX_FILES,
    "shape_transformers_512.safetensors",
    "shape_transformers_512_config.json",
)
DINOV3_FILES = (
    "LICENSE.md",
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
)

BEST_GB = 2.8
FAST_GB = 2.8
DINOV3_GB = 3.1
MIT_LICENCE = "MIT (dgrauet/direct3d-v3-1.1-mlx, wushuang98/Direct3D-V3-1.1)"
DINOV3_LICENCE = "Meta DINOv3 License (gated: accept access on Hugging Face first)"


@dataclass(frozen=True)
class DownloadItem:
    label: str
    repo_id: str
    files: tuple[str, ...]
    dest: Path
    size_gb: float
    licence: str
    gated: bool = False


def model_dirs(
    repo: Path = REPO,
    environ: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Return the canonical weight directories, honouring `ASSETFURNACE_MODELS`."""
    env = os.environ if environ is None else environ
    root = _models_home.vendor_models(ROUTE_DIR, repo=repo, environ=env)
    return {
        "root": root,
        "best": root / "mlx-1024",
        "fast": root / "mlx-512",
        "dinov3": root / "dinov3-vith16plus",
    }


def install_plan(
    mode: str = "best",
    *,
    repo: Path = REPO,
    environ: dict[str, str] | None = None,
) -> list[DownloadItem]:
    """Return the exact list of weight sets that will be fetched for ``mode``."""
    if mode not in {"best", "fast"}:
        raise ValueError(f"unknown mode: {mode!r} (expected 'best' or 'fast')")
    dirs = model_dirs(repo=repo, environ=environ)
    if mode == "fast":
        return [
            DownloadItem(
                label="Ultra detail — Fast (512)",
                repo_id=MLX_WEIGHTS_REPO,
                files=FAST_FILES,
                dest=dirs["fast"],
                size_gb=FAST_GB,
                licence=MIT_LICENCE,
            ),
        ]
    return [
        DownloadItem(
            label="Ultra detail — Best (1024)",
            repo_id=MLX_WEIGHTS_REPO,
            files=BEST_FILES,
            dest=dirs["best"],
            size_gb=BEST_GB,
            licence=MIT_LICENCE,
        ),
        DownloadItem(
            label="DINOv3 ViT-H/16+ image encoder (FP32)",
            repo_id=DINOV3_REPO,
            files=DINOV3_FILES,
            dest=dirs["dinov3"],
            size_gb=DINOV3_GB,
            licence=DINOV3_LICENCE,
            gated=True,
        ),
    ]


def announcement(
    mode: str = "best",
    *,
    repo: Path = REPO,
    environ: dict[str, str] | None = None,
) -> str:
    """Human-readable confirmation prompt naming backend, route, size, paths, and licences."""
    items = install_plan(mode, repo=repo, environ=environ)
    total_gb = sum(item.size_gb for item in items)
    route_label = "Best (1024) + image encoder" if mode == "best" else "Fast (512) weights only"
    lines = [
        "",
        "About to install Ultra detail (Apple Silicon MLX):",
        "",
        "  backend: Direct3D-V3 1.1 (refine-only route; no VecShape or Qwen-Image-2.1-Turbo)",
        f"  route:   {route_label}",
        f"  total:   ~{total_gb:.1f} GB",
        "",
        "  downloads:",
    ]
    for item in items:
        gate_note = " [gated — HF sign-in required]" if item.gated else ""
        lines.append(f"    - {item.label}: ~{item.size_gb:.1f} GB{gate_note}")
        lines.append(f"      from:    https://huggingface.co/{item.repo_id}")
        lines.append(f"      to:      {item.dest}")
        lines.append(f"      licence: {item.licence}")
    if mode == "best":
        lines += [
            "",
            f"  runtime: {MLX_HOME} (isolated Python 3.11 venv with MLX)",
        ]
    lines += [
        "",
        "  note: remove anytime from Studio -> Setup & Status.",
        "",
    ]
    return "\n".join(lines)


def confirm_install(would_you_kindly: bool, prompt_fn: Callable[[str], str] = input) -> bool:
    """Require an explicit affirmative answer unless ``--yes`` was supplied."""
    if would_you_kindly:
        return True
    try:
        answer = prompt_fn("Download these files? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


MLX_PACKAGES = [
    "mlx>=0.30", "mlx-metal>=0.30", "mlx-vlm", "trimesh", "pyfqmr", "scikit-image>=0.22,<0.27",
]


def _ensure_mlx_runtime(mlx_home: Path = MLX_HOME) -> None:
    """Clone the MLX repo and create its isolated Python 3.11 venv if missing."""
    if not mlx_home.exists():
        mlx_home.parent.mkdir(parents=True, exist_ok=True)
        print(f"[setup] cloning {MLX_REPO_URL} -> {mlx_home}", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", MLX_REPO_URL, str(mlx_home)], check=True)

    venv_py = _host.venv_python(mlx_home)
    uv = _host.find_uv()
    if venv_py.is_file():
        # Older installs were created without every package; top them up.
        probe = subprocess.run(
            [str(venv_py), "-c", "import skimage"], capture_output=True, check=False
        )
        if probe.returncode == 0 or not uv:
            return
        print("[setup] adding missing packages to the existing venv", flush=True)
        subprocess.run(
            [uv, "pip", "install", "--python", str(venv_py), *MLX_PACKAGES], check=True
        )
        return

    if not uv:
        raise RuntimeError("uv is required to create the Ultra detail Python 3.11 environment.")
    print(f"[setup] creating venv in {mlx_home / '.venv'}", flush=True)
    subprocess.run([uv, "venv", "--python", "3.11", str(mlx_home / ".venv")], check=True)
    subprocess.run([uv, "pip", "install", "--python", str(venv_py), *MLX_PACKAGES], check=True)


def _download_item(item: DownloadItem, hf_download: Callable[..., Any] | None = None) -> None:
    """Fetch every file in ``item`` straight into ``item.dest`` (no duplicate cache copy)."""
    if hf_download is None:
        from huggingface_hub import hf_hub_download

        hf_download = hf_hub_download

    item.dest.mkdir(parents=True, exist_ok=True)
    for filename in item.files:
        target = item.dest / filename
        if target.is_file() and target.stat().st_size > 0:
            print(f"[skip] {target} (already present)", flush=True)
            continue
        print(f"[fetch] {item.repo_id}/{filename} -> {target}", flush=True)
        hf_download(
            repo_id=item.repo_id,
            filename=filename,
            local_dir=str(item.dest),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("best", "fast"), default="best",
                        help="best = 1024 + image encoder (~5.9 GB); fast = 512 only (~2.8 GB)")
    parser.add_argument("--yes", action="store_true",
                        help="skip the confirmation prompt (used by Setup & Status and agents)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would be downloaded and exit")
    args = parser.parse_args(argv)

    host_plat = _host.host_platform()
    if host_plat not in {_host.APPLE, _host.NVIDIA}:
        print(
            "Ultra detail currently supports Apple Silicon Macs (MLX) and NVIDIA GPUs "
            "(PyTorch CUDA). AMD support is coming separately.",
            file=sys.stderr,
        )
        return 2

    print(announcement(args.mode), flush=True)
    if args.dry_run:
        return 0
    if not confirm_install(args.yes):
        print("Cancelled — nothing downloaded.", flush=True)
        return 1

    _models_home.apply(repo=REPO)
    if args.mode == "best" and host_plat == _host.APPLE:
        _ensure_mlx_runtime()

    for item in install_plan(args.mode):
        try:
            _download_item(item)
        except Exception as exc:
            message = str(exc)
            if item.gated and ("401" in message or "gated" in message.lower()):
                print(
                    f"refused {item.repo_id}: it is gated. Accept the licence on Hugging Face "
                    "and sign in from Setup & Status, then try again.",
                    file=sys.stderr,
                )
            else:
                print(f"Download failed for {item.label}: {exc}", file=sys.stderr)
            return 1

    print("Ultra detail setup complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
