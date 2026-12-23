"""Pure helpers for `afultradetail_torch` — AssetFurnace's PyTorch bf16 SDPA port
of the Direct3D-V3 1.1 refine-only pipeline (no VecShape, no Qwen-Image-2.1-Turbo).

No `torch` import at module load time so this module stays fast and unit-testable
on any machine. Uses the exact same safetensors checkpoints as the Apple Silicon
MLX route under `ASSETFURNACE_MODELS/ultra-detail/` (or `vendor/ultra-detail/models/`).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from image_to_3dlab import models_home as _models_home
from image_to_3dlab.ultradetail_mlx import (
    CANONICAL_IDENTITY,
    DEFAULT_MODE,
    PROVENANCE_BACKEND,
    ROUTE_DIR,
    get_mode,
    write_sidecar,
)

REPO = Path(__file__).resolve().parents[1]
PORT_NAME = "afultradetail_torch"
BFG_CHUNK = 8192
TRIFORCE_EXPORTS = ("game_ready", "sculpt", "print_3d")

_FORBIDDEN_KEY_MARKERS = ("vecshape", "qwen", "cam_decoder", "cam_token")
_REQUIRED_KEY_MARKERS = (".blocks.0.attn1.to_q.weight", ".decoder.final_layer.linear.weight")


@dataclass(frozen=True)
class EngineChoice:
    engine: str  # "mlx" or "torch"
    reason: str


def shibboleth_check(keys: Iterable[str], prefix: str | None = None) -> list[str]:
    """Verify a checkpoint carries only the expected MIT refine-only tensor keys.

    Returns the sorted key list if valid; raises ``ValueError`` if forbidden or
    missing structural keys are detected.
    """
    key_list = sorted(str(k) for k in keys)
    if not key_list:
        raise ValueError("checkpoint has no tensor keys")
    lowered = [k.lower() for k in key_list]
    for marker in _FORBIDDEN_KEY_MARKERS:
        bad = [k for k, lk in zip(key_list, lowered, strict=True) if marker in lk]
        if bad:
            raise ValueError(
                f"checkpoint failed {PORT_NAME} gate: unexpected {marker!r} tensor ({bad[0]})"
            )
    if prefix is not None:
        key_list = [k for k in key_list if k.startswith(prefix)]
        if not key_list:
            raise ValueError(f"checkpoint has no tensors under prefix {prefix!r}")
    for suffix in _REQUIRED_KEY_MARKERS:
        if not any(k.endswith(suffix) for k in key_list):
            raise ValueError(f"checkpoint missing expected refine tensor ending in {suffix!r}")
    return key_list


def remnant_parts(
    component_counts: Iterable[int],
    *,
    min_fraction: float = 0.005,
    min_faces: int = 100,
) -> list[int]:
    """Indices of mesh parts large enough to keep after dropping floating dust specks."""
    counts = [int(c) for c in component_counts]
    if not counts:
        return []
    largest = max(counts)
    threshold = max(min_faces, int(largest * min_fraction))
    kept = [i for i, c in enumerate(counts) if c >= threshold]
    if not kept:
        return [counts.index(largest)]
    return kept


def resolve_torch_paths(
    mode: str = DEFAULT_MODE,
    *,
    repo: Path = REPO,
    environ: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Locate the shared safetensors weight folders, honouring `ASSETFURNACE_MODELS`."""
    spec = get_mode(mode)
    env = os.environ if environ is None else environ
    root = _models_home.vendor_models(ROUTE_DIR, repo=repo, environ=env)
    model_dir = root / spec.weights_subdir
    encoder_dir = root / "dinov3-vith16plus"
    return {
        "root": root,
        "model_dir": model_dir,
        "checkpoint": model_dir / spec.checkpoint_name,
        "config": model_dir / f"shape_transformers_{spec.resolution}_config.json",
        "encoder_dir": encoder_dir,
    }


def missing_torch_requirements(
    mode: str = DEFAULT_MODE,
    *,
    repo: Path = REPO,
    environ: dict[str, str] | None = None,
) -> list[str]:
    """Return plain-English descriptions of missing files for the PyTorch route."""
    paths = resolve_torch_paths(mode, repo=repo, environ=environ)
    missing: list[str] = []
    if not paths["checkpoint"].is_file():
        flag = " --mode fast" if mode == "fast" else ""
        missing.append(
            f"Ultra detail {mode} weights not found ({paths['checkpoint']}). "
            f"Download them from Setup & Status or run: python scripts/bootstrap_ultra_detail.py{flag}"
        )
    if not paths["config"].is_file():
        missing.append(
            f"Ultra detail {mode} config not found ({paths['config']}). "
            "Re-run Setup & Status for Ultra detail."
        )
    if not (paths["encoder_dir"] / "model.safetensors").is_file():
        missing.append(
            f"DINOv3 ViT-H/16+ encoder not found ({paths['encoder_dir']}). "
            "Download Ultra detail from Setup & Status."
        )
    return missing


def choose_engine(platform_name: str, requested: str = "auto") -> EngineChoice:
    """Pick the best Ultra detail engine for this host."""
    req = requested.strip().lower()
    if req in {"mlx", "torch"}:
        return EngineChoice(engine=req, reason=f"requested explicitly (--engine {req})")
    if req != "auto":
        raise ValueError(f"unknown engine: {requested!r} (expected 'auto', 'mlx', or 'torch')")
    if platform_name == "apple-silicon":
        return EngineChoice(engine="mlx", reason="Apple Silicon unified memory")
    if platform_name == "nvidia":
        return EngineChoice(engine="torch", reason="NVIDIA CUDA bf16 SDPA")
    return EngineChoice(engine="torch", reason=f"fallback PyTorch backend for {platform_name}")


def build_torch_worker_argv(
    *,
    python_exe: Path | str,
    worker_script: Path | str,
    image_path: Path | str,
    mesh_path: Path | str,
    out_path: Path | str,
    model_dir: Path | str,
    encoder_dir: Path | str,
    mode: str = DEFAULT_MODE,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int = 2026,
    max_tokens: int = 180_000,
    target_faces: int = 0,
    window_size: int | None = None,
    decoder_chunk: int = BFG_CHUNK,
    device: str = "auto",
) -> list[str]:
    """Build subprocess argv for `scripts/afultradetail_torch_worker.py`."""
    spec = get_mode(mode)
    use_steps = spec.steps if steps is None else int(steps)
    use_cfg = spec.cfg if cfg is None else float(cfg)
    use_window = spec.window_size if window_size is None else int(window_size)
    if use_steps < 1:
        raise ValueError("steps must be at least 1")
    if use_cfg < 0:
        raise ValueError("cfg must be non-negative")
    if target_faces < 0:
        raise ValueError("target_faces must be non-negative")
    if decoder_chunk < 64:
        raise ValueError("decoder_chunk must be at least 64")

    return [
        str(python_exe),
        str(worker_script),
        "--model-dir", str(model_dir),
        "--encoder-dir", str(encoder_dir),
        "--image", str(image_path),
        "--mesh", str(mesh_path),
        "--res", str(spec.resolution),
        "--steps", str(use_steps),
        "--cfg", str(use_cfg),
        "--seed", str(int(seed)),
        "--max-tokens", str(int(max_tokens)),
        "--target-faces", str(int(target_faces)),
        "--window-size", str(use_window),
        "--decoder-chunk", str(int(decoder_chunk)),
        "--device", device,
        "--out", str(out_path),
    ]


def write_torch_sidecar(
    source_mesh: Path | str,
    output_glb: Path | str,
    *,
    mode: str,
    parameters: dict[str, Any],
) -> Path:
    """Write a provenance sidecar tagged with `afultradetail_torch`."""
    return write_sidecar(
        source_mesh,
        output_glb,
        mode=mode,
        parameters={"engine": PORT_NAME, "exports": list(TRIFORCE_EXPORTS), **parameters},
    )


__all__ = [
    "BFG_CHUNK",
    "CANONICAL_IDENTITY",
    "DEFAULT_MODE",
    "PORT_NAME",
    "PROVENANCE_BACKEND",
    "ROUTE_DIR",
    "TRIFORCE_EXPORTS",
    "EngineChoice",
    "build_torch_worker_argv",
    "choose_engine",
    "missing_torch_requirements",
    "remnant_parts",
    "resolve_torch_paths",
    "shibboleth_check",
    "write_torch_sidecar",
]
