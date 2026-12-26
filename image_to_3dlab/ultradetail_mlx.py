"""Pure helpers for the Apple Silicon Ultra detail (Direct3D-V3 1.1 MLX) route.

No `mlx` import here: the model runs inside the isolated venv created by
`scripts/bootstrap_ultra_detail.py` (`vendor/direct3d-v3-mlx/.venv`). Everything in this
module — mode presets, weight discovery via `models_home`, argv construction, and
provenance checks — is importable and unit-tested without weights or a GPU.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from image_to_3dlab import host as _host
from image_to_3dlab import models_home as _models_home
from image_to_3dlab.provenance import (
    validate_run_policy,
    write_derived_sidecar,
    write_provenance,
)

REPO = Path(__file__).resolve().parents[1]
ROUTE_DIR = "ultra-detail"
MLX_HOME = REPO / "vendor" / "direct3d-v3-mlx"
PROVENANCE_BACKEND = "ultra-detail"
CANONICAL_IDENTITY = "wushuang98/Direct3D-V3-1.1"


@dataclass(frozen=True)
class UltraDetailMode:
    name: str
    label: str
    resolution: int
    steps: int
    window_size: int  # 0 = model default
    cfg: float
    bf16_rope: bool
    weights_subdir: str
    checkpoint_name: str
    hint: str


MODES: dict[str, UltraDetailMode] = {
    "fast": UltraDetailMode(
        name="fast",
        label="Fast",
        resolution=512,
        steps=15,
        window_size=0,
        cfg=4.0,
        bf16_rope=True,
        weights_subdir="mlx-512",
        checkpoint_name="shape_transformers_512.safetensors",
        hint="Quick pass for previews (~1 min on Mac). May smooth finer details on the back.",
    ),
    "best": UltraDetailMode(
        name="best",
        label="Best",
        resolution=1024,
        steps=15,
        window_size=32,
        cfg=4.0,
        bf16_rope=True,
        weights_subdir="mlx-1024",
        checkpoint_name="shape_transformers_1024.safetensors",
        hint="Sharpest carving front and back (~4-8 min on Mac). Recommended for final exports.",
    ),
}

DEFAULT_MODE = "best"


def get_mode(name: str = DEFAULT_MODE) -> UltraDetailMode:
    """Return the preset for ``name`` (``fast`` or ``best``)."""
    key = name.strip().lower()
    if key not in MODES:
        raise ValueError(f"unknown Ultra detail mode: {name!r} (expected one of {tuple(MODES)})")
    return MODES[key]


def surface_package(mlx_home: Path = MLX_HOME) -> Path:
    """scikit-image inside the MLX venv, which the first setup script (v0.8.0) left out.

    Without it a sculpt cannot start, so Setup & Status treats its absence as "not
    installed" and offers the setup that adds it.
    """
    return mlx_home / ".venv" / "lib" / "python3.11" / "site-packages" / "skimage"


def resolve_paths(
    mode: str = DEFAULT_MODE,
    *,
    repo: Path = REPO,
    environ: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Locate the weight folders and MLX venv, honouring `ASSETFURNACE_MODELS`."""
    spec = get_mode(mode)
    env = os.environ if environ is None else environ
    root = _models_home.vendor_models(ROUTE_DIR, repo=repo, environ=env)
    mlx_home = repo / "vendor" / "direct3d-v3-mlx"
    model_dir = root / spec.weights_subdir
    encoder_dir = root / "dinov3-vith16plus"
    return {
        "root": root,
        "model_dir": model_dir,
        "checkpoint": model_dir / spec.checkpoint_name,
        "encoder_dir": encoder_dir,
        "mlx_home": mlx_home,
        "venv_python": _host.venv_python(mlx_home),
    }


def missing_requirements(
    mode: str = DEFAULT_MODE,
    *,
    repo: Path = REPO,
    environ: dict[str, str] | None = None,
) -> list[str]:
    """Return plain-English descriptions of anything missing before a run can start."""
    paths = resolve_paths(mode, repo=repo, environ=environ)
    missing: list[str] = []
    if not paths["venv_python"].is_file():
        missing.append(
            f"Ultra detail MLX runtime not found ({paths['venv_python']}). "
            "Install it from Setup & Status or run: python scripts/bootstrap_ultra_detail.py"
        )
    elif not surface_package(paths["mlx_home"]).is_dir():
        missing.append(
            "Ultra detail is missing a package (scikit-image). Run its setup again from "
            "Setup & Status, or run: python scripts/bootstrap_ultra_detail.py"
        )
    if not paths["checkpoint"].is_file():
        flag = " --mode fast" if mode == "fast" else ""
        missing.append(
            f"Ultra detail {mode} weights not found ({paths['checkpoint']}). "
            f"Download them from Setup & Status or run: python scripts/bootstrap_ultra_detail.py{flag}"
        )
    if not (paths["encoder_dir"] / "model.safetensors").is_file():
        missing.append(
            f"DINOv3 ViT-H/16+ encoder not found ({paths['encoder_dir']}). "
            "Download Ultra detail from Setup & Status."
        )
    return missing


def build_worker_argv(
    *,
    venv_python: Path | str,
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
) -> list[str]:
    """Build the subprocess argv for ``scripts/ultra_detail_mlx_worker.py``."""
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

    argv = [
        str(venv_python),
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
        "--out", str(out_path),
    ]
    if spec.bf16_rope:
        argv.append("--bf16-rope")
    return argv


def check_policy(
    *,
    use_case: str = "game",
    distribution: str = "worldwide",
    allow_conditional: bool = False,
    commercial_intent: bool = True,
):
    """Gate every Ultra detail run through the shared licence policy."""
    return validate_run_policy(
        PROVENANCE_BACKEND,
        use_case=use_case,
        distribution=distribution,
        allow_conditional=allow_conditional,
        model_identity=CANONICAL_IDENTITY,
        commercial_intent=commercial_intent,
    )


def write_sidecar(
    source_mesh: Path | str,
    output_glb: Path | str,
    *,
    mode: str,
    parameters: dict[str, Any],
) -> Path:
    """Write a ``.provenance.json`` sidecar inheriting any input model's restrictions."""
    spec = get_mode(mode)
    profile = check_policy()
    out_path = Path(output_glb)
    src_path = Path(source_mesh)
    sidecar_path = out_path.with_suffix(".provenance.json")

    base_sidecar = src_path.with_suffix(".provenance.json")
    if base_sidecar.is_file():
        derived_path = write_derived_sidecar(
            src_path,
            out_path,
            operation=f"ultra-detail:{spec.name}",
        )
        derived = json.loads(derived_path.read_text(encoding="utf-8"))
        derived["ultra_detail"] = {
            "backend": PROVENANCE_BACKEND,
            "model_identity": CANONICAL_IDENTITY,
            "mode": spec.name,
            "resolution": spec.resolution,
            "license_name": profile.license_name,
            "license_url": profile.license_url,
            **parameters,
        }
        return write_provenance(derived_path, derived, atomic=True)

    record = {
        "schema_version": 1,
        "backend": PROVENANCE_BACKEND,
        "model": {
            "identity": CANONICAL_IDENTITY,
            "route": f"ultra-detail-mlx-{spec.name}",
        },
        "license": {
            "name": profile.license_name,
            "url": profile.license_url,
            "conditions": list(profile.conditions),
            "classification": profile.classification,
        },
        "parameters": {"mode": spec.name, "resolution": spec.resolution, **parameters},
        "output": {
            "path": str(out_path),
            "classification": profile.classification,
        },
    }
    return write_provenance(sidecar_path, record, atomic=True)
