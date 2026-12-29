#!/usr/bin/env python3
"""Install SAMPart3D (MIT + Apache-2.0) to split 3D models into selectable textured parts.

    python scripts/bootstrap_sampart3d.py          # says what it will fetch, then asks
    python scripts/bootstrap_sampart3d.py --yes    # non-interactive (the viewer passes this)
    python scripts/bootstrap_sampart3d.py --check  # exit 0 if installed, 1 if not

What it does, in order:
1. Clones `AssetFurnace/sampart3d-mac` (MIT) at a pinned commit into `vendor/sampart3d/`
   and clones upstream `Pointcept/SAMPart3D` (MIT) at a pinned commit into
   `vendor/sampart3d/SAMPart3D/`, applying the portable patch (no CUDA extensions to
   compile, no Blender required).
2. Creates a Python 3.11 venv in `vendor/sampart3d/.venv` with PyTorch, ModernGL, and
   Apple MLX on Apple Silicon (or the matching CUDA PyTorch build on NVIDIA).
3. Downloads the PTv3-object checkpoint (`yhyang-myron/SAMPart3D`, ~452 MB, MIT) and
   Meta's SAM ViT-Huge (`facebook/sam-vit-huge`, ~2.56 GB, Apache-2.0) into the shared
   Hugging Face cache, linking `ptv3-object.pth` into `vendor/sampart3d/ckpts/`.

Nothing is fetched without an explicit yes: AGENTS.md forbids weight downloads the user
has not chosen.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from image_to_3dlab import cuda_arch, host, models_home

RUNNER_REPO = "https://github.com/AssetFurnace/sampart3d-mac.git"
RUNNER_COMMIT = "d155983e12d52b9eefcdc787b387251606da003d"

UPSTREAM_REPO = "https://github.com/Pointcept/SAMPart3D.git"
UPSTREAM_COMMIT = "6a508d145be5cecd7e80bce6e4248ea7abbd71b7"

VENDOR = REPO / "vendor" / "sampart3d"
PYTHON_VERSION = "3.11"

PTV3_REPO = "yhyang-myron/SAMPart3D"
PTV3_FILE = "ptv3-object.pth"
PTV3_BYTES = 452_000_000

SAM_REPO = "facebook/sam-vit-huge"
SAM_BYTES = 2_560_000_000
WEIGHT_BYTES = PTV3_BYTES + SAM_BYTES

TORCH_PACKAGES = ("torch", "torchvision")
COMMON_PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "trimesh",
    "Pillow",
    "matplotlib",
    "addict",
    "timm",
    "transformers",
    "huggingface_hub",
    "opencv-python-headless",
    "einops",
    "yapf",
    "termcolor",
    "tensorboardX",
    "moderngl",
)
MAC_EXTRA_PACKAGES = ("mlx",)


def venv_python(root: Path = VENDOR) -> Path:
    return host.venv_python(root)


def torch_index(family: str, nvidia: bool, driver_cuda: tuple[int, int] | None) -> str | None:
    """PyTorch wheel index for this machine, or None to use PyPI."""
    if family == "macos" or not nvidia:
        return None
    if driver_cuda is None:
        return "https://download.pytorch.org/whl/cu124"
    major, minor = driver_cuda
    if (major, minor) >= (12, 8):
        return "https://download.pytorch.org/whl/cu128"
    if (major, minor) >= (12, 4):
        return "https://download.pytorch.org/whl/cu124"
    if (major, minor) >= (12, 1):
        return "https://download.pytorch.org/whl/cu121"
    return "https://download.pytorch.org/whl/cu118"


def this_machines_index() -> str | None:
    return torch_index(host.os_family(), host.has_nvidia_gpu(), host.driver_cuda_version())


def route_label(family: str, index: str | None) -> str:
    if family == "macos":
        return "Apple Silicon (MLX + Metal MPS + ModernGL), torch from PyPI"
    if index:
        return f"NVIDIA / CUDA (PyTorch CUDA + ModernGL, no compiling), torch from {index}"
    return "CPU fallback (PyTorch + ModernGL), torch from PyPI"


def nvidia_problem() -> str | None:
    if not host.has_nvidia_gpu():
        return None
    return cuda_arch.setup_problem(host.compute_capability(), cuda_arch.card_name())


def announcement(build: bool = True, weights: bool = True, route: str | None = None) -> str:
    lines = ["Split parts: SAMPart3D (MIT) + Meta SAM ViT-Huge (Apache-2.0)"]
    if route:
        lines.append(f"  route    {route}")
    if build:
        lines.append(f"  runner   {RUNNER_REPO} @ {RUNNER_COMMIT[:7]} -> {VENDOR.relative_to(REPO)}/")
        lines.append(f"  upstream {UPSTREAM_REPO} @ {UPSTREAM_COMMIT[:7]} -> {VENDOR.relative_to(REPO)}/SAMPart3D/")
        lines.append("  venv     Python 3.11 + PyTorch, ModernGL, transformers, trimesh (~2 GB)")
    if weights:
        lines.append(
            f"  weights  {PTV3_REPO} ({PTV3_FILE}, ~0.45 GB, MIT) + "
            f"{SAM_REPO} (~2.56 GB, Apache-2.0) = ~{WEIGHT_BYTES / 1e9:.1f} GB"
        )
    return "\n".join(lines)


def run(command: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd) if cwd else None, check=True)


def _clone_pinned(repo_url: str, commit: str, dest: Path, runner=run) -> None:
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        runner(["git", "clone", "--depth", "1", repo_url, str(dest)])
    current = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if current != commit:
        runner(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit])
        runner(["git", "-C", str(dest), "checkout", commit])


def apply_patch(root: Path = VENDOR, runner=run) -> None:
    """Apply patches/sampart3d-mps.patch inside vendor/sampart3d/SAMPart3D idempotently."""
    upstream_dir = root / "SAMPart3D"
    patch_file = root / "patches" / "sampart3d-mps.patch"
    if not patch_file.is_file():
        raise SystemExit(f"Missing SAMPart3D patch: {patch_file}")
    check = subprocess.run(
        ["git", "-C", str(upstream_dir), "apply", "--check", str(patch_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode == 0:
        runner(["git", "-C", str(upstream_dir), "apply", str(patch_file)])
        return
    reverse = subprocess.run(
        ["git", "-C", str(upstream_dir), "apply", "--reverse", "--check", str(patch_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if reverse.returncode == 0:
        print("SAMPart3D portable patch already applied.", flush=True)
        return
    raise SystemExit(
        f"Could not apply {patch_file.name} cleanly:\n{check.stderr or check.stdout}"
    )


def clone_all(root: Path = VENDOR, runner=run) -> None:
    _clone_pinned(RUNNER_REPO, RUNNER_COMMIT, root, runner=runner)
    _clone_pinned(UPSTREAM_REPO, UPSTREAM_COMMIT, root / "SAMPart3D", runner=runner)


def pip_commands(
    uv: str,
    python: Path,
    family: str,
    index: str | None,
) -> list[list[str]]:
    pip = [uv, "pip", "install", "--python", str(python)]
    torch_cmd = [*pip, *TORCH_PACKAGES, *(["--index-url", index] if index else [])]
    extra = [*COMMON_PACKAGES, *(MAC_EXTRA_PACKAGES if family == "macos" else ())]
    return [torch_cmd, [*pip, *extra]]


def install_packages(
    root: Path = VENDOR,
    runner=run,
    family: str | None = None,
    index: str | None = None,
) -> None:
    uv = host.find_uv()
    if uv is None:
        raise SystemExit("uv is required: https://docs.astral.sh/uv/")
    fam = host.os_family() if family is None else family
    idx = this_machines_index() if index is None else index
    if not venv_python(root).is_file():
        runner([uv, "venv", str(root / ".venv"), "--python", PYTHON_VERSION])
    for cmd in pip_commands(uv, venv_python(root), fam, idx):
        runner(cmd)


def link_checkpoint(cached_file: Path, root: Path = VENDOR) -> Path:
    """Link cached ptv3-object.pth into vendor/sampart3d/ckpts/ (Windows-safe fallback)."""
    target = root / "ckpts" / PTV3_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        target.unlink()
    try:
        target.symlink_to(cached_file)
    except OSError:
        try:
            target.hardlink_to(cached_file.resolve())
        except OSError:
            shutil.copy2(cached_file, target)
    return target


def install_weights(root: Path = VENDOR) -> None:
    models_home.apply()
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as missing:
        raise SystemExit("huggingface_hub is not installed. Run: uv sync") from missing

    print(f"\nFetching {PTV3_REPO}/{PTV3_FILE} (~0.45 GB, MIT)...", flush=True)
    cached = Path(hf_hub_download(repo_id=PTV3_REPO, filename=PTV3_FILE))
    linked = link_checkpoint(cached, root)
    print(f"  linked {linked}", flush=True)

    print(f"\nFetching {SAM_REPO} (~2.56 GB, Apache-2.0)...", flush=True)
    snapshot_download(
        repo_id=SAM_REPO,
        ignore_patterns=["*.msgpack", "*.h5", "tf_model*", "flax_model*"],
    )


def build_present(root: Path = VENDOR) -> bool:
    return (
        venv_python(root).is_file()
        and (root / "sampart3d_runner.py").is_file()
        and (root / "SAMPart3D" / "pointcept").is_dir()
    )


def weights_present(root: Path = VENDOR) -> bool:
    models_home.apply()
    ptv3_ok = (root / "ckpts" / PTV3_FILE).is_file()
    if not ptv3_ok:
        return False
    hf_hub = models_home.hf_home() / "hub" if hasattr(models_home, "hf_home") else None
    if hf_hub is None:
        import os
        hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    sam_dir = hf_hub / "models--facebook--sam-vit-huge" / "snapshots"
    return sam_dir.is_dir() and any(sam_dir.iterdir())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the confirmation. For the viewer and for scripts.",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Clone, patch and install packages; skip downloading weights.",
    )
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="Download weights only, assuming the code is already installed.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 if code and weights are installed, 1 if not.",
    )
    args = parser.parse_args(argv)

    if args.check:
        ok = build_present() and weights_present()
        print("Split parts (SAMPart3D) is installed." if ok else "Split parts (SAMPart3D) is not installed.")
        return 0 if ok else 1

    build = not args.weights_only
    weights = not args.build_only
    unsupported = nvidia_problem() if build else None
    if unsupported:
        print(
            f"\n{unsupported}\nSplit parts (SAMPart3D) cannot run on this GPU, so nothing was downloaded.",
            file=sys.stderr,
        )
        return 1

    family = host.os_family()
    index = this_machines_index() if build else None
    route = route_label(family, index) if build else None
    print(announcement(build=build, weights=weights, route=route))

    if not args.yes:
        if not sys.stdin or not sys.stdin.isatty():
            print("Refusing to download without --yes when there is nobody to ask.")
            return 1
        if input("Continue? [y/N] ").strip().lower() not in {"y", "yes"}:
            print("Nothing downloaded.")
            return 1

    if build:
        clone_all()
        apply_patch()
        install_packages(family=family, index=index)
    if weights:
        install_weights()
    print("\nDone. Open Studio and pick Split parts on any 3D model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
