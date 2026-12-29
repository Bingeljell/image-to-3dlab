"""Studio API helpers for SAMPart3D part segmentation and fast re-clustering.

Follows the repo's path-safety and job-manager conventions:

* Every file argument is an `output/`-relative string resolved via `model_info_api.resolve`
  so requests can never read or write outside `output/`.
* Long-running segmentation and re-cluster runs execute as a subprocess inside a process
  group so Cancel terminates everything cleanly (`image_to_3dlab.processes`).
* Progress is parsed from `sampart3d_runner.py` log lines (`[1/4]` .. `[4/4]`, `iter`, `Done`).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "viewer") not in sys.path:
    sys.path.insert(0, str(REPO / "viewer"))

import backend_catalog
import model_info_api

from image_to_3dlab import host as _host
from image_to_3dlab import models_home, processes

VENDOR_DIR = REPO / "vendor" / "sampart3d"
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SAM_VIEW_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
ITER_RE = re.compile(r"\b(?:iter|step)\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
SCALE_FILE_RE = re.compile(r"^parts_([0-9]+(?:\.[0-9]+)?)\.glb$")
TERMINAL = {"done", "error", "cancelled"}
DEFAULT_SCALES = (0.0, 0.5, 1.0)
MESH_SUFFIXES = {".glb", ".obj", ".ply"}
MIN_SCALE = 0.0
MAX_SCALE = 2.0
MIN_ITERS = 50
MAX_ITERS = 2000


def runner_python(vendor: Path = VENDOR_DIR) -> Path:
    return _host.venv_python(vendor)


def runner_script(vendor: Path = VENDOR_DIR) -> Path:
    return vendor / "sampart3d_runner.py"


def installed(vendor: Path = VENDOR_DIR) -> bool:
    return (
        runner_python(vendor).is_file()
        and runner_script(vendor).is_file()
        and (vendor / "SAMPart3D" / "pointcept").is_dir()
    )


def status_payload(active_job: PartsJob | None = None) -> dict[str, Any]:
    """Readiness for the Studio Split parts step, plus any currently running job."""
    plat = _host.host_platform()
    info = backend_catalog.readiness("sampart3d", host=plat) or {}
    return {
        "platform": plat,
        "supported": bool(info.get("supported_here", plat in {_host.APPLE, _host.NVIDIA})),
        "installed": installed(),
        "ready": bool(info.get("ready", False)),
        "missing_weights": list(info.get("missing_weights") or []),
        "warning": info.get("warning"),
        "platform_note": info.get("platform_note"),
        "default_scales": list(DEFAULT_SCALES),
        "active_job": active_job.payload() if active_job is not None else None,
    }


def parts_dir_for(mesh_path: Path) -> Path:
    """Folder beside the model holding its SAMPart3D checkpoint and split GLBs."""
    return mesh_path.with_name(f"{mesh_path.stem}_parts")


def _format_scale(scale: float) -> str:
    return f"{float(scale):.1f}" if float(scale).is_integer() else f"{float(scale):g}"


def _read_part_counts(parts_dir: Path) -> dict[str, int]:
    """Read per-scale part counts from timing.json when available."""
    timing_file = parts_dir / "timing.json"
    if not timing_file.is_file():
        return {}
    try:
        data = json.loads(timing_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    scales = data.get("scales")
    if not isinstance(scales, dict):
        return {}
    counts: dict[str, int] = {}
    for key, entry in scales.items():
        if isinstance(entry, dict) and isinstance(entry.get("num_parts"), int):
            counts[str(key)] = entry["num_parts"]
    return counts


def _count_parts_from_npy(npy_path: Path) -> int | None:
    """Count unique part IDs directly from a saved mesh_<scale>.npy label array."""
    if not npy_path.is_file():
        return None
    try:
        import numpy as np

        labels = np.load(str(npy_path))
        return int(len(np.unique(labels)))
    except Exception:
        return None


def discover_parts(model_file: Path | None, rel: Callable[[Path], str]) -> dict[str, Any] | None:
    """Find existing SAMPart3D split outputs beside `model_file`, or None if unsplit."""
    if model_file is None:
        return None
    pdir = parts_dir_for(model_file)
    results_dir = pdir / "results"
    if not results_dir.is_dir():
        return None
    counts = _read_part_counts(pdir)
    scales: list[dict[str, Any]] = []
    for glb in sorted(results_dir.glob("parts_*.glb")):
        match = SCALE_FILE_RE.match(glb.name)
        if not match:
            continue
        label = match.group(1)
        scale_val = float(label)
        colored = results_dir / f"mesh_{label}.glb"
        npy = results_dir / f"mesh_{label}.npy"
        count = (
            counts.get(label)
            or counts.get(f"{scale_val:g}")
            or counts.get(f"{scale_val:.1f}")
            or _count_parts_from_npy(npy)
        )
        scales.append({
            "scale": scale_val,
            "label": label,
            "parts_glb": rel(glb),
            "colored_glb": rel(colored) if colored.is_file() else None,
            "count": count,
        })
    if not scales:
        return None
    scales.sort(key=lambda item: item["scale"])
    # Prefer balanced scale 0.5 when present, otherwise the finest available split.
    preferred = next((s for s in scales if abs(s["scale"] - 0.5) < 1e-6), scales[0])
    return {
        "dir": rel(pdir),
        "source": rel(model_file),
        "has_mlp": (pdir / "model" / "mlp.pth").is_file(),
        "scales": scales,
        "parts_glb": preferred["parts_glb"],
        "colored_glb": preferred["colored_glb"],
        "default_scale": preferred["scale"],
    }


def parse_progress_line(line: str) -> tuple[str, int] | None:
    """Map one `sampart3d_runner.py` log line to `(phase, overall_pct)` or None."""
    text = line.strip()
    if "[1/4]" in text or "Rendering 16" in text:
        return ("Rendering 16 views", 5)
    if "[2/4]" in text or "Running SAM" in text:
        return ("Finding 2D part masks", 12)
    if "SAM" in text and "view" in text.lower():
        match = SAM_VIEW_RE.search(text)
        if match:
            cur, total = int(match.group(1)), max(1, int(match.group(2)))
            pct = 12 + int(43 * min(cur, total) / total)
            return (f"Finding 2D part masks ({cur}/{total})", pct)
    if "[3/4]" in text or "PTv3" in text:
        return ("Building 3D part field", 56)
    iter_match = ITER_RE.search(text)
    if iter_match:
        cur, total = int(iter_match.group(1)), max(1, int(iter_match.group(2)))
        pct = 58 + int(27 * min(cur, total) / total)
        return (f"Learning parts ({cur}/{total})", pct)
    if "[4/4]" in text or "Clustering" in text or "Re-clustering" in text:
        return ("Grouping parts & exporting GLB", 88)
    if "parts_" in text and ".glb" in text:
        return ("Exporting split parts", 94)
    if text.startswith("Done in"):
        return ("Finishing", 99)
    return None


def validate_scales(raw_scales: Any) -> list[float]:
    """Validate 1..6 granularity scales in [0.0, 2.0]."""
    if raw_scales is None:
        return list(DEFAULT_SCALES)
    if isinstance(raw_scales, (int, float)):
        raw_list = [raw_scales]
    elif isinstance(raw_scales, (list, tuple)):
        raw_list = list(raw_scales)
    else:
        raise ValueError("scales must be a list of numbers between 0.0 and 2.0")
    if not (1 <= len(raw_list) <= 6):
        raise ValueError("provide between 1 and 6 scales")
    out: list[float] = []
    for item in raw_list:
        val = float(item)
        if not math.isfinite(val) or not (MIN_SCALE <= val <= MAX_SCALE):
            raise ValueError(f"each scale must be between {MIN_SCALE:g} and {MAX_SCALE:g}")
        out.append(round(val, 3))
    return out


def _resolve_mesh(output_root: Path, relative: str) -> Path:
    mesh_path = model_info_api.resolve(output_root, relative)
    if mesh_path.suffix.lower() not in MESH_SUFFIXES:
        raise ValueError("file must be a .glb, .obj, or .ply mesh")
    return mesh_path


class PartsJob:
    def __init__(
        self,
        job_id: str,
        kind: str,
        source_file: str,
        output_dir: str,
        scales: list[float],
        command: list[str],
    ):
        self.id = job_id
        self.kind = kind
        self.source_file = source_file
        self.output_dir = output_dir
        self.scales = scales
        self.command = command
        self.status = "queued"
        self.phase = "Queued"
        self.pct = 0
        self.error: str | None = None
        self.started = time.monotonic()
        self.finished: float | None = None
        self.log: deque[str] = deque(maxlen=200)
        self.process: subprocess.Popen[bytes] | None = None
        self.cancelled = False
        self.lock = threading.Lock()

    def payload(self) -> dict[str, Any]:
        with self.lock:
            elapsed = (self.finished or time.monotonic()) - self.started
            return {
                "job_id": self.id,
                "kind": self.kind,
                "source_file": self.source_file,
                "output_dir": self.output_dir,
                "scales": list(self.scales),
                "status": self.status,
                "phase": self.phase,
                "overall_pct": self.pct,
                "elapsed_seconds": round(elapsed, 1),
                "error": self.error,
                "log_tail": list(self.log)[-20:],
            }


class PartsJobManager:
    """Runs one Split parts (or re-cluster) job at a time."""

    def __init__(self, output_root: Path, vendor_dir: Path = VENDOR_DIR):
        self.output_root = output_root
        self.vendor_dir = vendor_dir
        self.jobs: dict[str, PartsJob] = {}
        self.lock = threading.Lock()

    def active(self) -> PartsJob | None:
        with self.lock:
            return next((j for j in self.jobs.values() if j.status not in TERMINAL), None)

    def _require_installed(self) -> tuple[Path, Path]:
        py = runner_python(self.vendor_dir)
        script = runner_script(self.vendor_dir)
        if not (py.is_file() and script.is_file() and (self.vendor_dir / "SAMPart3D" / "pointcept").is_dir()):
            raise FileNotFoundError(
                "Split parts (SAMPart3D) is not installed yet. Install it from Setup & Status."
            )
        return py, script

    def start(
        self,
        *,
        file: str,
        scales: Any = None,
        iters: int = 500,
        fast: bool = True,
        force: bool = False,
    ) -> PartsJob:
        if self.active() is not None:
            raise RuntimeError("A Split parts job is already running.")
        py, script = self._require_installed()
        scale_list = validate_scales(scales)
        iters_int = int(iters)
        if not (MIN_ITERS <= iters_int <= MAX_ITERS):
            raise ValueError(f"iters must be between {MIN_ITERS} and {MAX_ITERS}")

        mesh_path = _resolve_mesh(self.output_root, file)
        out_dir = parts_dir_for(mesh_path)
        ckpts_dir = self.vendor_dir / "ckpts"

        # If this exact mesh already has a trained MLP checkpoint, reuse it via --recluster
        # (~30s) instead of repeating 3.5+ minutes of SAM + MLX training unless force=True.
        mlp_ckpt = out_dir / "model" / "mlp.pth"
        reuse_mlp = (
            not force
            and mlp_ckpt.is_file()
            and mlp_ckpt.stat().st_mtime >= mesh_path.stat().st_mtime
        )
        if reuse_mlp:
            cmd = [
                str(py),
                str(script),
                "--recluster",
                "--out",
                str(out_dir),
                "--scales",
                *[_format_scale(s) for s in scale_list],
            ]
            kind = "recluster"
        else:
            cmd = [
                str(py),
                str(script),
                str(mesh_path),
                "--out",
                str(out_dir),
                "--weights-dir",
                str(ckpts_dir),
                "--iters",
                str(iters_int),
                "--scales",
                *[_format_scale(s) for s in scale_list],
            ]
            if fast:
                cmd.append("--fast")
            kind = "split"

        job_id = uuid.uuid4().hex
        rel_dir = out_dir.relative_to(self.output_root.resolve()).as_posix()
        job = PartsJob(job_id, kind, file, rel_dir, scale_list, cmd)
        with self.lock:
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def start_recluster(
        self,
        *,
        file: str,
        scale: float,
    ) -> PartsJob:
        if self.active() is not None:
            raise RuntimeError("A Split parts job is already running.")
        py, script = self._require_installed()
        scale_list = validate_scales([scale])

        mesh_path = _resolve_mesh(self.output_root, file)
        out_dir = parts_dir_for(mesh_path)
        if not (out_dir / "model" / "mlp.pth").is_file():
            raise ValueError("Split this model once before re-splitting at a new detail level.")

        cmd = [
            str(py),
            str(script),
            "--recluster",
            "--out",
            str(out_dir),
            "--scales",
            _format_scale(scale_list[0]),
        ]

        job_id = uuid.uuid4().hex
        rel_dir = out_dir.relative_to(self.output_root.resolve()).as_posix()
        job = PartsJob(job_id, "recluster", file, rel_dir, scale_list, cmd)
        with self.lock:
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: PartsJob) -> None:
        models_home.apply()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        with job.lock:
            if job.cancelled:
                job.status = "cancelled"
                job.finished = time.monotonic()
                return
            job.status = "running"
            job.phase = "Re-splitting parts" if job.kind == "recluster" else "Starting SAMPart3D"
            job.pct = 10 if job.kind == "recluster" else 2
            try:
                job.process = subprocess.Popen(
                    job.command,
                    cwd=str(self.vendor_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=env,
                    **processes.group_popen_kwargs(),
                )
            except OSError as exc:
                job.status = "error"
                job.error = str(exc)
                job.finished = time.monotonic()
                return

        assert job.process is not None and job.process.stdout is not None
        for raw in iter(job.process.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if not line:
                continue
            parsed = parse_progress_line(line)
            with job.lock:
                job.log.append(line)
                if parsed is not None:
                    job.phase, job.pct = parsed
        rc = job.process.wait()
        with job.lock:
            job.finished = time.monotonic()
            if job.cancelled:
                job.status = "cancelled"
                job.phase = "Cancelled"
            elif rc == 0:
                job.status = "done"
                job.phase = "Done"
                job.pct = 100
            else:
                job.status = "error"
                job.phase = "Failed"
                job.error = job.log[-1] if job.log else f"exit code {rc}"

    def status(self, job_id: str) -> dict[str, Any]:
        if not JOB_ID_RE.fullmatch(job_id):
            raise KeyError("invalid job id")
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise KeyError("unknown job id")
        return job.payload()

    def cancel(self, job_id: str) -> dict[str, Any]:
        if not JOB_ID_RE.fullmatch(job_id):
            raise KeyError("invalid job id")
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise KeyError("unknown job id")
        with job.lock:
            job.cancelled = True
            proc = job.process
        if proc is not None and proc.poll() is None:
            processes.terminate_group(proc.pid)
        return job.payload()

    def terminate_active(self) -> None:
        job = self.active()
        if job is not None:
            self.cancel(job.id)
