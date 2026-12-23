"""Studio API helpers for Ultra detail refinement and 3D print export.

Follows the repo's path-safety and job-manager conventions:

* Every file argument is an `output/`-relative string resolved via `model_info_api.resolve`
  so requests can never read or write outside `output/`.
* Long-running Ultra detail runs execute as a subprocess inside a process group so
  Cancel terminates everything cleanly (`image_to_3dlab.processes`).
* Progress is parsed from the worker's structured log lines (`[voxelize]`, `[step] i/n`,
  `[mc]`, `[done]`).
"""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "viewer") not in sys.path:
    sys.path.insert(0, str(REPO / "viewer"))

import model_info_api

from image_to_3dlab import afultradetail_torch as aft
from image_to_3dlab import host as _host
from image_to_3dlab import processes
from image_to_3dlab import ultradetail_mlx as ud

PRINT_FORMATS = ("3mf", "stl")
MIN_HEIGHT_MM = 5.0
MAX_HEIGHT_MM = 1000.0
MIN_BAKE_FACES = 1_000
MAX_BAKE_FACES = 500_000
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
STEP_RE = re.compile(r"\[step\]\s*(\d+)/(\d+)")
TERMINAL = {"done", "error", "cancelled"}
GENERIC_ERRORS = {"Ultra detail run failed.", "Blender bake failed.", "Pixel Match failed."}


def status_payload() -> dict[str, Any]:
    """Readiness for the Studio Ultra detail panel."""
    plat = _host.host_platform()
    choice = aft.choose_engine(plat)
    if choice.engine == "mlx":
        best_missing = ud.missing_requirements("best")
        fast_missing = ud.missing_requirements("fast")
    else:
        best_missing = aft.missing_torch_requirements("best")
        fast_missing = aft.missing_torch_requirements("fast")
    return {
        "platform": plat,
        "engine": choice.engine,
        "supported": plat in {_host.APPLE, _host.NVIDIA},
        "best_ready": len(best_missing) == 0,
        "fast_ready": len(fast_missing) == 0,
        "best_missing": best_missing,
        "fast_missing": fast_missing,
        "modes": [
            {"id": m.name, "label": m.label, "hint": m.hint, "resolution": m.resolution, "steps": m.steps}
            for m in (ud.MODES["fast"], ud.MODES["best"])
        ],
        "exports": list(aft.TRIFORCE_EXPORTS),
    }


def export_3dprint(
    output_root: Path,
    relative: str,
    *,
    fmt: str = "3mf",
    height_mm: float = 150.0,
) -> dict[str, Any]:
    """Write a cleaned, Z-up, millimetre-scaled `.3MF` or `.STL` beside the model."""
    fmt_clean = str(fmt).lower().lstrip(".")
    if fmt_clean not in PRINT_FORMATS:
        raise ValueError(f"format must be one of {PRINT_FORMATS}")
    height = float(height_mm)
    if not (MIN_HEIGHT_MM <= height <= MAX_HEIGHT_MM):
        raise ValueError(f"height_mm must be between {MIN_HEIGHT_MM:g} and {MAX_HEIGHT_MM:g}")

    src = model_info_api.resolve(output_root, relative)
    height_tag = f"{height:g}mm"
    dest = src.with_name(f"{src.stem}_3dprint_{height_tag}.{fmt_clean}")

    try:
        from image_to_3dlab.print_export import export_for_3dprint
    except ImportError as exc:
        raise RuntimeError(
            "3D print export helper (image_to_3dlab/print_export.py) is not available on this branch yet."
        ) from exc

    report = export_for_3dprint(src, dest, height_mm=height, fmt=fmt_clean)
    data = report.to_dict()
    data["file"] = dest.relative_to(output_root.resolve()).as_posix()
    return data


def parse_progress_line(line: str) -> tuple[str, int] | None:
    """Map one worker log line to `(phase, overall_pct)` or None."""
    text = line.strip()
    if "[encoder]" in text:
        return ("Preparing image", 5)
    if "[load]" in text:
        return ("Loading model", 10)
    if "[voxelize]" in text or "[bonfire_cache]" in text:
        return ("Preparing surface", 15)
    match = STEP_RE.search(text)
    if match:
        cur, total = int(match.group(1)), max(1, int(match.group(2)))
        pct = 15 + int(75 * min(cur, total) / total)
        return (f"Carving detail ({cur}/{total})", pct)
    if "[mc]" in text:
        return ("Building mesh", 94)
    if "[done]" in text:
        return ("Finishing", 99)
    if text.startswith("[matte]"):
        return ("Preparing image", 5)
    if text.startswith("[paint]"):
        return ("Painting vertex colours", 55)
    if text.startswith("prep  :"):
        return ("Preparing low-poly mesh", 35)
    if text.startswith("baked :"):
        return ("Baked textures & normals", 80)
    if text.startswith("final :"):
        return ("Finishing", 99)
    if "Align" in text or "xatlas" in text:
        return ("Preparing low-poly mesh", 20)
    if "Baking" in text or "Fra:1" in text or "Cycles" in text:
        return ("Baking textures & normals", 55)
    if "pixelmatch" in text.lower() or "photo_paint" in text.lower():
        return ("Matching front & back photos", 85)
    return None


class UltraDetailJob:
    def __init__(self, job_id: str, mode: str, source_file: str, output_file: str, command: list[str]):
        self.id = job_id
        self.mode = mode
        self.source_file = source_file
        self.output_file = output_file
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
                "mode": self.mode,
                "source_file": self.source_file,
                "output_file": self.output_file,
                "status": self.status,
                "phase": self.phase,
                "overall_pct": self.pct,
                "elapsed_seconds": round(elapsed, 1),
                "error": self.error,
                "log_tail": list(self.log)[-20:],
            }


class UltraDetailJobManager:
    """Runs one Ultra detail refinement job at a time."""

    def __init__(self, output_root: Path):
        self.output_root = output_root
        self.jobs: dict[str, UltraDetailJob] = {}
        self.lock = threading.Lock()

    def active(self) -> UltraDetailJob | None:
        with self.lock:
            return next((j for j in self.jobs.values() if j.status not in TERMINAL), None)

    def start(
        self,
        *,
        file: str,
        image: str,
        mode: str = "best",
        cull: bool = True,
    ) -> UltraDetailJob:
        if self.active() is not None:
            raise RuntimeError("An Ultra detail run is already in progress.")
        spec = ud.get_mode(mode)
        mesh_path = model_info_api.resolve(self.output_root, file)
        image_path = model_info_api.resolve(self.output_root, image)
        out_path = mesh_path.with_name(f"{mesh_path.stem}_ultradetail_{spec.name}.glb")
        script = REPO / "scripts" / "ultra_detail_generate.py"
        cmd = [
            sys.executable, str(script),
            "--mesh", str(mesh_path),
            "--image", str(image_path),
            "--out", str(out_path),
            "--mode", spec.name,
        ]
        if cull:
            cmd.append("--cull")

        job_id = uuid.uuid4().hex
        rel_out = out_path.relative_to(self.output_root.resolve()).as_posix()
        job = UltraDetailJob(job_id, spec.name, file, rel_out, cmd)
        with self.lock:
            self.jobs[job_id] = job
        thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        thread.start()
        return job

    def start_bake(
        self,
        *,
        file: str,
        ref: str,
        target_faces: int = 40_000,
        pixel_match: bool = True,
    ) -> UltraDetailJob:
        if self.active() is not None:
            raise RuntimeError("An Ultra detail run is already in progress.")
        faces = int(target_faces)
        if not (MIN_BAKE_FACES <= faces <= MAX_BAKE_FACES):
            raise ValueError(f"target_faces must be between {MIN_BAKE_FACES:,} and {MAX_BAKE_FACES:,}")
        bake_script = REPO / "scripts" / "bake_highdetail.py"
        if not bake_script.is_file():
            raise FileNotFoundError(
                "High-detail bake helper (scripts/bake_highdetail.py) is not available on this branch yet."
            )
        high_path = model_info_api.resolve(self.output_root, file)
        ref_path = model_info_api.resolve(self.output_root, ref)
        out_dir = high_path.with_name(f"{high_path.stem}_baked")
        cmd = [
            sys.executable, str(bake_script),
            "--high", str(high_path),
            "--ref", str(ref_path),
            "--out", str(out_dir),
            "--target-faces", str(faces),
        ]
        views_dir = ref_path.with_suffix(".svviews")
        use_views = bool(pixel_match) and views_dir.is_dir()
        if use_views:
            cmd.extend(["--views", str(views_dir)])
        out_path = out_dir / ("baked_pixelmatch.glb" if use_views else "baked.glb")

        job_id = uuid.uuid4().hex
        rel_out = out_path.relative_to(self.output_root.resolve()).as_posix()
        job = UltraDetailJob(job_id, "bake", file, rel_out, cmd)
        with self.lock:
            self.jobs[job_id] = job
        thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        thread.start()
        return job

    def start_vertex_paint(
        self,
        *,
        file: str,
        ref: str,
    ) -> UltraDetailJob:
        if self.active() is not None:
            raise RuntimeError("An Ultra detail run is already in progress.")
        high_path = model_info_api.resolve(self.output_root, file)
        ref_path = model_info_api.resolve(self.output_root, ref)
        out_path = high_path.with_name(f"{high_path.stem}_painted.glb")
        script = REPO / "scripts" / "paint_vertex_colors.py"
        cmd = [
            sys.executable, str(script),
            "--high", str(high_path),
            "--ref", str(ref_path),
            "--out", str(out_path),
        ]
        views_dir = ref_path.with_suffix(".svviews")
        if views_dir.is_dir():
            cmd.extend(["--views", str(views_dir)])
        job_id = uuid.uuid4().hex
        rel_out = out_path.relative_to(self.output_root.resolve()).as_posix()
        job = UltraDetailJob(job_id, "vertex_paint", file, rel_out, cmd)
        with self.lock:
            self.jobs[job_id] = job
        thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        thread.start()
        return job

    def _run(self, job: UltraDetailJob) -> None:
        with job.lock:
            if job.cancelled:
                job.status = "cancelled"
                job.finished = time.monotonic()
                return
            job.status = "running"
            job.phase = "Starting"
            try:
                job.process = subprocess.Popen(
                    job.command,
                    cwd=str(REPO),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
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
                useful = [line for line in job.log if line.strip() not in GENERIC_ERRORS]
                job.error = useful[-1] if useful else (job.log[-1] if job.log else f"exit code {rc}")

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
