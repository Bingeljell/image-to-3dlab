"""Unit tests for viewer/parts_api.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "viewer"))

import parts_api


def test_parse_progress_line_covers_all_stages():
    assert parts_api.parse_progress_line("[1/4] Rendering 16 views...") == ("Rendering 16 views", 5)
    assert parts_api.parse_progress_line("[2/4] Running SAM on 16 views") == ("Finding 2D part masks", 12)
    phase, pct = parts_api.parse_progress_line("SAM views: 8/16")
    assert "8/16" in phase and 25 < pct < 50
    assert parts_api.parse_progress_line("[3/4] Running PTv3 + MLP") == ("Building 3D part field", 56)
    phase, pct = parts_api.parse_progress_line("  iter 250/500 loss=0.05")
    assert "250/500" in phase and 65 < pct < 80
    assert parts_api.parse_progress_line("[4/4] Clustering scales") == ("Grouping parts & exporting GLB", 88)
    assert parts_api.parse_progress_line("Done in 198.4s!") == ("Finishing", 99)
    assert parts_api.parse_progress_line("unrelated noise") is None


def test_validate_scales_checks_bounds():
    assert parts_api.validate_scales(None) == [0.0, 0.5, 1.0]
    assert parts_api.validate_scales([0.0, 0.75]) == [0.0, 0.75]
    with pytest.raises(ValueError):
        parts_api.validate_scales([])
    with pytest.raises(ValueError):
        parts_api.validate_scales([-0.1])
    with pytest.raises(ValueError):
        parts_api.validate_scales([2.5])
    with pytest.raises(ValueError):
        parts_api.validate_scales([float("nan")])
    with pytest.raises(ValueError):
        parts_api.validate_scales([float("inf")])


def test_start_rejects_path_traversal_and_non_mesh(tmp_path):
    vendor = tmp_path / "vendor"
    py = parts_api.runner_python(vendor)
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    (vendor / "sampart3d_runner.py").write_text("", encoding="utf-8")
    (vendor / "SAMPart3D" / "pointcept").mkdir(parents=True)

    out_root = tmp_path / "output"
    out_root.mkdir()
    (out_root / "note.txt").write_text("hi", encoding="utf-8")
    mgr = parts_api.PartsJobManager(out_root, vendor_dir=vendor)

    with pytest.raises(ValueError):
        mgr.start(file="../outside.glb")
    with pytest.raises(ValueError, match=r"\.glb"):
        mgr.start(file="note.txt")


def test_discover_parts_reads_scales_and_timing(tmp_path):
    model = tmp_path / "hero__pixal3d__2026" / "hero.glb"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"glb")
    pdir = parts_api.parts_dir_for(model)
    (pdir / "results").mkdir(parents=True)
    (pdir / "model").mkdir(parents=True)
    (pdir / "model" / "mlp.pth").write_bytes(b"ckpt")
    (pdir / "results" / "parts_0.0.glb").write_bytes(b"p0")
    (pdir / "results" / "mesh_0.0.glb").write_bytes(b"m0")
    (pdir / "results" / "parts_0.5.glb").write_bytes(b"p5")
    (pdir / "results" / "mesh_0.5.glb").write_bytes(b"m5")
    import numpy as np

    np.save(str(pdir / "results" / "mesh_1.0.npy"), np.array([0, 0, 1, 2, 2, 3, 4], dtype=np.int32))
    (pdir / "results" / "parts_1.0.glb").write_bytes(b"p10")
    (pdir / "timing.json").write_text(
        json.dumps({"scales": {"0.0": {"num_parts": 17}, "0.5": {"num_parts": 11}}}),
        encoding="utf-8",
    )

    found = parts_api.discover_parts(model, lambda p: p.relative_to(tmp_path).as_posix())
    assert found is not None
    assert found["has_mlp"] is True
    assert len(found["scales"]) == 3
    assert found["scales"][0]["count"] == 17
    assert found["scales"][1]["count"] == 11
    assert found["scales"][2]["count"] == 5
    assert found["parts_glb"].endswith("parts_0.5.glb")
    assert found["colored_glb"].endswith("mesh_0.5.glb")


def test_discover_parts_returns_none_when_empty(tmp_path):
    model = tmp_path / "hero.glb"
    model.write_bytes(b"glb")
    assert parts_api.discover_parts(model, lambda p: p.name) is None


def test_start_raises_when_not_installed(tmp_path):
    model = tmp_path / "hero.glb"
    model.write_bytes(b"glb")
    mgr = parts_api.PartsJobManager(tmp_path, vendor_dir=tmp_path / "missing_vendor")
    with pytest.raises(FileNotFoundError, match="Setup & Status"):
        mgr.start(file="hero.glb")


def test_start_and_recluster_commands(tmp_path, monkeypatch):
    # Fake installed vendor tree
    vendor = tmp_path / "vendor"
    py = parts_api.runner_python(vendor)
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    (vendor / "sampart3d_runner.py").write_text("", encoding="utf-8")
    (vendor / "SAMPart3D" / "pointcept").mkdir(parents=True)

    out_root = tmp_path / "output"
    model = out_root / "run1" / "hero.glb"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"glb")

    mgr = parts_api.PartsJobManager(out_root, vendor_dir=vendor)
    launched: list[list[str]] = []

    def fake_run(job):
        launched.append(job.command)
        job.status = "done"

    monkeypatch.setattr(mgr, "_run", fake_run)

    job = mgr.start(file="run1/hero.glb", scales=[0.0, 0.5], iters=500, fast=True)
    assert job.kind == "split"
    assert job.output_dir == "run1/hero_parts"
    assert "--fast" in job.command
    assert "--scales" in job.command
    assert "0.0" in job.command and "0.5" in job.command

    # Recluster fails before mlp.pth exists
    with pytest.raises(ValueError, match="Split this model once"):
        mgr.start_recluster(file="run1/hero.glb", scale=0.3)

    # Once mlp.pth exists, recluster builds --recluster command
    mlp = parts_api.parts_dir_for(model) / "model" / "mlp.pth"
    mlp.parent.mkdir(parents=True)
    mlp.write_bytes(b"ckpt")
    rjob = mgr.start_recluster(file="run1/hero.glb", scale=0.3)
    assert rjob.kind == "recluster"
    assert "--recluster" in rjob.command
    assert "0.3" in rjob.command

    # Calling start() again on the same mesh automatically reuses mlp.pth (~30s)
    fast_again = mgr.start(file="run1/hero.glb", scales=[0.0])
    assert fast_again.kind == "recluster"
    assert "--recluster" in fast_again.command
    assert "0.0" in fast_again.command


def test_status_payload_reports_active_job():
    idle = parts_api.status_payload(active_job=None)
    assert idle["active_job"] is None

    job = parts_api.PartsJob("a" * 32, "split", "run1/hero.glb", "run1/hero_parts", [0.5], ["py"])
    job.status = "running"
    job.phase = "Finding 2D part masks (6/16)"
    job.pct = 28
    busy = parts_api.status_payload(active_job=job)
    assert busy["active_job"] is not None
    assert busy["active_job"]["job_id"] == "a" * 32
    assert busy["active_job"]["overall_pct"] == 28
