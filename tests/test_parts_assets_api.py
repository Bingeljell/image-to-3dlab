"""Tests for split parts discovery in viewer/assets_api.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "viewer"))

import assets_api

GEN = "knight__pixal3d__20261229-120000"


def test_list_assets_discovers_parts_beside_model(tmp_path):
    run_dir = tmp_path / "commercial_conditional" / GEN
    run_dir.mkdir(parents=True)
    glb = run_dir / f"{GEN}.glb"
    glb.write_bytes(b"glb-data")
    parts_dir = run_dir / f"{GEN}_parts"
    (parts_dir / "results").mkdir(parents=True)
    (parts_dir / "model").mkdir(parents=True)
    (parts_dir / "model" / "mlp.pth").write_bytes(b"mlp")
    (parts_dir / "results" / "parts_0.0.glb").write_bytes(b"p0")
    (parts_dir / "results" / "mesh_0.0.glb").write_bytes(b"m0")
    (parts_dir / "results" / "parts_0.5.glb").write_bytes(b"p5")
    (parts_dir / "timing.json").write_text(
        json.dumps({"scales": {"0.0": {"num_parts": 14}, "0.5": {"num_parts": 9}}}),
        encoding="utf-8",
    )

    items = assets_api.list_assets(tmp_path)
    assert len(items) == 1
    parts = items[0]["parts"]
    assert parts is not None
    assert parts["has_mlp"] is True
    assert parts["parts_glb"] == f"commercial_conditional/{GEN}/{GEN}_parts/results/parts_0.5.glb"
    assert len(parts["scales"]) == 2
    assert parts["scales"][0]["count"] == 14
    assert parts["scales"][1]["count"] == 9


def test_list_assets_parts_is_none_when_not_split(tmp_path):
    run_dir = tmp_path / "commercial_conditional" / GEN
    run_dir.mkdir(parents=True)
    (run_dir / f"{GEN}.glb").write_bytes(b"glb-data")

    items = assets_api.list_assets(tmp_path)
    assert len(items) == 1
    assert items[0]["parts"] is None
