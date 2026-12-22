"""Tests for Studio Ultra detail and 3D print export API (`viewer/ultra_detail_api.py`)."""

from __future__ import annotations

import pytest
import ultra_detail_api as uda


def test_parse_progress_lines():
    assert uda.parse_progress_line("[encoder] (4101, 5120) in 0.8s") == ("Preparing image", 5)
    assert uda.parse_progress_line("[load] shape_transformers_1024.safetensors in 1.2s") == ("Loading model", 10)
    assert uda.parse_progress_line("[voxelize] 28,764 patches in 0.5s") == ("Preparing surface", 15)
    assert uda.parse_progress_line("[step]  5/15 t=0.267 (CFG) elapsed=4.0s") == ("Carving detail (5/15)", 40)
    assert uda.parse_progress_line("[mc] 1,000v 2,000f in 1.1s") == ("Building mesh", 94)
    assert uda.parse_progress_line("[done] 2,000f -> out.glb") == ("Finishing", 99)
    assert uda.parse_progress_line("harmless info line") is None


def test_status_payload_shape():
    st = uda.status_payload()
    assert st["engine"] in {"mlx", "torch"}
    assert [m["id"] for m in st["modes"]] == ["fast", "best"]
    assert st["exports"] == ["game_ready", "sculpt", "print_3d"]
    assert isinstance(st["best_ready"], bool)
    assert isinstance(st["fast_ready"], bool)


def test_export_3dprint_validates_inputs_and_path_traversal(tmp_path):
    sample = tmp_path / "model.glb"
    sample.write_bytes(b"glb")

    with pytest.raises(ValueError, match="format"):
        uda.export_3dprint(tmp_path, "model.glb", fmt="obj")
    with pytest.raises(ValueError, match="height_mm"):
        uda.export_3dprint(tmp_path, "model.glb", fmt="3mf", height_mm=1.0)
    with pytest.raises(ValueError, match="outside the output folder"):
        uda.export_3dprint(tmp_path, "../escape.glb", fmt="3mf")


def test_job_manager_validates_and_cancels_unknown(tmp_path):
    mgr = uda.UltraDetailJobManager(tmp_path)
    with pytest.raises(KeyError, match="invalid job id"):
        mgr.status("not-a-valid-id")
    with pytest.raises(KeyError, match="unknown job id"):
        mgr.cancel("0" * 32)
