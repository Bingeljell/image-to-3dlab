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


def test_prepare_cutout_reuses_matted_or_svviews_and_falls_back(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from PIL import Image

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import ultra_detail_generate as udg

    mesh = tmp_path / "hero.glb"
    mesh.write_bytes(b"glb")
    tmp_dir = tmp_path / "work"
    tmp_dir.mkdir()

    # Already-matted RGBA stays untouched.
    rgba = tmp_path / "rgba.png"
    img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    img.putpixel((8, 8), (255, 0, 0, 255))
    img.save(rgba)
    assert udg._prepare_cutout(mesh, rgba, tmp_dir) == rgba

    # RGB front picture reuses sibling .svviews/view_000.png when matted.
    rgb = tmp_path / "rgb.png"
    Image.new("RGB", (16, 16), (200, 200, 200)).save(rgb)
    sv_dir = tmp_path / "hero.svviews"
    sv_dir.mkdir()
    sv = sv_dir / "view_000.png"
    img.save(sv)
    assert udg._prepare_cutout(mesh, rgb, tmp_dir) == sv

    # RGB without .svviews falls back to matte.cut_out.
    sv.unlink()
    called = []

    def fake_cut_out(pil_img, session=None, *, allow_download=False):
        called.append(allow_download)
        return img, "fake-matte"

    monkeypatch.setattr(udg._matte, "cut_out", fake_cut_out)
    out = udg._prepare_cutout(mesh, rgb, tmp_dir)
    assert called == [False]
    assert out.is_file() and Image.open(out).mode == "RGBA"


def test_job_error_prefers_cause_over_generic_footer(tmp_path):
    import sys

    mgr = uda.UltraDetailJobManager(tmp_path)
    job = uda.UltraDetailJob(
        "a" * 32,
        "fast",
        "model.glb",
        "out.glb",
        [sys.executable, "-c", "print('ValueError: bad image'); print('Ultra detail run failed.'); raise SystemExit(1)"],
    )
    mgr._run(job)
    data = job.payload()
    assert data["status"] == "error"
    assert data["error"] == "ValueError: bad image"


def test_start_bake_validates_target_faces_and_missing_helper(tmp_path, monkeypatch):
    mgr = uda.UltraDetailJobManager(tmp_path)
    sculpt = tmp_path / "hero_ultradetail_fast.glb"
    ref = tmp_path / "hero.glb"
    sculpt.write_bytes(b"glb")
    ref.write_bytes(b"glb")

    with pytest.raises(ValueError, match="target_faces"):
        mgr.start_bake(file="hero_ultradetail_fast.glb", ref="hero.glb", target_faces=100)

    monkeypatch.setattr(uda, "REPO", tmp_path)
    with pytest.raises(FileNotFoundError, match="bake_highdetail.py"):
        mgr.start_bake(file="hero_ultradetail_fast.glb", ref="hero.glb", target_faces=40_000)


def test_parse_bake_progress_lines():
    assert uda.parse_progress_line("[matte] reusing existing cutout view_000.png") == ("Preparing image", 5)
    assert uda.parse_progress_line("prep  : 1,000,000 -> 40,000 tris") == ("Preparing low-poly mesh", 35)
    assert uda.parse_progress_line("baked : out/baked.glb") == ("Baked textures & normals", 80)
    assert uda.parse_progress_line("final : out/baked_pixelmatch.glb") == ("Finishing", 99)
