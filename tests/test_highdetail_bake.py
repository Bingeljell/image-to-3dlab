"""Tests for high-detail bake helpers (`image_to_3dlab/highdetail_bake.py` and `scripts/bake_highdetail.py`)."""

from __future__ import annotations

import ast
import json

import numpy as np
import pytest
import trimesh

from image_to_3dlab import highdetail_bake as hb
from scripts import bake_highdetail


def _sphere(subdivisions=3, radius=1.0, center=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    mesh.apply_translation(center)
    return mesh


def test_align_to_reference_matches_height_and_center():
    src = _sphere(subdivisions=1, radius=2.5, center=(4.0, -3.0, 2.0))
    ref = _sphere(subdivisions=1, radius=0.5, center=(0.0, 0.5, 0.0))

    aligned, scale, bbox_err = hb.align_to_reference(src, ref)
    assert np.isclose(scale, 0.2, atol=1e-5)
    assert bbox_err < 1e-4
    ref_center = (ref.bounds[0] + ref.bounds[1]) * 0.5
    aligned_center = (aligned.bounds[0] + aligned.bounds[1]) * 0.5
    assert np.allclose(aligned_center, ref_center, atol=1e-5)


def test_decimate_mesh_reduces_face_count():
    hi = _sphere(subdivisions=3)  # 1280 faces
    lo, backend = hb.decimate_mesh(hi, target_faces=200, keep_min_faces=10)
    assert backend in {"pyfqmr", "fast_simplification"}
    assert 0 < len(lo.faces) <= 250
    assert lo.volume > 0


def test_decimate_mesh_skips_when_already_small():
    small = _sphere(subdivisions=1)  # 80 faces
    lo, backend = hb.decimate_mesh(small, target_faces=500)
    assert backend == "none"
    assert len(lo.faces) == len(small.faces)


def test_prepare_bake_inputs_roundtrip(tmp_path):
    pytest.importorskip("xatlas")
    big = _sphere(subdivisions=3, radius=2.0)  # 1280 faces
    speck = trimesh.creation.box(extents=(0.05, 0.05, 0.05))
    speck.apply_translation([5.0, 0.0, 0.0])  # 12 faces
    high_path = tmp_path / "high.glb"
    trimesh.util.concatenate([big, speck]).export(str(high_path))

    ref_path = tmp_path / "ref.glb"
    _sphere(subdivisions=1, radius=0.5, center=(0.0, 0.5, 0.0)).export(str(ref_path))

    report = hb.prepare_bake_inputs(
        high_path, ref_path, tmp_path / "out",
        target_faces=200, min_fraction=0.05, min_faces=10,
    )
    assert report.parts_kept == 1
    assert report.parts_dropped == 1
    assert report.high_faces == len(big.faces)
    assert 0 < report.low_faces <= 300
    assert report.bbox_max_err < 1e-3
    assert (tmp_path / "out" / "high_aligned.glb").is_file()
    assert (tmp_path / "out" / "low_uv.glb").is_file()


def test_blender_bake_script_parses_and_handles_spaces_in_paths(tmp_path):
    script = hb.build_blender_bake_script(
        low_uv_path=tmp_path / "dir with spaces" / "low.glb",
        ref_path=tmp_path / "ref's.glb",
        high_aligned_path=tmp_path / "hi.glb",
        out_glb_path=tmp_path / "out" / "baked.glb",
        albedo_res=1024,
        orm_res=512,
        normal_res=1024,
    )
    ast.parse(script)
    assert "dir with spaces" in script
    argv = hb.build_blender_bake_argv("/usr/bin/blender", tmp_path / "bake.py")
    assert argv == ["/usr/bin/blender", "--background", "--factory-startup", "--python", str(tmp_path / "bake.py")]


def test_cli_prep_only_and_missing_inputs(tmp_path, capsys):
    assert bake_highdetail.main([
        "--high", str(tmp_path / "missing.glb"),
        "--ref", str(tmp_path / "missing_ref.glb"),
        "--out", str(tmp_path / "out"),
    ]) == 2

    pytest.importorskip("xatlas")
    high = tmp_path / "high.glb"
    ref = tmp_path / "ref.glb"
    _sphere(subdivisions=3).export(str(high))
    _sphere(subdivisions=1).export(str(ref))
    rc = bake_highdetail.main([
        "--high", str(high), "--ref", str(ref), "--out", str(tmp_path / "out"),
        "--target-faces", "200", "--prep-only", "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["prep"]["low_faces"] > 0
    assert (tmp_path / "out" / "low_uv.glb").is_file()
    with pytest.raises(ValueError, match="target_faces"):
        hb.decimate_mesh(_sphere(subdivisions=1), target_faces=2)
