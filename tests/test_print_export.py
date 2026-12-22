"""Tests for 3D print export helpers (`image_to_3dlab/print_export.py` and `scripts/export_3dprint.py`)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
import trimesh

from image_to_3dlab import print_export as pe
from scripts import export_3dprint


def _box(size=(1.0, 2.0, 1.0), center=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(center)
    return mesh


def test_drop_small_components_removes_dust_specks():
    big = _box(size=(2.0, 2.0, 2.0)).subdivide().subdivide()  # 192 faces
    speck = _box(size=(0.1, 0.1, 0.1), center=(5.0, 0.0, 0.0))  # 12 faces
    combined = trimesh.util.concatenate([big, speck])

    kept, total, dropped = pe.drop_small_components(combined, min_fraction=0.1, min_faces=10)
    assert total == 2
    assert dropped == 1
    assert len(kept) == 1
    assert len(kept[0].faces) == len(big.faces)


def test_drop_small_components_keeps_largest_when_under_floor():
    tiny = _box()  # 12 faces, below default min_faces=100
    kept, total, dropped = pe.drop_small_components(tiny)
    assert total == 1
    assert dropped == 0
    assert len(kept) == 1


def test_ensure_outward_winding_flips_inverted_closed_mesh():
    box = _box()
    box.invert()
    assert box.volume < 0
    fixed = pe.ensure_outward_winding(box)
    assert fixed.volume > 0


def test_orient_and_scale_rotates_y_up_to_z_up_and_grounds_at_zero():
    tall = _box(size=(1.0, 4.0, 2.0), center=(3.0, -5.0, 7.0))
    out = pe.orient_and_scale_for_print(tall, height_mm=100.0, y_up_to_z_up=True)
    ext = out.bounds[1] - out.bounds[0]
    assert np.isclose(ext[2], 100.0, atol=1e-4)
    assert np.isclose(ext[0], 25.0, atol=1e-4)
    assert np.isclose(ext[1], 50.0, atol=1e-4)
    assert np.isclose(out.bounds[0][2], 0.0, atol=1e-5)
    center_xy = (out.bounds[0][:2] + out.bounds[1][:2]) * 0.5
    assert np.allclose(center_xy, [0.0, 0.0], atol=1e-5)


def test_edge_incidence_summary_closed_vs_open():
    closed = pe.edge_incidence_summary(_box())
    assert closed.open_edges == 0
    assert closed.non_manifold_edges == 0
    assert closed.pinch_ratio == 0.0
    assert set(closed.histogram.keys()) == {2}

    open_box = _box()
    open_box.update_faces(np.arange(len(open_box.faces) - 1))
    open_summary = pe.edge_incidence_summary(open_box)
    assert open_summary.open_edges == 3


def test_write_3mf_produces_valid_indexed_archive(tmp_path):
    mesh = pe.orient_and_scale_for_print(_box(size=(1.0, 2.0, 1.0)), height_mm=50.0)
    out = tmp_path / "model.3mf"
    pe.write_3mf(out, mesh, title="test <box>")

    with zipfile.ZipFile(out, "r") as zf:
        names = set(zf.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= names
        for name in names:
            ET.fromstring(zf.read(name))
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
        ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
        verts = root.findall(".//m:vertex", ns)
        tris = root.findall(".//m:triangle", ns)
        assert len(verts) == len(mesh.vertices)
        assert len(tris) == len(mesh.faces)


def test_export_for_3dprint_3mf_and_stl_roundtrip(tmp_path):
    big = _box(size=(1.0, 2.0, 1.0)).subdivide().subdivide()
    speck = _box(size=(0.05, 0.05, 0.05), center=(4.0, 0.0, 0.0))
    src = tmp_path / "sample.glb"
    trimesh.util.concatenate([big, speck]).export(str(src))

    out_3mf = tmp_path / "sample.3mf"
    report_3mf = pe.export_for_3dprint(
        src, out_3mf, height_mm=150.0, fmt="3mf", min_fraction=0.1, min_faces=10,
    )
    assert report_3mf.parts_kept == 1
    assert report_3mf.parts_dropped == 1
    assert report_3mf.watertight is True
    assert report_3mf.edges.open_edges == 0
    assert report_3mf.edges.non_manifold_edges == 0
    assert np.isclose(report_3mf.dimensions_mm[2], 150.0, atol=1e-3)
    assert np.isclose(report_3mf.z_min_mm, 0.0, atol=1e-4)
    assert out_3mf.is_file()

    out_stl = tmp_path / "sample.stl"
    report_stl = pe.export_for_3dprint(
        src, out_stl, height_mm=75.0, fmt="stl", min_fraction=0.1, min_faces=10,
    )
    reloaded = trimesh.load(str(out_stl), force="mesh", process=True)
    assert len(reloaded.faces) == report_stl.output_faces
    assert np.isclose(reloaded.bounds[1][2] - reloaded.bounds[0][2], 75.0, atol=1e-2)


def test_export_for_3dprint_rejects_bad_format(tmp_path):
    src = tmp_path / "sample.glb"
    _box().export(str(src))
    with pytest.raises(ValueError, match="unsupported 3D print format"):
        pe.export_for_3dprint(src, tmp_path / "out.obj", fmt="obj")


def test_cli_json_output_and_missing_file(tmp_path, capsys):
    assert export_3dprint.main([str(tmp_path / "missing.glb")]) == 2

    src = tmp_path / "cube.glb"
    _box(size=(1.0, 2.0, 1.0)).export(str(src))
    out = tmp_path / "cube.3mf"
    rc = export_3dprint.main([str(src), "--out", str(out), "--height-mm", "60", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["format"] == "3mf"
    assert np.isclose(payload["dimensions_mm"][2], 60.0, atol=1e-3)
    assert out.is_file()
