"""Tests for full-res vertex colour transfer (`image_to_3dlab/vertex_paint.py`)."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
import trimesh
from PIL import Image

from image_to_3dlab import vertex_paint as vp


def _read_glb(path):
    data = path.read_bytes()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2
    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_off)
    assert bin_type == 0x004E4942
    return gltf, data[bin_off + 8 : bin_off + 8 + bin_len]


def _read_accessor(gltf, bin_data, index):
    acc = gltf["accessors"][index]
    bv = gltf["bufferViews"][acc["bufferView"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dtype = {5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
    arr = np.frombuffer(bin_data, dtype=dtype, count=acc["count"] * width, offset=start)
    return arr.reshape(acc["count"], width) if width > 1 else arr


def test_srgb_to_linear_u8_matches_endpoints_and_darkens_midtones():
    out = vp.srgb_to_linear_u8(np.array([[0, 128, 255]], dtype=np.uint8))
    assert out[0, 0] == 0
    assert out[0, 2] == 255
    assert 45 <= out[0, 1] <= 60


def test_srgb_to_linear_f32_preserves_dark_shadow_precision():
    dark = np.array([[10, 20, 30]], dtype=np.uint8)
    out = vp.srgb_to_linear_f32(dark)
    assert out.dtype == np.float32
    assert 0.0 < out[0, 0] < out[0, 1] < out[0, 2] < 0.02
    assert out[0, 0] == pytest.approx(10.0 / 255.0 / 12.92, rel=1e-4)


def test_paint_mesh_from_reference_transfers_uv_texture_colors(tmp_path):
    # Left half pure red, right half pure blue in texture space (u < 0.5 vs u >= 0.5).
    img = Image.new("RGB", (64, 64))
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :32, 0] = 255
    arr[:, 32:, 2] = 255
    img = Image.fromarray(arr)

    ref = trimesh.creation.box(extents=(2.0, 1.0, 1.0))
    u = np.clip((ref.vertices[:, 0] + 1.0) * 0.5, 0.0, 1.0)
    v = np.clip(ref.vertices[:, 1] + 0.5, 0.0, 1.0)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img)
    ref.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([u, v]), material=mat)

    # Sculpt is twice as big and shifted — alignment must bring it back to ref.
    sculpt = trimesh.creation.box(extents=(4.0, 2.0, 2.0))
    sculpt.apply_translation([5.0, -3.0, 2.0])

    ref_path = tmp_path / "ref.glb"
    sculpt_path = tmp_path / "sculpt.glb"
    out_path = tmp_path / "painted.glb"
    ref.export(ref_path)
    sculpt.export(sculpt_path)

    report = vp.paint_mesh_from_reference(sculpt_path, ref_path, out_path)
    assert out_path.is_file()
    assert report.align_scale == pytest.approx(0.5)

    gltf, bin_data = _read_glb(out_path)
    pbr = gltf["materials"][0]["pbrMetallicRoughness"]
    assert pbr["metallicFactor"] == 0.0
    assert pbr["roughnessFactor"] == pytest.approx(0.85)

    attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
    col_acc = gltf["accessors"][attrs["COLOR_0"]]
    assert col_acc["componentType"] == 5126  # FLOAT
    assert col_acc["type"] == "VEC3"

    verts = _read_accessor(gltf, bin_data, attrs["POSITION"])
    cols = _read_accessor(gltf, bin_data, attrs["COLOR_0"])
    left = verts[:, 0] < 0
    right = verts[:, 0] > 0
    assert cols[left, 0].mean() > 0.85 and cols[left, 2].mean() < 0.05
    assert cols[right, 2].mean() > 0.85 and cols[right, 0].mean() < 0.05


def test_transfer_vertex_colors_handles_vertex_colored_reference():
    ref = trimesh.creation.icosphere(subdivisions=1)
    ref_cols = np.full((len(ref.vertices), 4), [0, 255, 0, 255], dtype=np.uint8)
    ref.visual = trimesh.visual.ColorVisuals(mesh=ref, vertex_colors=ref_cols)

    pts, cols = vp.sample_reference_colors(ref)
    assert len(pts) == len(ref.vertices)
    assert np.all(cols == np.array([0, 255, 0], dtype=np.uint8))

    rgba, mean_d, _ = vp.transfer_vertex_colors(ref.vertices, pts, cols, chunk_size=10)
    assert mean_d == pytest.approx(0.0)
    assert np.all(rgba == np.array([0, 255, 0, 255], dtype=np.uint8))
