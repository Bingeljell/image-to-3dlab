"""Transfer painted colours from a textured starter mesh onto a high-detail sculpt as vertex colours.

Avoids UV unwrapping millions of triangles: aligns the sculpt to the starter mesh's bounding
box, collects colour samples from the starter mesh (vertex colours or UV-sampled
``baseColorTexture``, adding extra surface samples when the reference is low-poly), and looks
up the nearest colour for every sculpt vertex in bounded chunks with ``cKDTree``.

Outputs glTF-compliant linear ``float32`` ``COLOR_0`` with an explicit matte dielectric
material (``metallicFactor: 0.0, roughnessFactor: 0.85``) so Three.js and Blender render
accurate shadow tones instead of quantized blacks or glTF's metallic default.
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

from image_to_3dlab import photo_paint as pp

DEFAULT_CHUNK_SIZE = 250_000
MIN_LOWPOLY_SAMPLES = 250_000


@dataclass(frozen=True)
class VertexPaintReport:
    out_path: str
    sculpt_vertices: int
    sculpt_faces: int
    reference_samples: int
    align_scale: float
    mean_distance: float
    max_distance: float
    linear_color: bool
    pixel_match_views: int = 0
    pixel_match_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def srgb_to_linear_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` sRGB uint8 values to glTF linear float32 values in ``[0, 1]``."""
    srgb = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power(np.maximum(srgb + 0.055, 0.0) / 1.055, 2.4),
    )
    return np.clip(linear, 0.0, 1.0).astype(np.float32)


def srgb_to_linear_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` sRGB uint8 values to glTF linear uint8 values."""
    return np.clip(np.rint(srgb_to_linear_f32(rgb_u8) * 255.0), 0, 255).astype(np.uint8)


def _pad4(buf: bytearray, pad: bytes = b"\x00") -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(pad * (4 - rem))


def export_vertex_color_glb(
    mesh: trimesh.Trimesh,
    rgb_colors: np.ndarray,
    out_path: Path,
    *,
    metallic_factor: float = 0.0,
    roughness_factor: float = 0.85,
) -> None:
    """Write a glTF 2.0 binary (``.glb``) with float32 linear ``COLOR_0`` and matte PBR material.

    Bypasses ``trimesh``'s GLB exporter because it quantizes ``COLOR_0`` to ``uint8`` (crushing
    dark shadows) and omits ``materials`` (causing Three.js to apply glTF's default
    ``metallicFactor: 1.0``).
    """
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    norms = np.ascontiguousarray(mesh.vertex_normals, dtype=np.float32)
    cols = np.ascontiguousarray(rgb_colors, dtype=np.float32)
    if cols.shape != (len(verts), 3):
        raise ValueError(f"expected vertex colours of shape ({len(verts)}, 3), got {cols.shape}")
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32).reshape(-1)

    bin_buf = bytearray()

    def push(arr: np.ndarray) -> tuple[int, int]:
        _pad4(bin_buf)
        offset = len(bin_buf)
        raw = arr.tobytes()
        bin_buf.extend(raw)
        return offset, len(raw)

    idx_off, idx_len = push(faces)
    pos_off, pos_len = push(verts)
    nrm_off, nrm_len = push(norms)
    col_off, col_len = push(cols)
    _pad4(bin_buf)

    gltf = {
        "asset": {"version": "2.0", "generator": "assetfurnace vertex_paint"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [
            {
                "name": "VertexColor",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": float(metallic_factor),
                    "roughnessFactor": float(roughness_factor),
                },
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 1, "NORMAL": 2, "COLOR_0": 3},
                        "indices": 0,
                        "material": 0,
                    }
                ]
            }
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963},
            {"buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962},
            {"buffer": 0, "byteOffset": col_off, "byteLength": col_len, "target": 34962},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5125,
                "count": int(len(faces)),
                "type": "SCALAR",
                "min": [int(faces.min())],
                "max": [int(faces.max())],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(verts)),
                "type": "VEC3",
                "min": [float(x) for x in verts.min(axis=0)],
                "max": [float(x) for x in verts.max(axis=0)],
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": int(len(norms)),
                "type": "VEC3",
                "min": [float(x) for x in norms.min(axis=0)],
                "max": [float(x) for x in norms.max(axis=0)],
            },
            {
                "bufferView": 3,
                "componentType": 5126,
                "count": int(len(cols)),
                "type": "VEC3",
                "min": [float(x) for x in cols.min(axis=0)],
                "max": [float(x) for x in cols.max(axis=0)],
            },
        ],
    }
    json_buf = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    _pad4(json_buf, b" ")

    total = 12 + 8 + len(json_buf) + 8 + len(bin_buf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(json_buf), 0x4E4F534A))
        fh.write(json_buf)
        fh.write(struct.pack("<II", len(bin_buf), 0x004E4942))
        fh.write(bin_buf)


def align_to_reference(
    mesh: trimesh.Trimesh,
    reference: trimesh.Trimesh,
) -> tuple[trimesh.Trimesh, float]:
    """Uniformly scale ``mesh`` to match ``reference`` Y height and centre their bounds."""
    if len(mesh.faces) == 0 or len(reference.faces) == 0:
        raise ValueError("both meshes must contain triangles")

    ref_low, ref_high = reference.bounds
    src_low, src_high = mesh.bounds
    ref_height = float(ref_high[1] - ref_low[1])
    src_height = float(src_high[1] - src_low[1])
    if src_height <= 1e-9 or ref_height <= 1e-9:
        raise ValueError("both meshes must have positive Y height")

    scale = ref_height / src_height
    aligned = mesh.copy()
    aligned.apply_translation(-(src_low + src_high) * 0.5)
    aligned.apply_scale(scale)
    aligned.apply_translation((ref_low + ref_high) * 0.5)
    return aligned, scale


def _sample_uv_image(uv: np.ndarray, image: Any) -> np.ndarray:
    """Sample an RGBA/RGB PIL image at glTF UVs (``v=0`` bottom) returning ``(N, 3)`` sRGB uint8."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    u = np.clip(np.asarray(uv[:, 0], dtype=np.float32), 0.0, 1.0)
    v = np.clip(np.asarray(uv[:, 1], dtype=np.float32), 0.0, 1.0)
    ix = np.clip(np.rint(u * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip(np.rint((1.0 - v) * (h - 1)).astype(np.int32), 0, h - 1)
    return arr[iy, ix]


def _extract_reference_material(ref: trimesh.Trimesh) -> tuple[Any | None, np.ndarray | None]:
    """Return ``(baseColorTexture_PIL_or_None, baseColorFactor_RGB_float_or_None)``."""
    mat = getattr(ref.visual, "material", None)
    if mat is None:
        return None, None
    tex = getattr(mat, "baseColorTexture", None)
    if tex is None:
        tex = getattr(mat, "image", None)
    factor = getattr(mat, "baseColorFactor", None)
    factor_rgb = None
    if factor is not None:
        arr = np.asarray(factor, dtype=np.float32).reshape(-1)
        if arr.size >= 3:
            factor_rgb = arr[:3] / 255.0 if arr.max() > 1.0 else arr[:3]
    return tex, factor_rgb


def sample_reference_colors(
    ref: trimesh.Trimesh,
    *,
    min_samples: int = MIN_LOWPOLY_SAMPLES,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect ``(points[M, 3], srgb_colors[M, 3] uint8)`` from a textured or coloured mesh."""
    verts = np.asarray(ref.vertices, dtype=np.float32)
    if len(verts) == 0:
        raise ValueError("reference mesh has no vertices")

    # Case 1: existing vertex colours.
    if getattr(ref.visual, "kind", None) == "vertex" and len(ref.visual.vertex_colors) == len(verts):
        colors = np.asarray(ref.visual.vertex_colors[:, :3], dtype=np.uint8)
        return verts, colors

    tex, factor_rgb = _extract_reference_material(ref)
    uv = getattr(ref.visual, "uv", None)

    # Case 2: UV texture (optionally topped up with surface samples for low-poly references).
    if tex is not None and uv is not None and len(uv) == len(verts):
        uv_arr = np.asarray(uv, dtype=np.float32)
        base_colors = _sample_uv_image(uv_arr, tex)
        pts_list = [verts]
        cols_list = [base_colors]

        if len(verts) < min_samples and len(ref.faces) > 0:
            extra = min_samples - len(verts)
            rng = np.random.default_rng(seed)
            sampled_pts, face_idx = trimesh.sample.sample_surface(ref, extra, seed=rng)
            tri_idx = np.asarray(ref.faces[face_idx], dtype=np.int64)
            v0, v1, v2 = verts[tri_idx[:, 0]], verts[tri_idx[:, 1]], verts[tri_idx[:, 2]]
            bary = trimesh.triangles.points_to_barycentric(
                np.stack([v0, v1, v2], axis=1), sampled_pts.astype(np.float32), method="cramer"
            )
            bary = np.clip(np.asarray(bary, dtype=np.float32), 0.0, 1.0)
            denom = np.maximum(bary.sum(axis=1, keepdims=True), 1e-8)
            bary /= denom
            sampled_uv = (
                bary[:, 0:1] * uv_arr[tri_idx[:, 0]]
                + bary[:, 1:2] * uv_arr[tri_idx[:, 1]]
                + bary[:, 2:3] * uv_arr[tri_idx[:, 2]]
            )
            pts_list.append(sampled_pts.astype(np.float32))
            cols_list.append(_sample_uv_image(sampled_uv, tex))

        points = np.concatenate(pts_list, axis=0)
        colors = np.concatenate(cols_list, axis=0)
        if factor_rgb is not None:
            colors = np.clip(np.rint(colors.astype(np.float32) * factor_rgb), 0, 255).astype(np.uint8)
        return points, colors

    # Case 3: flat material colour fallback.
    rgb = np.array([180, 180, 180], dtype=np.uint8)
    if factor_rgb is not None:
        rgb = np.clip(np.rint(factor_rgb * 255.0), 0, 255).astype(np.uint8)
    return verts, np.broadcast_to(rgb, (len(verts), 3)).copy()


def transfer_vertex_colors(
    sculpt_verts: np.ndarray,
    ref_points: np.ndarray,
    ref_srgb_u8: np.ndarray,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    linear_output: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Nearest-neighbour colour lookup in bounded chunks.

    Returns ``(rgba_uint8[N, 4], mean_distance, max_distance)``.
    """
    n = len(sculpt_verts)
    if n == 0:
        raise ValueError("sculpt mesh has no vertices")
    palette = srgb_to_linear_u8(ref_srgb_u8) if linear_output else np.asarray(ref_srgb_u8, dtype=np.uint8)
    tree = cKDTree(np.asarray(ref_points, dtype=np.float32))

    rgba = np.empty((n, 4), dtype=np.uint8)
    rgba[:, 3] = 255
    total_dist = 0.0
    max_dist = 0.0
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        dists, idx = tree.query(np.asarray(sculpt_verts[start:stop], dtype=np.float32), workers=-1)
        rgba[start:stop, :3] = palette[idx]
        total_dist += float(np.sum(dists))
        chunk_max = float(np.max(dists))
        max_dist = max(max_dist, chunk_max)

    return rgba, total_dist / n, max_dist


def _vertex_normals_view_space(mesh: trimesh.Trimesh, view_pts: np.ndarray) -> np.ndarray:
    """Compute outward unit vertex normals transformed into view space (same perm/signs)."""
    raw_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    perm, signs = pp.PIXAL3D_FRAME
    view_normals = np.stack([signs[i] * raw_normals[:, perm[i]] for i in range(3)], axis=1)
    norms = np.linalg.norm(view_normals, axis=1, keepdims=True)
    view_normals = view_normals / np.maximum(norms, 1e-8)
    # Flip globally only if the mesh normals predominantly point toward the centroid.
    centre = np.mean(view_pts, axis=0)
    if float(np.mean(np.sum(view_normals * (view_pts - centre), axis=1))) < 0.0:
        view_normals = -view_normals
    return view_normals


def project_views_onto_vertices(
    sculpt: trimesh.Trimesh,
    base_srgb_u8: np.ndarray,
    views_dir: Path,
    *,
    settings: pp.Settings | None = None,
) -> tuple[np.ndarray, int, float]:
    """Blend Pixel Match photo pixels onto visible sculpt vertices (no UVs).

    Reuses `image_to_3dlab.photo_paint` camera framing, visibility fading, edge erosion,
    and bilinear sampling with a fast per-vertex z-buffer for multi-million-tri sculpts.

    Returns ``(blended_srgb_u8[N, 3], views_used, pct_vertices_touched)``.
    """
    settings = settings or pp.DEFAULT_SETTINGS
    views, mesh_scale = pp.load_views(views_dir)
    usable = [v for v in views if v.paint == "all" or not pp.is_side(v)]
    if not usable:
        return base_srgb_u8, 0, 0.0

    view_pts = pp.to_view_space(np.asarray(sculpt.vertices, dtype=np.float64), pp.PIXAL3D_FRAME, mesh_scale)
    view_normals = _vertex_normals_view_space(sculpt, view_pts)
    extent = float(np.ptp(view_pts, axis=0).max())

    n = len(view_pts)
    total_w = np.zeros(n, dtype=np.float64)
    weighted_rgb = np.zeros((n, 3), dtype=np.float64)

    for view in usable:
        height, width = view.image.shape[:2]
        x, y, depth = pp.project(view_pts, view)
        ix = np.floor(x).astype(np.int64)
        iy = np.floor(y).astype(np.int64)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height) & (depth > 0)
        ix_c = np.clip(ix, 0, width - 1)
        iy_c = np.clip(iy, 0, height - 1)

        # Fast z-buffer over dense vertices + 3x3 fill strictly across empty 1-px cracks.
        zbuf = np.full(height * width, np.inf, dtype=np.float64)
        pix_idx = iy_c[inside] * width + ix_c[inside]
        np.minimum.at(zbuf, pix_idx, depth[inside])
        zbuf = zbuf.reshape(height, width)
        zbuf_filled = minimum_filter(zbuf, size=3)
        seen = np.isfinite(zbuf_filled)

        visible = inside & (depth <= zbuf_filled[iy_c, ix_c] + settings.depth_tolerance * extent)
        to_cam = view.position - view_pts
        to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-8)
        facing = np.maximum(np.sum(view_normals * to_cam, axis=1), 0.0)

        edge = pp.erode(seen, settings.edge_px)[iy_c, ix_c] / max(settings.edge_px, 1)
        inner_px = round(settings.inner_edge * width)
        if inner_px > 0:
            away = pp.erode(~pp.inner_edges(zbuf_filled, settings.inner_jump * extent), inner_px)
            edge = edge * pp.smoothstep(away[iy_c, ix_c] / inner_px, 0.0, 1.0)

        matte = view.image[iy_c, ix_c, 3] / 255.0
        cutout_px = round(settings.cutout_edge * width)
        if cutout_px > 0:
            cut_in = pp.erode(view.image[..., 3] > 127, cutout_px)[iy_c, ix_c] / cutout_px
            matte = matte * pp.smoothstep(cut_in, 0.0, 1.0)

        w = (
            visible
            * pp.smoothstep(facing, settings.facing_low, settings.facing_high)
            * pp.smoothstep(edge, 0.0, 1.0)
            * matte
        )
        hit = w > 1e-4
        if np.any(hit):
            rgb = pp.sample_rgb(view.image, x[hit], y[hit])
            total_w[hit] += w[hit]
            weighted_rgb[hit] += rgb * w[hit, None]

    alpha = np.clip(total_w, 0.0, 1.0)
    photo_rgb = weighted_rgb / np.maximum(total_w[:, None], 1e-8)
    blended = base_srgb_u8.astype(np.float64) * (1.0 - alpha[:, None]) + photo_rgb * alpha[:, None]
    out_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    pct = 100.0 * float(np.mean(alpha > 0.05))
    return out_u8, len(usable), pct


def paint_mesh_from_reference(
    sculpt_path: Path,
    reference_path: Path,
    out_path: Path,
    *,
    views_dir: Path | None = None,
    linear_output: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> VertexPaintReport:
    """Align ``sculpt_path`` to ``reference_path``, paint per-vertex colours, and export GLB."""
    sculpt = trimesh.load(sculpt_path, force="mesh", process=False)
    ref = trimesh.load(reference_path, force="mesh", process=False)
    if not isinstance(sculpt, trimesh.Trimesh) or len(sculpt.faces) == 0:
        raise ValueError(f"sculpt mesh has no triangles: {sculpt_path}")
    if not isinstance(ref, trimesh.Trimesh) or len(ref.faces) == 0:
        raise ValueError(f"reference mesh has no triangles: {reference_path}")

    aligned, scale = align_to_reference(sculpt, ref)
    ref_pts, ref_cols = sample_reference_colors(ref)
    srgb_rgba, mean_dist, max_dist = transfer_vertex_colors(
        np.asarray(aligned.vertices, dtype=np.float32),
        ref_pts,
        ref_cols,
        chunk_size=chunk_size,
        linear_output=False,
    )
    pm_views = 0
    pm_pct = 0.0
    rgb_srgb = srgb_rgba[:, :3]
    if views_dir is not None and views_dir.is_dir():
        rgb_srgb, pm_views, pm_pct = project_views_onto_vertices(aligned, rgb_srgb, views_dir)

    colors_f32 = (
        srgb_to_linear_f32(rgb_srgb)
        if linear_output
        else np.clip(rgb_srgb.astype(np.float32) / 255.0, 0.0, 1.0)
    )
    export_vertex_color_glb(aligned, colors_f32, out_path)
    return VertexPaintReport(
        out_path=str(out_path),
        sculpt_vertices=int(len(aligned.vertices)),
        sculpt_faces=int(len(aligned.faces)),
        reference_samples=int(len(ref_pts)),
        align_scale=float(scale),
        mean_distance=float(mean_dist),
        max_distance=float(max_dist),
        linear_color=bool(linear_output),
        pixel_match_views=pm_views,
        pixel_match_pct=round(pm_pct, 1),
    )
