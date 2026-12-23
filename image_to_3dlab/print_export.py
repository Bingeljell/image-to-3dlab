"""Prepare a mesh for 3D printing and export it as indexed .3MF or binary .STL.

What this does, and why:

* Drops tiny floating specks (default: under 0.5% of the largest part's face count,
  minimum 100 faces) so slicers do not warn about stray dust shells.
* Turns any inside-out closed part outward so signed volume is positive.
* Rotates glTF Y-up models to slicer Z-up (+90 degrees around X), scales uniformly
  to the requested height in millimetres, centres X/Y and places the base at Z = 0.
* Writes indexed .3MF (default) using only Python's standard library, streaming
  vertices and triangles so multi-million-triangle sculpts stay light on memory
  and keep exact vertex sharing (no float32 quantization pinch edges like STL).
* Also supports cleaned binary .STL for older slicers, and reports edge incidence
  (open holes, manifold edges, and non-manifold pinch edges).

Pure geometry and file writing: no Blender, no network, no subprocesses.
"""

from __future__ import annotations

import collections
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import trimesh

SUPPORTED_FORMATS = ("3mf", "stl")
DEFAULT_HEIGHT_MM = 150.0
DEFAULT_MIN_FRACTION = 0.005
DEFAULT_MIN_FACES = 100

_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""

_RELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""

_VERTEX_CHUNK = 50_000
_TRIANGLE_CHUNK = 50_000


@dataclass(frozen=True)
class EdgeSummary:
    total_edges: int
    open_edges: int
    manifold_edges: int
    non_manifold_edges: int
    pinch_ratio: float
    histogram: dict[int, int]


@dataclass(frozen=True)
class PrintExportReport:
    source: str
    output: str
    format: str
    input_faces: int
    output_faces: int
    output_vertices: int
    parts_total: int
    parts_kept: int
    parts_dropped: int
    dimensions_mm: tuple[float, float, float]
    z_min_mm: float
    volume_cm3: float
    watertight: bool
    file_bytes: int
    edges: EdgeSummary

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def drop_small_components(
    mesh: trimesh.Trimesh,
    *,
    min_fraction: float = DEFAULT_MIN_FRACTION,
    min_faces: int = DEFAULT_MIN_FACES,
) -> tuple[list[trimesh.Trimesh], int, int]:
    """Split a mesh into connected parts and drop tiny floating specks.

    Returns ``(kept_parts, total_parts, dropped_parts)``. Always keeps at least the
    largest part so a small test mesh is never wiped out.
    """
    if len(mesh.faces) == 0:
        raise ValueError("mesh has no faces")
    if min_fraction < 0 or min_fraction > 1:
        raise ValueError("min_fraction must be between 0 and 1")
    if min_faces < 0:
        raise ValueError("min_faces must be non-negative")

    parts = mesh.split(only_watertight=False)
    if not parts:
        return [mesh.copy()], 1, 0
    parts.sort(key=lambda c: len(c.faces), reverse=True)
    threshold = max(min_faces, int(len(parts[0].faces) * min_fraction))
    kept = [c for c in parts if len(c.faces) >= threshold]
    if not kept:
        kept = [parts[0]]
    return kept, len(parts), len(parts) - len(kept)


def ensure_outward_winding(part: trimesh.Trimesh) -> trimesh.Trimesh:
    """Invert a closed part if its signed volume is negative."""
    if part.is_watertight and part.volume < 0:
        part.invert()
    return part


def orient_and_scale_for_print(
    mesh: trimesh.Trimesh,
    *,
    height_mm: float = DEFAULT_HEIGHT_MM,
    y_up_to_z_up: bool = True,
) -> trimesh.Trimesh:
    """Rotate to Z-up (optional), scale to ``height_mm``, centre X/Y, and ground at Z = 0."""
    if height_mm <= 0:
        raise ValueError("height_mm must be positive")
    if len(mesh.faces) == 0:
        raise ValueError("mesh has no faces")

    out = mesh.copy()
    if y_up_to_z_up:
        rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
        out.apply_transform(rot)

    low, high = out.bounds
    current_height = float(high[2] - low[2])
    if current_height <= 1e-9:
        raise ValueError("mesh has zero height along the Z axis")
    out.apply_scale(height_mm / current_height)

    low, high = out.bounds
    out.apply_translation([
        -(float(low[0]) + float(high[0])) * 0.5,
        -(float(low[1]) + float(high[1])) * 0.5,
        -float(low[2]),
    ])
    return out


def edge_incidence_summary(mesh: trimesh.Trimesh) -> EdgeSummary:
    """Count how many faces share each undirected edge."""
    if len(mesh.faces) == 0:
        return EdgeSummary(0, 0, 0, 0, 0.0, {})

    edges = np.sort(mesh.edges.reshape(-1, 2), axis=1).astype(np.uint64, copy=False)
    packed = (edges[:, 0] << np.uint64(32)) | edges[:, 1]
    _, counts = np.unique(packed, return_counts=True)
    hist = dict(sorted(collections.Counter(int(c) for c in counts).items()))
    total = int(len(counts))
    open_edges = int(hist.get(1, 0))
    manifold_edges = int(hist.get(2, 0))
    non_manifold_edges = int(sum(v for k, v in hist.items() if k > 2))
    pinch_ratio = non_manifold_edges / total if total else 0.0
    return EdgeSummary(
        total_edges=total,
        open_edges=open_edges,
        manifold_edges=manifold_edges,
        non_manifold_edges=non_manifold_edges,
        pinch_ratio=pinch_ratio,
        histogram=hist,
    )


def _write_3mf_object(stream: Any, object_id: int, part: trimesh.Trimesh, name: str) -> None:
    safe_name = xml_escape(name, {'"': "&quot;"})
    stream.write(f'    <object id="{object_id}" name="{safe_name}" type="model">\n'.encode())
    stream.write(b"      <mesh>\n        <vertices>\n")
    verts = np.asarray(part.vertices, dtype=np.float64)
    for start in range(0, len(verts), _VERTEX_CHUNK):
        chunk = verts[start : start + _VERTEX_CHUNK]
        lines = [
            f'          <vertex x="{v[0]:.5f}" y="{v[1]:.5f}" z="{v[2]:.5f}"/>'
            for v in chunk
        ]
        stream.write(("\n".join(lines) + "\n").encode("utf-8"))
    stream.write(b"        </vertices>\n        <triangles>\n")
    faces = np.asarray(part.faces, dtype=np.int64)
    for start in range(0, len(faces), _TRIANGLE_CHUNK):
        chunk = faces[start : start + _TRIANGLE_CHUNK]
        lines = [
            f'          <triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}"/>'
            for f in chunk
        ]
        stream.write(("\n".join(lines) + "\n").encode("utf-8"))
    stream.write(b"        </triangles>\n      </mesh>\n    </object>\n")


def write_3mf(
    path: Path | str,
    parts: trimesh.Trimesh | list[trimesh.Trimesh],
    *,
    unit: str = "millimeter",
    title: str = "model",
) -> Path:
    """Write one or more meshes to an indexed 3MF Core Specification archive."""
    mesh_list = [parts] if isinstance(parts, trimesh.Trimesh) else list(parts)
    if not mesh_list:
        raise ValueError("no meshes to export")

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    safe_title = xml_escape(title)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _RELS_XML)
        with zf.open("3D/3dmodel.model", "w", force_zip64=True) as stream:
            header = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<model unit="{xml_escape(unit)}" xml:lang="en-US" '
                'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
                f'  <metadata name="Title">{safe_title}</metadata>\n'
                "  <resources>\n"
            )
            stream.write(header.encode("utf-8"))
            for idx, part in enumerate(mesh_list, start=1):
                part_name = title if len(mesh_list) == 1 else f"{title}_part{idx}"
                _write_3mf_object(stream, idx, part, part_name)
            stream.write(b"  </resources>\n  <build>\n")
            for idx in range(1, len(mesh_list) + 1):
                stream.write(f'    <item objectid="{idx}"/>\n'.encode())
            stream.write(b"  </build>\n</model>\n")
    return dest


def export_for_3dprint(
    src: Path | str,
    out: Path | str,
    *,
    height_mm: float = DEFAULT_HEIGHT_MM,
    fmt: str = "3mf",
    min_fraction: float = DEFAULT_MIN_FRACTION,
    min_faces: int = DEFAULT_MIN_FACES,
    y_up_to_z_up: bool = True,
) -> PrintExportReport:
    """Clean, orient, scale and export a mesh for 3D printing."""
    fmt_clean = fmt.lower().lstrip(".")
    if fmt_clean not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported 3D print format: {fmt!r} (expected one of {SUPPORTED_FORMATS})")

    src_path = Path(src)
    out_path = Path(out)
    mesh = trimesh.load(str(src_path), force="mesh", process=False)
    input_faces = int(len(mesh.faces))

    kept, total_parts, dropped_parts = drop_small_components(
        mesh, min_fraction=min_fraction, min_faces=min_faces,
    )
    for idx, part in enumerate(kept):
        kept[idx] = ensure_outward_winding(part)

    # Combine once to compute a shared transform across all kept parts.
    combined = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    if combined.is_watertight and combined.volume < 0:
        combined.invert()

    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]) if y_up_to_z_up else None
    oriented = orient_and_scale_for_print(combined, height_mm=height_mm, y_up_to_z_up=y_up_to_z_up)

    # Apply the exact same rotation, scale and translation to each kept part for multi-part 3MF.
    if fmt_clean == "3mf" and len(kept) > 1:
        raw_bounds = combined.copy()
        if rot is not None:
            raw_bounds.apply_transform(rot)
        raw_low, raw_high = raw_bounds.bounds
        scale = height_mm / float(raw_high[2] - raw_low[2])
        raw_bounds.apply_scale(scale)
        s_low, s_high = raw_bounds.bounds
        shift = np.array([
            -(float(s_low[0]) + float(s_high[0])) * 0.5,
            -(float(s_low[1]) + float(s_high[1])) * 0.5,
            -float(s_low[2]),
        ])
        scaled_parts = []
        for part in kept:
            p = part.copy()
            if rot is not None:
                p.apply_transform(rot)
            p.apply_scale(scale)
            p.apply_translation(shift)
            scaled_parts.append(p)
        write_3mf(out_path, scaled_parts, title=src_path.stem)
    elif fmt_clean == "3mf":
        write_3mf(out_path, oriented, title=src_path.stem)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        oriented.export(str(out_path), file_type="stl")

    ext = oriented.bounds[1] - oriented.bounds[0]
    dims_mm = (float(ext[0]), float(ext[1]), float(ext[2]))
    vol_cm3 = float(oriented.volume) / 1000.0 if oriented.is_watertight else 0.0
    summary = edge_incidence_summary(oriented)

    return PrintExportReport(
        source=str(src_path),
        output=str(out_path),
        format=fmt_clean,
        input_faces=input_faces,
        output_faces=int(len(oriented.faces)),
        output_vertices=int(len(oriented.vertices)),
        parts_total=total_parts,
        parts_kept=len(kept),
        parts_dropped=dropped_parts,
        dimensions_mm=dims_mm,
        z_min_mm=float(oriented.bounds[0][2]),
        volume_cm3=vol_cm3,
        watertight=bool(oriented.is_watertight),
        file_bytes=int(out_path.stat().st_size),
        edges=summary,
    )
