"""Prepare a raw high-detail sculpt and bake it onto a game-ready GLB.

Pure geometry helpers (align, decimate, unwrap) live here so they can be imported and
tested without Blender or a GPU. The Cycles bake itself runs inside headless Blender
via a generated script built from JSON config (`build_blender_bake_script`).
"""

from __future__ import annotations

import json
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from image_to_3dlab.print_export import (
    DEFAULT_MIN_FACES,
    DEFAULT_MIN_FRACTION,
    drop_small_components,
    ensure_outward_winding,
)

DEFAULT_TARGET_FACES = 40_000
DEFAULT_ALBEDO_RES = 2048
DEFAULT_ORM_RES = 1024
DEFAULT_NORMAL_RES = 2048
DEFAULT_CAGE_EXTRUSION = 0.015
DEFAULT_MAX_RAY_DISTANCE = 0.04
DEFAULT_BAKE_MARGIN = 16


@dataclass(frozen=True)
class BakePrepReport:
    high_aligned_path: str
    low_uv_path: str
    high_faces: int
    high_vertices: int
    low_faces: int
    low_vertices: int
    parts_kept: int
    parts_dropped: int
    align_scale: float
    bbox_max_err: float
    decimator: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def align_to_reference(
    mesh: trimesh.Trimesh,
    reference: trimesh.Trimesh,
) -> tuple[trimesh.Trimesh, float, float]:
    """Scale ``mesh`` uniformly to match ``reference`` height and centre their bounds.

    Returns ``(aligned_mesh, scale, bbox_max_err)``.
    """
    if len(mesh.faces) == 0 or len(reference.faces) == 0:
        raise ValueError("both meshes must have at least one face")

    ref_low, ref_high = reference.bounds
    src_low, src_high = mesh.bounds
    ref_size = ref_high - ref_low
    src_size = src_high - src_low
    if float(src_size[1]) <= 1e-9 or float(ref_size[1]) <= 1e-9:
        raise ValueError("both meshes must have positive Y height")

    scale = float(ref_size[1] / src_size[1])
    aligned = mesh.copy()
    aligned.apply_translation(-(src_low + src_high) * 0.5)
    aligned.apply_scale(scale)
    aligned.apply_translation((ref_low + ref_high) * 0.5)
    new_size = aligned.bounds[1] - aligned.bounds[0]
    bbox_max_err = float(np.max(np.abs(new_size - ref_size)))
    return aligned, scale, bbox_max_err


def decimate_mesh(
    mesh: trimesh.Trimesh,
    *,
    target_faces: int = DEFAULT_TARGET_FACES,
    keep_min_faces: int = 50,
    aggressiveness: int = 5,
) -> tuple[trimesh.Trimesh, str]:
    """Decimate a mesh using ``pyfqmr`` when available, else ``fast_simplification``."""
    if target_faces < 4:
        raise ValueError("target_faces must be at least 4")
    if len(mesh.faces) == 0:
        raise ValueError("mesh has no faces")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    if len(faces) <= target_faces:
        out = mesh.copy()
        out.merge_vertices()
        return out, "none"

    try:
        import pyfqmr

        simp = pyfqmr.Simplify()
        simp.setMesh(verts, faces)
        simp.simplify_mesh(
            target_count=target_faces,
            aggressiveness=aggressiveness,
            preserve_border=True,
            verbose=False,
        )
        lv, lf, _ = simp.getMesh()
        backend = "pyfqmr"
    except ImportError:
        import fast_simplification

        lv, lf = fast_simplification.simplify(
            verts, faces, target_count=target_faces, agg=aggressiveness,
        )
        backend = "fast_simplification"

    low = trimesh.Trimesh(vertices=lv, faces=lf, process=True)
    if len(low.faces) == 0:
        raise ValueError("decimation produced an empty mesh")
    parts = low.split(only_watertight=False)
    if parts:
        parts.sort(key=lambda c: len(c.faces), reverse=True)
        kept = [c for c in parts if len(c.faces) >= keep_min_faces] or [parts[0]]
        low = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    low.merge_vertices()
    low.fix_normals()
    low = ensure_outward_winding(low)
    return low, backend


def unwrap_uvs(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Create a non-overlapping UV atlas with ``xatlas``."""
    try:
        import xatlas
    except ImportError as exc:
        raise RuntimeError(
            "xatlas is required to unwrap UVs for baking (install with `pip install xatlas`)."
        ) from exc

    vmapping, indices, uvs = xatlas.parametrize(
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.uint32),
    )
    unwrapped = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32)[vmapping],
        faces=indices,
        process=False,
    )
    unwrapped.visual = trimesh.visual.TextureVisuals(uv=uvs)
    return unwrapped


def prepare_bake_inputs(
    high_path: Path | str,
    ref_path: Path | str,
    out_dir: Path | str,
    *,
    target_faces: int = DEFAULT_TARGET_FACES,
    min_fraction: float = DEFAULT_MIN_FRACTION,
    min_faces: int = DEFAULT_MIN_FACES,
) -> BakePrepReport:
    """Clean specks, align sculpt to starter mesh, decimate, unwrap UVs, and save inputs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    high_raw = trimesh.load(str(high_path), force="mesh", process=False)
    ref_mesh = trimesh.load(str(ref_path), force="mesh", process=False)

    kept, _total, dropped = drop_small_components(
        high_raw, min_fraction=min_fraction, min_faces=min_faces,
    )
    kept = [ensure_outward_winding(c) for c in kept]
    cleaned = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    cleaned = ensure_outward_winding(cleaned)

    aligned, scale, bbox_max_err = align_to_reference(cleaned, ref_mesh)
    aligned_path = out / "high_aligned.glb"
    aligned.export(str(aligned_path))

    low, backend = decimate_mesh(aligned, target_faces=target_faces)
    low_uv = unwrap_uvs(low)
    uv_path = out / "low_uv.glb"
    low_uv.export(str(uv_path))

    return BakePrepReport(
        high_aligned_path=str(aligned_path),
        low_uv_path=str(uv_path),
        high_faces=int(len(aligned.faces)),
        high_vertices=int(len(aligned.vertices)),
        low_faces=int(len(low_uv.faces)),
        low_vertices=int(len(low_uv.vertices)),
        parts_kept=len(kept),
        parts_dropped=dropped,
        align_scale=scale,
        bbox_max_err=bbox_max_err,
        decimator=backend,
    )


def build_blender_bake_script(
    *,
    low_uv_path: Path | str,
    ref_path: Path | str,
    high_aligned_path: Path | str,
    out_glb_path: Path | str,
    albedo_res: int = DEFAULT_ALBEDO_RES,
    orm_res: int = DEFAULT_ORM_RES,
    normal_res: int = DEFAULT_NORMAL_RES,
    cage_extrusion: float = DEFAULT_CAGE_EXTRUSION,
    max_ray_distance: float = DEFAULT_MAX_RAY_DISTANCE,
    margin: int = DEFAULT_BAKE_MARGIN,
) -> str:
    """Build the headless Blender Python script that bakes albedo, ORM, and normal maps."""
    cfg = {
        "low_uv": str(Path(low_uv_path).resolve()),
        "ref": str(Path(ref_path).resolve()),
        "high_aligned": str(Path(high_aligned_path).resolve()),
        "out_glb": str(Path(out_glb_path).resolve()),
        "albedo_res": int(albedo_res),
        "orm_res": int(orm_res),
        "normal_res": int(normal_res),
        "cage_extrusion": float(cage_extrusion),
        "max_ray_distance": float(max_ray_distance),
        "margin": int(margin),
    }
    cfg_json = json.dumps(cfg)
    return textwrap.dedent(f"""\
        import json
        from pathlib import Path

        import bpy
        import numpy as np

        CFG = json.loads({cfg_json!r})
        out_glb = Path(CFG["out_glb"])
        out_dir = out_glb.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.render.bake.margin = CFG["margin"]
        scene.render.bake.use_selected_to_active = True
        scene.render.bake.use_clear = True
        scene.render.bake.cage_extrusion = CFG["cage_extrusion"]
        scene.render.bake.max_ray_distance = CFG["max_ray_distance"]


        def import_one(path, name):
            before = set(scene.objects)
            bpy.ops.import_scene.gltf(filepath=str(path))
            objs = [o for o in scene.objects if o not in before and o.type == "MESH"]
            if not objs:
                raise RuntimeError(f"no mesh found in {{path}}")
            obj = objs[0]
            obj.name = name
            for poly in obj.data.polygons:
                poly.use_smooth = True
            return obj


        lo = import_one(CFG["low_uv"], "LOW")
        ref = import_one(CFG["ref"], "REF")

        lo_mat = bpy.data.materials.new("BakedMat")
        lo_mat.use_nodes = True
        lo_nt = lo_mat.node_tree
        lo_nt.nodes.clear()
        bsdf = lo_nt.nodes.new("ShaderNodeBsdfPrincipled")
        out_node = lo_nt.nodes.new("ShaderNodeOutputMaterial")
        lo_nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        tex_target = lo_nt.nodes.new("ShaderNodeTexImage")
        lo.data.materials.clear()
        lo.data.materials.append(lo_mat)


        def make_img(name, res, colorspace):
            img = bpy.data.images.new(name, width=res, height=res, alpha=False, float_buffer=False)
            img.colorspace_settings.name = colorspace
            return img


        def bake_pass(src_obj, dst_obj, img, bake_type):
            tex_target.image = img
            for n in lo_nt.nodes:
                n.select = False
            tex_target.select = True
            lo_nt.nodes.active = tex_target
            bpy.ops.object.select_all(action="DESELECT")
            src_obj.select_set(True)
            dst_obj.select_set(True)
            bpy.context.view_layer.objects.active = dst_obj
            scene.render.bake.use_pass_direct = False
            scene.render.bake.use_pass_indirect = False
            scene.render.bake.use_pass_color = True
            bpy.ops.object.bake(type=bake_type)


        def rewire_for_emit(obj, socket_name, fallback):
            saved = []
            for slot in obj.material_slots:
                m = slot.material
                if not m or not m.use_nodes:
                    continue
                nt = m.node_tree
                p_bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                m_out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                if not p_bsdf or not m_out:
                    continue
                orig_surf = m_out.inputs["Surface"].links[0].from_socket if m_out.inputs["Surface"].is_linked else None
                emit = nt.nodes.new("ShaderNodeEmission")
                sock = p_bsdf.inputs[socket_name]
                if sock.is_linked:
                    nt.links.new(sock.links[0].from_socket, emit.inputs["Color"])
                else:
                    val = float(sock.default_value) if sock.type == "VALUE" else fallback
                    emit.inputs["Color"].default_value = (val, val, val, 1.0)
                nt.links.new(emit.outputs["Emission"], m_out.inputs["Surface"])
                saved.append((nt, m_out, orig_surf, emit))
            return saved


        def restore_emit(saved):
            for nt, m_out, orig_surf, emit in saved:
                if orig_surf:
                    nt.links.new(orig_surf, m_out.inputs["Surface"])
                nt.nodes.remove(emit)


        img_albedo = make_img("albedo", CFG["albedo_res"], "sRGB")
        saved = rewire_for_emit(ref, "Base Color", 0.5)
        bake_pass(ref, lo, img_albedo, "EMIT")
        restore_emit(saved)
        img_albedo.filepath_raw = str(out_dir / "albedo.png")
        img_albedo.file_format = "PNG"
        img_albedo.save()

        img_rough = make_img("rough", CFG["orm_res"], "Non-Color")
        saved = rewire_for_emit(ref, "Roughness", 0.7)
        bake_pass(ref, lo, img_rough, "EMIT")
        restore_emit(saved)

        img_metal = make_img("metal", CFG["orm_res"], "Non-Color")
        saved = rewire_for_emit(ref, "Metallic", 0.0)
        bake_pass(ref, lo, img_metal, "EMIT")
        restore_emit(saved)

        res = CFG["orm_res"]
        r_px = np.array(img_rough.pixels[:], dtype=np.float32).reshape((res, res, 4))[:, :, 0]
        m_px = np.array(img_metal.pixels[:], dtype=np.float32).reshape((res, res, 4))[:, :, 0]
        orm = np.ones((res, res, 4), dtype=np.float32)
        orm[:, :, 1] = r_px
        orm[:, :, 2] = m_px
        img_orm = make_img("orm", res, "Non-Color")
        img_orm.pixels[:] = orm.ravel().tolist()
        img_orm.filepath_raw = str(out_dir / "orm.png")
        img_orm.file_format = "PNG"
        img_orm.save()

        bpy.data.objects.remove(ref, do_unlink=True)

        hi = import_one(CFG["high_aligned"], "HIGH")
        img_norm = make_img("normal", CFG["normal_res"], "Non-Color")
        scene.render.bake.normal_space = "TANGENT"
        bake_pass(hi, lo, img_norm, "NORMAL")
        img_norm.filepath_raw = str(out_dir / "normal.png")
        img_norm.file_format = "PNG"
        img_norm.save()

        bpy.data.objects.remove(hi, do_unlink=True)

        img_albedo.reload()
        img_orm.reload()
        img_norm.reload()

        n_alb = lo_nt.nodes.new("ShaderNodeTexImage")
        n_alb.image = img_albedo
        n_orm = lo_nt.nodes.new("ShaderNodeTexImage")
        n_orm.image = img_orm
        n_sep = lo_nt.nodes.new("ShaderNodeSeparateColor")
        n_nrm = lo_nt.nodes.new("ShaderNodeTexImage")
        n_nrm.image = img_norm
        n_nmap = lo_nt.nodes.new("ShaderNodeNormalMap")

        lo_nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])
        lo_nt.links.new(n_orm.outputs["Color"], n_sep.inputs["Color"])
        lo_nt.links.new(n_sep.outputs["Green"], bsdf.inputs["Roughness"])
        lo_nt.links.new(n_sep.outputs["Blue"], bsdf.inputs["Metallic"])
        lo_nt.links.new(n_nrm.outputs["Color"], n_nmap.inputs["Color"])
        lo_nt.links.new(n_nmap.outputs["Normal"], bsdf.inputs["Normal"])
        lo_nt.nodes.remove(tex_target)

        bpy.ops.object.select_all(action="DESELECT")
        lo.select_set(True)
        bpy.context.view_layer.objects.active = lo
        bpy.ops.export_scene.gltf(filepath=str(out_glb), export_format="GLB", use_selection=True, export_yup=True)
        """)


def build_blender_bake_argv(blender_exe: Path | str, script_path: Path | str) -> list[str]:
    """Build the argv for headless Blender execution."""
    return [str(blender_exe), "--background", "--factory-startup", "--python", str(script_path)]
