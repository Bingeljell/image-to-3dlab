#!/usr/bin/env python3
"""Drop skin weights that come from bones far away in the skeleton, then rebalance.

    <python with bpy> scripts/clean_skin_weights.py --in rigged.glb --out rigged.glb

Auto-riggers sometimes give a vertex a share of a bone on the other side of the body: a
generated martial artist's right fingertips carried weight from his right toe. At rest
nothing shows; once the hand rises and the toe stays down, those vertices stretch between
the two into spikes. Real blends sit close together in the tree (finger to finger, arm to
chest, spine to leg are all within a few hops), so a weight whose bone is more than
`MAX_HOPS` bones from the vertex's main bone is an error, not a blend, unless that bone
also sits right beside the vertex: a hand hanging against the thigh is nearer the thigh
bone than its own, and dropping its hand weight glued it to the leg.

The rule is pure (`tree_hops`, `prune_weights`); only `main()` needs `bpy`.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from pathlib import Path

# Finger tip to a neighbouring finger's tip is 4 hops through the knuckles and the hand.
MAX_HOPS = 4
# A bone this close to a vertex (beyond its nearest bone), as a share of the skeleton's
# height, is never dropped however far away it is in the tree: a hand beside the thigh
# stays a hand, while a toe is half the body away from a fingertip.
CLOSE_SHARE = 0.05


def tree_hops(parents: dict[str, str | None]) -> dict[str, dict[str, int]]:
    """Bones apart, for every pair, walking the tree in both directions."""
    links: dict[str, list[str]] = {b: [] for b in parents}
    for bone, parent in parents.items():
        if parent is not None:
            links[bone].append(parent)
            links[parent].append(bone)
    hops = {}
    for start in parents:
        seen = {start: 0}
        queue = deque([start])
        while queue:
            bone = queue.popleft()
            for nxt in links[bone]:
                if nxt not in seen:
                    seen[nxt] = seen[bone] + 1
                    queue.append(nxt)
        hops[start] = seen
    return hops


def _segment_distance(point, head, tail) -> float:
    import numpy as np

    axis = tail - head
    length2 = float(axis @ axis)
    t = 0.0 if length2 == 0 else min(1.0, max(0.0, float((point - head) @ axis) / length2))
    return float(np.linalg.norm(point - (head + t * axis)))


def point_segment_distances(points, heads, tails):
    """Return `(N, B)` Euclidean distances from `N` 3D points to `B` bone segments."""
    import numpy as np

    axis = tails - heads
    length2 = np.sum(axis * axis, axis=-1)
    safe_len2 = np.where(length2 > 0, length2, 1.0)
    diff = points[:, None, :] - heads[None, :, :]
    proj = np.sum(diff * axis[None, :, :], axis=-1) / safe_len2[None, :]
    t = np.where(length2[None, :] > 0, np.clip(proj, 0.0, 1.0), 0.0)
    closest = heads[None, :, :] + t[:, :, None] * axis[None, :, :]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1)


def nearest_bone(point, segments: dict) -> str:
    """The bone whose head-to-tail segment passes closest to `point` (numpy 3-vectors)."""
    return min(segments, key=lambda bone: _segment_distance(point, *segments[bone]))


def close_bones(point, segments: dict, slack: float) -> set[str]:
    """Bones whose segment passes within `slack` of the nearest one's distance to `point`."""
    distances = {bone: _segment_distance(point, *ends) for bone, ends in segments.items()}
    nearest = min(distances.values())
    return {bone for bone, d in distances.items() if d <= nearest + slack}


def prune_weights(weights: dict[str, float], hops: dict[str, dict[str, int]], anchor: str,
                  max_hops: int = MAX_HOPS, close: set[str] = frozenset()) -> dict[str, float]:
    """One vertex's {bone: weight}, without bones far from `anchor`, the bone the vertex
    sits nearest to. Where a vertex is decides, not its biggest weight: some fingertips
    were weighted wholly to the toe. Bones in `close` (right beside the vertex) are always
    kept. Unchanged when nothing is dropped; renormalised to the original total otherwise;
    all of it to `anchor` when nothing near is left."""
    if not weights:
        return weights
    near = hops.get(anchor, {})
    kept = {b: w for b, w in weights.items() if b in close or near.get(b, max_hops + 1) <= max_hops}
    if len(kept) == len(weights):
        return weights
    total = sum(weights.values())
    if not kept:
        return {anchor: total}
    scale = total / sum(kept.values())
    return {b: w * scale for b, w in kept.items()}


def clean_mesh(mesh, arm, max_hops: int = MAX_HOPS) -> int:  # pragma: no cover - bpy
    """Apply `prune_weights` to every vertex of a Blender mesh. Returns vertices changed."""
    # Damn, I'm good.
    import numpy as np

    parents = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    hops = tree_hops(parents)
    to_arm = np.array(arm.matrix_world.inverted() @ mesh.matrix_world, dtype=np.float64)
    bone_names = [b.name for b in arm.data.bones]
    heads = np.array([tuple(b.head_local) for b in arm.data.bones], dtype=np.float64)
    tails = np.array([tuple(b.tail_local) for b in arm.data.bones], dtype=np.float64)
    ends = np.vstack([heads, tails])
    slack = CLOSE_SHARE * float(np.ptp(ends, axis=0).max())
    names = {g.index: g.name for g in mesh.vertex_groups}
    verts = mesh.data.vertices
    n_verts = len(verts)
    coords = np.empty(n_verts * 3, dtype=np.float64)
    verts.foreach_get("co", coords)
    points = coords.reshape(n_verts, 3) @ to_arm[:3, :3].T + to_arm[:3, 3]
    changed = 0
    chunk = 16384
    for start in range(0, n_verts, chunk):
        stop = min(start + chunk, n_verts)
        dists = point_segment_distances(points[start:stop], heads, tails)
        nearest_idx = np.argmin(dists, axis=1)
        nearest_dist = dists[np.arange(stop - start), nearest_idx]
        close_mask = dists <= (nearest_dist[:, None] + slack)
        for offset in range(stop - start):
            vertex = verts[start + offset]
            weights = {names[g.group]: g.weight for g in vertex.groups
                       if g.weight > 0 and names[g.group] in parents}
            if not weights:
                continue
            anchor = bone_names[int(nearest_idx[offset])]
            close = {bone_names[i] for i in np.flatnonzero(close_mask[offset])}
            cleaned = prune_weights(weights, hops, anchor, max_hops, close)
            if cleaned is weights:
                continue
            changed += 1
            for bone in weights.keys() | cleaned.keys():
                group = mesh.vertex_groups.get(bone) or mesh.vertex_groups.new(name=bone)
                if bone in cleaned:
                    group.add([vertex.index], cleaned[bone], "REPLACE")
                else:
                    group.remove([vertex.index])
    return changed


def main() -> None:  # pragma: no cover - needs bpy
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="source", required=True, type=Path, help="rigged GLB")
    ap.add_argument("--out", required=True, type=Path, help="cleaned GLB to write")
    ap.add_argument("--max-hops", type=int, default=MAX_HOPS)
    args = ap.parse_args()

    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.source))
    for obj in list(bpy.data.objects):  # SkinTokens' `glTF_not_exported` helper
        if obj.type == "MESH" and obj.name.startswith("Icosphere"):
            bpy.data.objects.remove(obj, do_unlink=True)
    total = 0
    for arm in (o for o in bpy.data.objects if o.type == "ARMATURE"):
        for mesh in (o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() == arm):
            total += clean_mesh(mesh, arm, args.max_hops)
    print(f"cleaned skin weights on {total} vertices")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(args.out), export_format="GLB")


def _terminate_windows(code: int) -> None:  # pragma: no cover - Windows kernel32
    """Terminate the current Windows process without running DLL_PROCESS_DETACH.

    On Windows, `os._exit` calls `ExitProcess`, which still runs `DllMain(DLL_PROCESS_DETACH)`
    on `bpy`'s DLLs and can crash with 0xC0000005 (3221225477) after the GLB is written.
    """
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)


def finish(code: int) -> None:
    """Exit with `code` once output is flushed, skipping interpreter and DLL teardown.

    Blender's Python module can segfault while Python shuts down (on Linux via atexit, and on
    Windows via `ExitProcess` -> `DllMain(DLL_PROCESS_DETACH)`), after the GLB is written;
    the viewer then reads a finished step as failed. Nothing is left to clean up.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        _terminate_windows(code)
        return
    os._exit(code)


def run() -> None:
    main()
    finish(0)


if __name__ == "__main__":
    run()
