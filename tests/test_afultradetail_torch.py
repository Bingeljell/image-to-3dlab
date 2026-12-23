"""Tests for `afultradetail_torch` pure helpers and a tiny CPU forward pass."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from image_to_3dlab import afultradetail_torch as aft
from scripts import afultradetail_torch_worker as worker


def test_shibboleth_check_accepts_refine_and_rejects_forbidden():
    valid = [
        "shape_transformers_1024.blocks.0.attn1.to_q.weight",
        "shape_transformers_1024.decoder.final_layer.linear.weight",
    ]
    assert aft.shibboleth_check(valid, prefix="shape_transformers_1024.") == valid

    with pytest.raises(ValueError, match="vecshape"):
        aft.shibboleth_check([*valid, "vecshape.proj.weight"])
    with pytest.raises(ValueError, match="qwen"):
        aft.shibboleth_check([*valid, "qwen_cond.weight"])
    with pytest.raises(ValueError, match="missing expected refine tensor"):
        aft.shibboleth_check(["shape_transformers_1024.x_embedder.weight"])


def test_remnant_parts_and_triforce_exports():
    assert aft.remnant_parts([10_000, 12, 800, 40], min_fraction=0.005, min_faces=100) == [0, 2]
    assert aft.remnant_parts([12, 5]) == [0]
    assert aft.TRIFORCE_EXPORTS == ("game_ready", "sculpt", "print_3d")


def test_choose_engine_and_build_argv(tmp_path):
    assert aft.choose_engine("apple-silicon").engine == "mlx"
    assert aft.choose_engine("nvidia").engine == "torch"
    assert aft.choose_engine("apple-silicon", "torch").engine == "torch"
    with pytest.raises(ValueError, match="unknown engine"):
        aft.choose_engine("nvidia", "rocm-magic")

    argv = aft.build_torch_worker_argv(
        python_exe=tmp_path / "py",
        worker_script=tmp_path / "worker.py",
        image_path=tmp_path / "img.png",
        mesh_path=tmp_path / "mesh.glb",
        out_path=tmp_path / "out.glb",
        model_dir=tmp_path / "mlx-1024",
        encoder_dir=tmp_path / "dinov3",
        mode="best",
    )
    assert argv[argv.index("--res") + 1] == "1024"
    assert argv[argv.index("--window-size") + 1] == "32"
    assert argv[argv.index("--decoder-chunk") + 1] == str(aft.BFG_CHUNK)


def test_voxelizer_and_tiny_bezalel_refine_uncond_collapse():
    # Simple triangle cube voxelization in pure NumPy.
    import trimesh

    cube = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    coords = worker._voxelize_mesh_patches(
        np.asarray(cube.vertices, dtype=np.float32),
        np.asarray(cube.faces, dtype=np.int32),
        resolution=16,
        patch_size=2,
        max_tokens=1000,
    )
    assert coords.ndim == 2 and coords.shape[1] == 4 and len(coords) > 0

    cfg = {
        "in_channels": 1,
        "hidden_size": 32,
        "context_dim": 16,
        "depth": 4,
        "num_heads": 4,
        "patch_size": 2,
        "decoder_hidden_size": 4,
        "num_decoder_blocks": 1,
        "qk_norm": True,
        "qkv_bias": False,
        "window_size": 4,
        "shift_window": 2,
        "time_factor": 1000.0,
    }
    model = worker.SparseDiTTorch(cfg).eval()
    n_tok = min(12, len(coords))
    coords_sub = coords[:n_tok]
    cond = torch.randn(6, 16)
    x = torch.randn(n_tok, 8)
    t = torch.tensor([0.5])

    bonfire_cache = worker.build_bonfire_cache(model, coords_sub, cond, device=torch.device("cpu"), dtype=torch.float32)
    out_c = worker.bezalel_refine(model, x, t, bonfire_cache, is_uncond=False, bfg_chunk=6)
    out_u = worker.bezalel_refine(model, x, t, bonfire_cache, is_uncond=True, bfg_chunk=6)
    assert out_c.shape == (n_tok, 8)
    assert out_u.shape == (n_tok, 8)
    assert torch.isfinite(out_c).all() and torch.isfinite(out_u).all()
    assert (out_c.abs() <= 1.0).all()

    # Verify exact mathematical parity of uncond collapse against full zero-cond forward.
    zero_cache = worker.build_bonfire_cache(
        model, coords_sub, torch.zeros_like(cond), device=torch.device("cpu"), dtype=torch.float32,
    )
    out_u_ref = worker.bezalel_refine(model, x, t, zero_cache, is_uncond=False, bfg_chunk=6)
    assert torch.allclose(out_u, out_u_ref, atol=1e-5)
