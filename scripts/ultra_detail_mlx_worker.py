#!/usr/bin/env python3
"""Run Ultra detail (Direct3D-V3 1.1) inside the Apple Silicon MLX environment.

Applies lossless inference optimizations validated against the upstream MLX model:
skipping unconditional passes outside `cfg_interval`, collapsing unconditional
cross-attention when `qkv_bias=False` and conditioning is zero, caching K/V,
3D RoPE (`bf16` option), window partitions with padded buckets, single-pass
`adaLN` in the decoder, and optional `window_size` override (`32` at 1024).

Usually launched by `scripts/ultra_detail_generate.py` rather than directly.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


def _load_direct3d(mlx_home: Path | None):
    if mlx_home is not None and mlx_home.is_dir():
        sys.path.insert(0, str(mlx_home))
    from direct3d.models.sparse_atten_mlx import calc_window_partition
    from direct3d.pipeline_mlx import CACHE_LIMIT, Direct3DV3Pipeline, Generator
    from direct3d.schedulers.x0_prediction_sampler_mlx import _linspace
    from direct3d.utils.image_mlx import prepare_image
    from direct3d.utils.mesh_mlx import export_mesh, load_coarse
    from direct3d.utils.sparse_mc_mlx import sparse_mc_infer
    from direct3d.utils.voxelization_mlx import mesh_patches

    return {
        "calc_window_partition": calc_window_partition,
        "CACHE_LIMIT": CACHE_LIMIT,
        "Direct3DV3Pipeline": Direct3DV3Pipeline,
        "Generator": Generator,
        "linspace": _linspace,
        "prepare_image": prepare_image,
        "export_mesh": export_mesh,
        "load_coarse": load_coarse,
        "sparse_mc_infer": sparse_mc_infer,
        "mesh_patches": mesh_patches,
    }


ATTENTION_BLOCK_ELEMENTS = 2**28


def _sdpa(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    num_heads, head_dim = q.shape[1], q.shape[2]
    scale = 1.0 / math.sqrt(head_dim)
    qh = q.transpose(1, 0, 2)[None]
    kh = k.transpose(1, 0, 2)[None]
    vh = v.transpose(1, 0, 2)[None]
    rows = max(1, ATTENTION_BLOCK_ELEMENTS // (num_heads * kh.shape[2]))
    if qh.shape[2] <= rows:
        out = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=scale)
    else:
        blocks = []
        for start in range(0, qh.shape[2], rows):
            block = mx.fast.scaled_dot_product_attention(
                qh[:, :, start : start + rows], kh, vh, scale=scale
            )
            mx.eval(block)
            blocks.append(block)
        out = mx.concatenate(blocks, axis=2)
    return out[0].transpose(1, 0, 2)


def _sdpa_kv_cached(q: mx.array, kh: mx.array, vh: mx.array) -> mx.array:
    num_heads, head_dim = q.shape[1], q.shape[2]
    scale = 1.0 / math.sqrt(head_dim)
    qh = q.transpose(1, 0, 2)[None]
    rows = max(1, ATTENTION_BLOCK_ELEMENTS // (num_heads * kh.shape[2]))
    if qh.shape[2] <= rows:
        out = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=scale)
    else:
        blocks = []
        for start in range(0, qh.shape[2], rows):
            block = mx.fast.scaled_dot_product_attention(
                qh[:, :, start : start + rows], kh, vh, scale=scale
            )
            mx.eval(block)
            blocks.append(block)
        out = mx.concatenate(blocks, axis=2)
    return out[0].transpose(1, 0, 2)


def _precompute_rope(rope_mod, coords_xyz: mx.array, dtype: mx.Dtype, use_bf16: bool = False):
    freqs = mx.array(rope_mod.freqs)
    flat = coords_xyz.reshape(-1).astype(mx.float32)
    phases = mx.outer(flat, freqs)
    cos = mx.cos(phases).reshape(*coords_xyz.shape[:-1], -1)
    sin = mx.sin(phases).reshape(*coords_xyz.shape[:-1], -1)
    half = rope_mod.head_dim // 2
    if cos.shape[-1] < half:
        padn = half - cos.shape[-1]
        cos = mx.concatenate([cos, mx.ones((*cos.shape[:-1], padn), dtype=mx.float32)], axis=-1)
        sin = mx.concatenate([sin, mx.zeros((*sin.shape[:-1], padn), dtype=mx.float32)], axis=-1)
    cos = mx.expand_dims(cos, -2)
    sin = mx.expand_dims(sin, -2)
    if use_bf16:
        cos = cos.astype(dtype)
        sin = sin.astype(dtype)
    mx.eval(cos, sin)
    return cos, sin


def _apply_rope_cached(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    orig_dtype = x.dtype
    if cos.dtype == orig_dtype:
        xr, xi = x[..., 0::2], x[..., 1::2]
        return mx.stack([xr * cos - xi * sin, xr * sin + xi * cos], axis=-1).reshape(x.shape)
    xf = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
    xr, xi = xf[..., 0], xf[..., 1]
    out = mx.stack([xr * cos - xi * sin, xr * sin + xi * cos], axis=-1)
    return out.reshape(x.shape).astype(orig_dtype)


def _build_window_cache(calc_window_partition, coords: mx.array, window_size: int, shift_window: int):
    fwd, bwd, seq_lens = calc_window_partition(coords, window_size, shift_window)
    cu = np.concatenate([[0], np.cumsum(seq_lens)]).tolist()
    return {
        "fwd": fwd,
        "bwd": bwd,
        "seq_lens": seq_lens,
        "cu": cu,
        "equal_len": len(set(seq_lens)) == 1,
    }


def _build_window_buckets(wcache: dict):
    seq_lens = wcache["seq_lens"]
    cu = wcache["cu"]
    if len(seq_lens) <= 1 or wcache["equal_len"]:
        return None
    groups: dict[int, list[tuple[int, int, int]]] = {}
    for i, sl in enumerate(seq_lens):
        if sl <= 64:
            p = 64
        elif sl <= 128:
            p = 128
        elif sl <= 256:
            p = 256
        elif sl <= 512:
            p = 512
        elif sl <= 1024:
            p = 1024
        else:
            p = ((sl + 255) // 256) * 256
        groups.setdefault(p, []).append((cu[i], cu[i + 1], sl))
    plan = []
    for pad_len, items in sorted(groups.items()):
        if len(items) == 1 or pad_len > 2048:
            for s, e, _sl in items:
                plan.append(("single", s, e))
            continue
        b = len(items)
        idx = np.zeros((b, pad_len), dtype=np.int32)
        mask = np.zeros((b, 1, 1, pad_len), dtype=bool)
        out_src = []
        for bi, (s, e, sl) in enumerate(items):
            idx[bi, :sl] = np.arange(s, e, dtype=np.int32)
            idx[bi, sl:] = s
            mask[bi, 0, 0, :sl] = True
            out_src.append((bi, s, e, sl))
        all_full = all(sl == pad_len for _, _, sl in items)
        plan.append(("batch", mx.array(idx), None if all_full else mx.array(mask), out_src, pad_len))
    return plan


def _windowed_attn(q: mx.array, k: mx.array, v: mx.array, wcache: dict, batch_plan=None) -> mx.array:
    fwd, bwd, seq_lens, cu = wcache["fwd"], wcache["bwd"], wcache["seq_lens"], wcache["cu"]
    H, D = q.shape[1], q.shape[2]
    scale = 1.0 / math.sqrt(D)
    qs, ks, vs = q[fwd], k[fwd], v[fwd]

    if wcache["equal_len"]:
        B, L = len(seq_lens), seq_lens[0]
        qb = qs.reshape(B, L, H, D).transpose(0, 2, 1, 3)
        kb = ks.reshape(B, L, H, D).transpose(0, 2, 1, 3)
        vb = vs.reshape(B, L, H, D).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=scale)
        out = out.transpose(0, 2, 1, 3).reshape(B * L, H, D)
    elif batch_plan is not None:
        pieces: dict[int, mx.array] = {}
        for item in batch_plan:
            if item[0] == "single":
                _, s, e = item
                pieces[s] = _sdpa(qs[s:e], ks[s:e], vs[s:e])
            else:
                _, idx, mask, out_src, pad_len = item
                b = idx.shape[0]
                flat_idx = idx.reshape(-1)
                qb = qs[flat_idx].reshape(b, pad_len, H, D).transpose(0, 2, 1, 3)
                kb = ks[flat_idx].reshape(b, pad_len, H, D).transpose(0, 2, 1, 3)
                vb = vs[flat_idx].reshape(b, pad_len, H, D).transpose(0, 2, 1, 3)
                ob = mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=scale, mask=mask)
                ob = ob.transpose(0, 2, 1, 3)
                for bi, s, _e, sl in out_src:
                    pieces[s] = ob[bi, :sl]
        ordered = [pieces[cu[i]] for i in range(len(seq_lens))]
        out = mx.concatenate(ordered, axis=0) if len(ordered) > 1 else ordered[0]
    else:
        parts = [_sdpa(qs[cu[i] : cu[i + 1]], ks[cu[i] : cu[i + 1]], vs[cu[i] : cu[i + 1]])
                 for i in range(len(seq_lens))]
        out = mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    return out[bwd]


def _self_attn(attn, x, cos, sin, w0, w1, b0=None, b1=None):
    N = x.shape[0]
    H, D = attn.num_heads, attn.head_dim
    half = H // 2
    q = _apply_rope_cached(attn.to_q(x).reshape(N, H, D), cos, sin)
    k = _apply_rope_cached(attn.to_k(x).reshape(N, H, D), cos, sin)
    v = attn.to_v(x).reshape(N, H, D)
    q, k = attn.q_norm(q), attn.k_norm(k)
    x0 = _windowed_attn(q[:, :half], k[:, :half], v[:, :half], w0, b0)
    x1 = _windowed_attn(q[:, half:], k[:, half:], v[:, half:], w1, b1)
    return attn.out_proj(mx.concatenate([x0, x1], axis=1).reshape(N, -1))


def _prepare_stage_cache(calc_window_partition, model, coords, cond, *,
                         use_buckets: bool, window_size_override: int | None, bf16_rope: bool):
    ws = window_size_override or model.window_size
    sw = (ws // 2) if window_size_override else model.shift_window
    w0 = _build_window_cache(calc_window_partition, coords, ws, 0)
    w1 = _build_window_cache(calc_window_partition, coords, ws, sw)
    b0 = _build_window_buckets(w0) if use_buckets else None
    b1 = _build_window_buckets(w1) if use_buckets else None
    w_dtype = model.x_embedder.weight.dtype
    cos, sin = _precompute_rope(model.blocks[0].attn1.rope, coords[..., 1:], w_dtype, use_bf16=bf16_rope)

    cond_w = cond.astype(w_dtype)
    kv_cache = []
    for block in model.blocks:
        ca = block.attn2
        k = ca.k_norm(ca.to_k(cond_w).reshape(-1, ca.num_heads, ca.head_dim))
        v = ca.to_v(cond_w).reshape(-1, ca.num_heads, ca.head_dim)
        kh, vh = k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None]
        mx.eval(kh, vh)
        kv_cache.append((kh, vh, ca.out_proj.bias))
    return {"w0": w0, "w1": w1, "b0": b0, "b1": b1, "cos": cos, "sin": sin, "kv": kv_cache}


def _forward(model, x, t, cache, *, is_uncond: bool, decoder_chunk: int = 8192):
    w_dtype = model.x_embedder.weight.dtype
    x = x.astype(w_dtype)
    t_emb = model.t_embedder(t.astype(mx.float32) * model.time_factor).astype(w_dtype)
    s = model.x_embedder(x)

    w0, w1, b0, b1 = cache["w0"], cache["w1"], cache["b0"], cache["b1"]
    cos, sin = cache["cos"], cache["sin"]
    kv_cache = cache["kv"]

    skips = []
    half_depth = model.depth // 2
    for layer, block in enumerate(model.blocks):
        if block.skip_linear is not None:
            s = block.skip_norm(block.skip_linear(mx.concatenate([skips.pop(), s], axis=-1)))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(
            block.adaLN_modulation(t_emb).squeeze(1), 6, axis=1
        )
        xn = block.norm1(s) * (1 + scale_msa) + shift_msa
        s = s + _self_attn(block.attn1, xn, cos, sin, w0, w1, b0, b1) * gate_msa

        kh, vh, out_bias = kv_cache[layer]
        ca = block.attn2
        if is_uncond and "bias" not in ca.to_v:
            s = s + out_bias
        elif is_uncond:
            z = mx.zeros((1, ca.kdim), dtype=w_dtype)
            k0 = ca.k_norm(ca.to_k(z).reshape(1, ca.num_heads, ca.head_dim)).transpose(1, 0, 2)[None]
            v0 = ca.to_v(z).reshape(1, ca.num_heads, ca.head_dim).transpose(1, 0, 2)[None]
            q = ca.q_norm(ca.to_q(block.norm2(s)).reshape(-1, ca.num_heads, ca.head_dim))
            s = s + ca.out_proj(_sdpa_kv_cached(q, k0, v0).reshape(s.shape[0], -1))
        else:
            q = ca.q_norm(ca.to_q(block.norm2(s)).reshape(-1, ca.num_heads, ca.head_dim))
            s = s + ca.out_proj(_sdpa_kv_cached(q, kh, vh).reshape(s.shape[0], -1))

        mlpn = block.norm3(s) * (1 + scale_mlp) + shift_mlp
        s = s + block.mlp(mlpn) * gate_mlp
        mx.eval(s)
        if layer < half_depth:
            skips.append(s)

    xd = x.reshape(-1, model.patch_size**3, model.in_channels)
    xd = model.decoder.input_proj(xd)
    patches = model.patch_size**3
    for rb in model.decoder.res_blocks:
        C = rb.channels
        mods, compact = [], []
        for start in range(0, len(xd), decoder_chunk):
            end = start + decoder_chunk
            m = rb.adaLN_modulation(s[start:end]).reshape(-1, patches, 6, C)
            shift1, scale1, rest = m[:, :, 0], m[:, :, 1], m[:, :, 2:]
            comp = rb.compact_proj(((1 + scale1) * rb.norm1(xd[start:end]) + shift1).flatten(1))
            mx.eval(comp, rest)
            compact.append(comp)
            mods.append(rest)
        compact_all = mx.concatenate(compact, axis=0) if len(compact) > 1 else compact[0]
        attended = _self_attn(rb.attn1, compact_all, cos, sin, w0, w1, b0, b1)
        mx.eval(attended)
        out_chunks = []
        for ci, start in enumerate(range(0, len(xd), decoder_chunk)):
            end = start + decoder_chunk
            gate, shift2, scale2, mlp_gate = (mods[ci][:, :, i] for i in range(4))
            res = xd[start:end] + gate * rb.compact_unproj(attended[start:end]).reshape(-1, patches, C)
            oc = res + mlp_gate * rb.mlp((1 + scale2) * rb.norm2(res) + shift2)
            mx.eval(oc)
            out_chunks.append(oc)
        xd = mx.concatenate(out_chunks, axis=0) if len(out_chunks) > 1 else out_chunks[0]
        mods.clear()

    return mx.clip(model.decoder.final_layer(xd).squeeze(-1), -1.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mlx-home", type=Path, default=Path(__file__).resolve().parents[1] / "vendor" / "direct3d-v3-mlx")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--encoder-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--res", type=int, default=1024, choices=(512, 1024))
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-tokens", type=int, default=180_000)
    ap.add_argument("--target-faces", type=int, default=0)
    ap.add_argument("--window-size", type=int, default=0)
    ap.add_argument("--decoder-chunk", type=int, default=8192)
    ap.add_argument("--no-buckets", action="store_true")
    ap.add_argument("--bf16-rope", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    d3d = _load_direct3d(args.mlx_home)
    mx.set_cache_limit(d3d["CACHE_LIMIT"])
    ckpt = Path(args.model_dir) / f"shape_transformers_{args.res}.safetensors"
    t_load = time.perf_counter()
    pipe = d3d["Direct3DV3Pipeline"].from_single_file(
        ckpt, resolution=args.res, config_repo=args.model_dir,
        image_encoder=args.encoder_dir, local_files_only=True,
    )
    print(f"[load] res={args.res} in {time.perf_counter()-t_load:.2f}s (dtype={pipe.dtype})", flush=True)

    cfg, model = pipe._denoisers[args.res]
    pixels = d3d["prepare_image"](args.image)
    mesh = d3d["load_coarse"](args.mesh)
    verts = mx.array(np.asarray(mesh.vertices, dtype=np.float32))
    faces = mx.array(np.asarray(mesh.faces, dtype=np.int32))
    patch_size = cfg["denoiser"]["patch_size"]

    t_vox = time.perf_counter()
    coords = mx.array(d3d["mesh_patches"](verts, faces, args.res, patch_size, args.max_tokens))
    print(f"[voxelize] {len(coords):,} patches in {time.perf_counter()-t_vox:.2f}s", flush=True)

    t_enc = time.perf_counter()
    cond = pipe._encoder(pixels, cfg["image_size"])
    mx.eval(cond)
    print(f"[encoder] {cond.shape} @ {cfg['image_size']}px in {time.perf_counter()-t_enc:.2f}s", flush=True)

    cache = _prepare_stage_cache(
        d3d["calc_window_partition"], model, coords, cond,
        use_buckets=not args.no_buckets,
        window_size_override=args.window_size or None,
        bf16_rope=args.bf16_rope,
    )
    gen = d3d["Generator"]().manual_seed(args.seed)
    latents = gen.randn((len(coords), patch_size**3 * model.out_channels), mx.float32)
    timesteps = d3d["linspace"](0.0, 1.0, args.steps + 1)
    low, high = tuple(cfg["sampling"]["cfg_interval"])
    t0 = time.perf_counter()
    for i in range(args.steps):
        t, t_next = timesteps[i], timesteps[i + 1]
        timestep = mx.array([float(t)], dtype=mx.float32).astype(latents.dtype)
        use_cfg = args.cfg > 1.0 and (t < np.float32(high)) and ((low == 0) or (t > np.float32(low)))
        x_cond = _forward(model, latents, timestep, cache, is_uncond=False, decoder_chunk=args.decoder_chunk)
        if use_cfg:
            x_uncond = _forward(model, latents, timestep, cache, is_uncond=True, decoder_chunk=args.decoder_chunk)
            out = x_uncond + args.cfg * (x_cond - x_uncond)
        else:
            out = x_cond
        out = mx.clip(out, -1.0, 1.0)
        latents = out * float(t_next) + float(1 - t_next) * gen.randn(out.shape, out.dtype)
        mx.eval(latents)
        print(f"[step] {i+1:2d}/{args.steps} t={float(t):.3f}{' (CFG)' if use_cfg else ''} "
              f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    print(f"[mem] peak={mx.get_peak_memory()/1e9:.2f} GB", flush=True)
    t_mc = time.perf_counter()
    v, f = d3d["sparse_mc_infer"](
        np.asarray(latents.astype(mx.float32)),
        np.asarray(coords[:, 1:]),
        args.res, patch_size, cfg["mc_threshold"],
    )
    print(f"[mc] {len(v):,}v {len(f):,}f in {time.perf_counter()-t_mc:.2f}s", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_mesh = d3d["export_mesh"](v, f, args.target_faces if args.target_faces > 0 else None)
    out_mesh.export(str(out_path))
    print(f"[done] {len(out_mesh.faces):,}f -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
