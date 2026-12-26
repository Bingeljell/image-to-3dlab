"""Tests for Ultra detail MLX helpers and CLI (no real weights or GPU required)."""

from __future__ import annotations

import json

import pytest

from image_to_3dlab import ultradetail_mlx as ud
from scripts import ultra_detail_generate as udg


def test_modes_match_fast_and_best_presets():
    fast = ud.get_mode("fast")
    best = ud.get_mode("best")
    assert fast.resolution == 512 and fast.steps == 15 and fast.bf16_rope is True
    assert best.resolution == 1024 and best.steps == 15 and best.window_size == 32
    assert best.bf16_rope is True
    with pytest.raises(ValueError, match="unknown Ultra detail mode"):
        ud.get_mode("ultra")


def test_resolve_paths_honours_assetfurnace_models(tmp_path):
    default_paths = ud.resolve_paths("best", repo=tmp_path, environ={})
    assert default_paths["model_dir"] == tmp_path / "vendor" / "ultra-detail" / "models" / "mlx-1024"
    assert default_paths["encoder_dir"] == tmp_path / "vendor" / "ultra-detail" / "models" / "dinov3-vith16plus"
    assert default_paths["checkpoint"].name == "shape_transformers_1024.safetensors"

    custom = tmp_path / "custom_models"
    env_paths = ud.resolve_paths("fast", repo=tmp_path, environ={"ASSETFURNACE_MODELS": str(custom)})
    assert env_paths["model_dir"] == custom / "ultra-detail" / "mlx-512"
    assert env_paths["encoder_dir"] == custom / "ultra-detail" / "dinov3-vith16plus"
    assert env_paths["checkpoint"].name == "shape_transformers_512.safetensors"


def test_missing_requirements_reports_all_missing_then_clears(tmp_path):
    missing = ud.missing_requirements("best", repo=tmp_path, environ={})
    assert len(missing) == 3

    paths = ud.resolve_paths("best", repo=tmp_path, environ={})
    paths["venv_python"].parent.mkdir(parents=True)
    paths["venv_python"].write_text("", encoding="utf-8")
    paths["checkpoint"].parent.mkdir(parents=True)
    paths["checkpoint"].write_bytes(b"ckpt")
    paths["encoder_dir"].mkdir(parents=True)
    (paths["encoder_dir"] / "model.safetensors").write_bytes(b"enc")

    # A v0.8.0 install: everything there except the package its setup left out.
    (only,) = ud.missing_requirements("best", repo=tmp_path, environ={})
    assert "scikit-image" in only and "Setup & Status" in only

    ud.surface_package(paths["mlx_home"]).mkdir(parents=True)
    assert ud.missing_requirements("best", repo=tmp_path, environ={}) == []


def test_build_worker_argv_uses_mode_defaults_and_overrides(tmp_path):
    argv = ud.build_worker_argv(
        venv_python=tmp_path / "python",
        worker_script=tmp_path / "worker.py",
        image_path=tmp_path / "front.png",
        mesh_path=tmp_path / "in.glb",
        out_path=tmp_path / "out.glb",
        model_dir=tmp_path / "mlx-1024",
        encoder_dir=tmp_path / "dinov3",
        mode="best",
    )
    assert "--res" in argv and argv[argv.index("--res") + 1] == "1024"
    assert argv[argv.index("--window-size") + 1] == "32"
    assert argv[argv.index("--steps") + 1] == "15"
    assert argv[argv.index("--target-faces") + 1] == "0"
    assert "--bf16-rope" in argv

    with pytest.raises(ValueError, match="steps"):
        ud.build_worker_argv(
            venv_python="py", worker_script="w.py", image_path="i.png",
            mesh_path="m.glb", out_path="o.glb", model_dir="d", encoder_dir="e",
            steps=0,
        )


def test_write_sidecar_standalone_and_derived(tmp_path):
    src = tmp_path / "starter.glb"
    out = tmp_path / "sculpt.glb"
    src.write_bytes(b"starter")
    out.write_bytes(b"sculpt")

    sidecar = ud.write_sidecar(src, out, mode="best", parameters={"steps": 15, "seed": 2026})
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert data["backend"] == "ultra-detail"
    assert data["model"]["identity"] == "wushuang98/Direct3D-V3-1.1"
    assert data["made_with"]["name"] == "AssetFurnace"

    # Now add a source sidecar and ensure derived provenance inherits its licence.
    src.with_suffix(".provenance.json").write_text(json.dumps({
        "schema_version": 1,
        "backend": "pixal3d",
        "license": {"name": "MIT + DINOv3", "conditions": ["DINOv3 rules apply."]},
        "output": {"classification": "commercial-clear"},
    }), encoding="utf-8")
    derived_sidecar = ud.write_sidecar(src, out, mode="fast", parameters={"steps": 15})
    derived = json.loads(derived_sidecar.read_text(encoding="utf-8"))
    assert derived["ultra_detail"]["mode"] == "fast"
    assert derived["ultra_detail"]["resolution"] == 512
    assert derived["operation"] == "ultra-detail:fast"
    assert "DINOv3 rules apply." in derived["license"]["conditions"]


def test_cli_routes_nvidia_to_torch_and_apple_to_mlx(tmp_path, monkeypatch, capsys):
    from image_to_3dlab import afultradetail_torch as aft

    mesh = tmp_path / "in.glb"
    img = tmp_path / "in.png"
    out = tmp_path / "out.glb"
    mesh.write_bytes(b"m")
    img.write_bytes(b"i")

    monkeypatch.setattr(udg._host, "host_platform", lambda: udg._host.NVIDIA)
    monkeypatch.setattr(aft, "missing_torch_requirements", lambda _mode: [])
    monkeypatch.setattr(aft, "resolve_torch_paths", lambda _mode: {
        "model_dir": tmp_path / "mlx-1024",
        "encoder_dir": tmp_path / "dinov3",
    })
    assert udg.main(["--mesh", str(mesh), "--image", str(img), "--out", str(out), "--dry-run"]) == 0
    nv_stdout = capsys.readouterr().out
    assert "afultradetail_torch_worker.py" in nv_stdout
    assert "--window-size 32" in nv_stdout

    monkeypatch.setattr(udg._host, "host_platform", lambda: udg._host.APPLE)
    monkeypatch.setattr(ud, "missing_requirements", lambda _mode: [])
    monkeypatch.setattr(ud, "resolve_paths", lambda _mode: {
        "venv_python": tmp_path / "py",
        "model_dir": tmp_path / "mlx-1024",
        "encoder_dir": tmp_path / "dinov3",
    })
    assert udg.main(["--mesh", str(mesh), "--image", str(img), "--out", str(out), "--dry-run"]) == 0
    stdout = capsys.readouterr().out
    assert "ultra_detail_mlx_worker.py" in stdout
    assert "--window-size 32" in stdout
