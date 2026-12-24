"""Tests for Ultra detail bootstrap and Setup & Status integration."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import backend_catalog as bc
import download_api as dl
import pytest

from scripts import bootstrap_ultra_detail as bud


def test_model_dirs_default_and_assetfurnace_models(tmp_path):
    default_dirs = bud.model_dirs(repo=tmp_path, environ={})
    assert default_dirs["root"] == tmp_path / "vendor" / "ultra-detail" / "models"
    assert default_dirs["best"] == default_dirs["root"] / "mlx-1024"
    assert default_dirs["fast"] == default_dirs["root"] / "mlx-512"
    assert default_dirs["dinov3"] == default_dirs["root"] / "dinov3-vith16plus"

    custom = tmp_path / "models_drive"
    env_dirs = bud.model_dirs(repo=tmp_path, environ={"ASSETFURNACE_MODELS": str(custom)})
    assert env_dirs["root"] == custom / "ultra-detail"
    assert env_dirs["best"] == custom / "ultra-detail" / "mlx-1024"
    assert env_dirs["fast"] == custom / "ultra-detail" / "mlx-512"
    assert env_dirs["dinov3"] == custom / "ultra-detail" / "dinov3-vith16plus"


def test_install_plan_best_vs_fast(tmp_path):
    best = bud.install_plan("best", repo=tmp_path, environ={})
    assert len(best) == 2
    assert any(item.gated for item in best)
    assert any("1024" in item.label for item in best)

    fast = bud.install_plan("fast", repo=tmp_path, environ={})
    assert len(fast) == 1
    assert fast[0].gated is False
    assert "512" in fast[0].label

    with pytest.raises(ValueError, match="unknown mode"):
        bud.install_plan("turbo", repo=tmp_path, environ={})


def test_announcement_names_route_size_licence_and_paths(tmp_path):
    text = bud.announcement("best", repo=tmp_path, environ={})
    assert "Direct3D-V3 1.1" in text
    assert "Best (1024)" in text
    assert "5.9 GB" in text
    assert "MIT" in text
    assert "DINOv3 License" in text
    assert "no VecShape or Qwen-Image-2.1-Turbo" in text
    assert "Setup & Status" in text


def test_confirm_install_requires_explicit_yes():
    assert bud.confirm_install(True, prompt_fn=lambda _: "n") is True
    assert bud.confirm_install(False, prompt_fn=lambda _: "yes") is True
    assert bud.confirm_install(False, prompt_fn=lambda _: "y") is True
    assert bud.confirm_install(False, prompt_fn=lambda _: "") is False
    assert bud.confirm_install(False, prompt_fn=lambda _: "no") is False


def test_main_refuses_amd_and_supports_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(bud._host, "host_platform", lambda: bud._host.AMD)
    assert bud.main(["--yes"]) == 2
    assert "AMD support is coming separately" in capsys.readouterr().err

    monkeypatch.setattr(bud._host, "host_platform", lambda: bud._host.NVIDIA)
    assert bud.main(["--dry-run"]) == 0
    assert "About to install Ultra detail" in capsys.readouterr().out

    monkeypatch.setattr(bud._host, "host_platform", lambda: bud._host.APPLE)
    assert bud.main(["--dry-run"]) == 0
    assert "About to install Ultra detail" in capsys.readouterr().out


def test_catalog_and_download_api_entries_and_remove_isolation(tmp_path, monkeypatch):
    best_card = bc.BY_ID["ultra-detail"]
    fast_card = bc.BY_ID["ultra-detail-fast"]
    assert best_card.kind == "tool"
    assert fast_card.kind == "tool"
    assert best_card.gated_repo == "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    assert dl.COMMANDS["ultra-detail"][-1] == "--yes"
    assert dl.COMMANDS["ultra-detail-fast"][-1] == "--yes"
    assert Path(dl.COMMANDS["ultra-detail"][1]).is_file()

    # Verify removing Fast deletes only mlx-512 and leaves Best + DINOv3 untouched.
    root = tmp_path / "ultra-detail"
    for name in ("mlx-1024", "dinov3-vith16plus", "mlx-512"):
        d = root / name
        d.mkdir(parents=True)
        (d / "weights.safetensors").write_bytes(b"12345")

    monkeypatch.setenv("ASSETFURNACE_MODELS", str(tmp_path))
    monkeypatch.setitem(
        dl.BY_ID,
        "ultra-detail",
        dataclasses.replace(
            best_card,
            weights=(
                dataclasses.replace(best_card.weights[0], path=root / "mlx-1024"),
                dataclasses.replace(best_card.weights[1], path=root / "dinov3-vith16plus"),
            ),
        ),
    )
    monkeypatch.setitem(
        dl.BY_ID,
        "ultra-detail-fast",
        dataclasses.replace(
            fast_card,
            weights=(dataclasses.replace(fast_card.weights[0], path=root / "mlx-512"),),
        ),
    )

    removed_fast = dl.remove("ultra-detail-fast")
    assert removed_fast["freed_bytes"] == 5
    assert not (root / "mlx-512").exists()
    assert (root / "mlx-1024").is_dir()
    assert (root / "dinov3-vith16plus").is_dir()

    removed_best = dl.remove("ultra-detail")
    assert removed_best["freed_bytes"] == 10
    assert not (root / "mlx-1024").exists()
    assert not (root / "dinov3-vith16plus").exists()


def _record_runs(monkeypatch, calls):
    monkeypatch.setattr(bud._host, "find_uv", lambda: "uv")
    monkeypatch.setattr(bud.subprocess, "run", lambda cmd, **kw: calls.append(list(cmd)))


def _installs(calls):
    return [c for c in calls if c[:3] == ["uv", "pip", "install"]]


def test_mlx_runtime_fresh_install_uses_repo_requirements(tmp_path, monkeypatch):
    home = tmp_path / "mlx"
    home.mkdir()
    (home / "requirements_mlx.txt").write_text("scikit-image>=0.22,<0.27\n")
    calls = []
    _record_runs(monkeypatch, calls)
    bud._ensure_mlx_runtime(home)
    (install,) = _installs(calls)
    assert install[-2:] == ["-r", str(home / "requirements_mlx.txt")]


def test_mlx_runtime_existing_venv_is_topped_up(tmp_path, monkeypatch):
    home = tmp_path / "mlx"
    py = bud._host.venv_python(home)
    py.parent.mkdir(parents=True)
    py.write_text("")
    (home / "requirements_mlx.txt").write_text("scikit-image>=0.22,<0.27\n")
    calls = []
    _record_runs(monkeypatch, calls)
    bud._ensure_mlx_runtime(home)
    assert not [c for c in calls if c[:2] == ["uv", "venv"]]
    (install,) = _installs(calls)
    assert install[-2:] == ["-r", str(home / "requirements_mlx.txt")]


def test_mlx_runtime_existing_venv_without_uv_warns(tmp_path, monkeypatch, capsys):
    home = tmp_path / "mlx"
    py = bud._host.venv_python(home)
    py.parent.mkdir(parents=True)
    py.write_text("")
    calls = []
    _record_runs(monkeypatch, calls)
    monkeypatch.setattr(bud._host, "find_uv", lambda: None)
    bud._ensure_mlx_runtime(home)
    assert calls == []
    assert "uv not found" in capsys.readouterr().err
