"""Unit tests for scripts/bootstrap_sampart3d.py."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import bootstrap_sampart3d as bs


def test_announcement_names_repos_and_sizes():
    text = bs.announcement(build=True, weights=True, route="Apple Silicon (MLX + Metal MPS + ModernGL)")
    assert "AssetFurnace/sampart3d-mac" in text
    assert "Pointcept/SAMPart3D" in text
    assert "yhyang-myron/SAMPart3D" in text
    assert "facebook/sam-vit-huge" in text
    assert "3.0 GB" in text


def test_pip_commands_include_mlx_only_on_macos(tmp_path):
    py = tmp_path / ".venv" / "bin" / "python"
    mac_cmds = bs.pip_commands("uv", py, "macos", None)
    assert "mlx" in mac_cmds[1]
    assert "moderngl" in mac_cmds[1]
    assert "--index-url" not in mac_cmds[0]

    nv_cmds = bs.pip_commands("uv", py, "windows", "https://download.pytorch.org/whl/cu124")
    assert "mlx" not in nv_cmds[1]
    assert "moderngl" in nv_cmds[1]
    assert "--index-url" in nv_cmds[0]
    assert "https://download.pytorch.org/whl/cu124" in nv_cmds[0]


def test_torch_index_selection():
    assert bs.torch_index("macos", False, None) is None
    assert bs.torch_index("linux", True, (12, 8)) == "https://download.pytorch.org/whl/cu128"
    assert bs.torch_index("windows", True, (12, 4)) == "https://download.pytorch.org/whl/cu124"
    assert bs.torch_index("linux", True, (12, 1)) == "https://download.pytorch.org/whl/cu121"
    assert bs.torch_index("linux", True, (11, 8)) == "https://download.pytorch.org/whl/cu118"
    assert bs.torch_index("linux", True, None) == "https://download.pytorch.org/whl/cu124"


def test_link_checkpoint_creates_link(tmp_path):
    cached = tmp_path / "cache" / "ptv3-object.pth"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"weights")
    target = bs.link_checkpoint(cached, tmp_path / "vendor")
    assert target == tmp_path / "vendor" / "ckpts" / "ptv3-object.pth"
    assert target.read_bytes() == b"weights"


def test_non_interactive_without_yes_refuses(monkeypatch, capsys):
    monkeypatch.setattr(bs, "nvidia_problem", lambda: None)
    monkeypatch.setattr(bs.host, "os_family", lambda: "macos")
    monkeypatch.setattr(bs, "this_machines_index", lambda: None)

    class FakeStdin:
        def isatty(self):
            return False

    monkeypatch.setattr(sys, "stdin", FakeStdin())
    rc = bs.main([])
    assert rc == 1
    assert "Refusing to download without --yes" in capsys.readouterr().out


def test_check_returns_1_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(bs, "VENDOR", tmp_path / "missing")
    assert bs.main(["--check"]) == 1
