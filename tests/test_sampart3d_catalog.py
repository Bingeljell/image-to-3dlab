"""Tests for SAMPart3D registration in backend_catalog and download_api."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "viewer"))

import backend_catalog as bc
import download_api


def test_sampart3d_in_catalog_with_host_overrides():
    entry = bc.resolve("sampart3d")
    assert entry is not None
    assert entry.kind == "tool"
    assert entry.label == "Split parts (SAMPart3D)"
    assert bc.APPLE in entry.runs_on
    assert bc.NVIDIA in entry.runs_on
    assert bc.AMD not in entry.runs_on

    mac_desc = entry.describe(bc.APPLE)
    assert mac_desc["supported_here"] is True
    assert "Apple MLX" in mac_desc["tradeoff"]

    nv_desc = entry.describe(bc.NVIDIA)
    assert nv_desc["supported_here"] is True
    assert "no CUDA compiling" in nv_desc["tradeoff"]

    amd_desc = entry.describe(bc.AMD)
    assert amd_desc["supported_here"] is False
    assert "Apple Silicon" in (amd_desc["platform_note"] or "")


def test_sampart3d_download_command_on_supported_hosts():
    mac_cmd = download_api.command_for("sampart3d", host=bc.APPLE)
    assert mac_cmd is not None
    assert any("bootstrap_sampart3d.py" in part for part in mac_cmd)
    assert "--yes" in mac_cmd

    nv_cmd = download_api.command_for("sampart3d", host=bc.NVIDIA)
    assert nv_cmd == mac_cmd


def test_sampart3d_weights_listed_with_sizes():
    entry = bc.resolve("sampart3d")
    assert entry is not None
    sources = {w.source for w in entry.weights}
    assert sources == {"yhyang-myron/SAMPart3D", "facebook/sam-vit-huge"}
    assert sum(w.bytes_expected for w in entry.weights) > 2_900_000_000
