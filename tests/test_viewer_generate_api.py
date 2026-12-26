"""Cheap, torch-free tests for the viewer Generate API contract."""

from __future__ import annotations

import builtins
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from glb_fixtures import read_glb, valid_glb

from image_to_3dlab import __version__

MODULE_PATH = Path(__file__).resolve().parents[1] / "viewer" / "generate_api.py"
SPEC = importlib.util.spec_from_file_location("viewer_generate_api", MODULE_PATH)
api = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
# Register before exec: dataclasses (BackendSpec) resolve their module via
# sys.modules[cls.__module__] during class creation, on Python's own attribute lookup path
# for type introspection -- without this the module isn't findable yet and dataclass()
# raises AttributeError on 'NoneType' object has no attribute '__dict__'.
sys.modules["viewer_generate_api"] = api
SPEC.loader.exec_module(api)


def test_parse_tqdm_carriage_return_line():
    event = api.parse_tqdm_line("Sampling shape SLat:  33%|███▎ | 4/12 [07:59<15:58, 119.80s/it]")
    assert event == {
        "label": "Sampling shape SLat", "pct": 33, "step": 4, "total": 12,
        "elapsed": 479.0, "remain": 958.0, "s_per_it": 119.8,
    }


def test_shape_slat_passes_are_disambiguated(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb", {}, "trellis")
    assert api._phase_for_tqdm(job, "Sampling shape SLat", 0) == "shape_slat_coarse"
    assert api._phase_for_tqdm(job, "Sampling shape SLat", 4) == "shape_slat_coarse"
    assert api._phase_for_tqdm(job, "Sampling shape SLat", 0) == "shape_slat_fine"
    assert api._phase_for_tqdm(job, "Sampling shape SLat", 4) == "shape_slat_fine"


@pytest.mark.parametrize("payload", [
    {"resolution": "2048"},
    {"texture_size": 512},
    {"decimation_target": 0},
    {"sparse_attn_backend": "metal_flash"},
    {"sparse_attn_backend": "fp16"},
    {"sparse_attn_backend": "sdpa-fp16"},
])
def test_validate_settings_rejects_invalid_values(payload):
    with pytest.raises(ValueError):
        api.validate_settings(payload)


def test_validate_settings_applies_demo_defaults():
    settings = api.validate_settings({})
    assert settings == api.DEFAULT_SETTINGS
    assert settings is not api.DEFAULT_SETTINGS


def test_default_attention_backend_is_the_stock_one():
    """mlx must be opt-in.

    It needs the vendored checkout patched and mlx installed in its venv, neither of which
    a fresh clone has. A default that fails on a clean machine is worse than a slower one.
    """
    assert api.DEFAULT_SETTINGS["sparse_attn_backend"] == "sdpa"
    assert api.validate_settings({})["sparse_attn_backend"] == "sdpa"


def test_mlx_attention_backend_is_accepted_and_reaches_the_wrapper():
    settings = api.validate_settings({"sparse_attn_backend": "mlx"})
    assert settings["sparse_attn_backend"] == "mlx"

    job = types.SimpleNamespace(
        image_path=Path("in.png"),
        output_path=Path("out.glb"),
        settings=settings,
        debug=True,
    )
    args = api._trellis_build_args(job)
    assert "--sparse-attn-backend" in args
    assert args[args.index("--sparse-attn-backend") + 1] == "mlx"


@pytest.mark.parametrize("choice,flag,dtype", [
    ("sdpa", "sdpa", None),
    ("mlx", "mlx", "fp32"),
    ("mlx-fp16", "mlx", "fp16"),
])
def test_attention_choice_splits_into_flag_and_precision(choice, flag, dtype):
    cli, env = api.attention_backend_spec(choice)
    assert cli == flag
    assert env.get("I2L_MLX_ATTN_DTYPE") == dtype


def test_mlx_precision_is_pinned_explicitly_not_left_to_the_environment():
    """Selecting mlx must set fp32 rather than inherit whatever the shell had.

    The precision changes what the run computes, so leaving it to an exported variable
    makes two identical-looking jobs produce different output.
    """
    assert "I2L_MLX_ATTN_DTYPE" in api.BACKEND_ENV_KEYS
    _, env = api.attention_backend_spec("mlx")
    assert env["I2L_MLX_ATTN_DTYPE"] == "fp32"


def test_fp16_choice_still_passes_mlx_to_the_wrapper():
    settings = api.validate_settings({"sparse_attn_backend": "mlx-fp16"})
    job = types.SimpleNamespace(
        image_path=Path("in.png"), output_path=Path("out.glb"),
        settings=settings, debug=True,
    )
    args = api._trellis_build_args(job)
    # The wrapper has no fp16 flag; precision travels by environment.
    assert args[args.index("--sparse-attn-backend") + 1] == "mlx"
    assert "mlx-fp16" not in args


def _fake_backend(tmp_path, *, patched: bool, package: bool):
    tmp_path.mkdir(parents=True, exist_ok=True)
    dispatch = tmp_path / "full_attn.py"
    dispatch.write_text(
        "elif config.ATTN == 'mlx':\n    pass\n" if patched else "elif config.ATTN == 'sdpa':\n    pass\n"
    )
    if package:
        (tmp_path / ".venv" / "lib" / "python3.11" / "site-packages" / "mlx").mkdir(parents=True)
    return tmp_path, dispatch


@pytest.mark.parametrize("patched,package,ready", [
    (True, True, True),
    (True, False, False),
    (False, True, False),
    (False, False, False),
])
def test_mlx_attention_status_needs_both_the_patch_and_the_package(tmp_path, patched, package, ready):
    vendor, dispatch = _fake_backend(tmp_path, patched=patched, package=package)
    status = api.mlx_attention_status(vendor=vendor, dispatch=dispatch)
    assert status == {
        "patched": patched, "package": package, "ready": ready,
        "hint": status["hint"],
    }
    assert (status["hint"] is None) == ready


def test_mlx_attention_status_hint_names_the_missing_step(tmp_path):
    vendor, dispatch = _fake_backend(tmp_path, patched=False, package=True)
    assert "patch_trellis_mlx_attention" in api.mlx_attention_status(vendor=vendor, dispatch=dispatch)["hint"]

    vendor2, dispatch2 = _fake_backend(tmp_path / "b", patched=True, package=False)
    assert "uv pip install" in api.mlx_attention_status(vendor=vendor2, dispatch=dispatch2)["hint"]


def test_mlx_attention_status_survives_a_missing_checkout(tmp_path):
    status = api.mlx_attention_status(vendor=tmp_path / "gone", dispatch=tmp_path / "gone" / "x.py")
    assert status["ready"] is False
    assert status["hint"]


def test_unready_mlx_never_makes_the_machine_look_unready(monkeypatch):
    """Generation works without mlx; the default sdpa path needs none of it.

    Folding mlx readiness into the top-level `ready` flag would block the Generate button
    over an optional accelerator. Missing weights are a different question and are not
    what this test is about.
    """
    monkeypatch.setattr(api, "mlx_attention_status",
                        lambda *a, **k: {"patched": False, "package": False, "ready": False, "hint": "x"})
    monkeypatch.setattr(api, "clean_port_build_present", lambda: True)
    monkeypatch.setattr(api, "weights_on_disk", lambda *a, **k: {})
    monkeypatch.setattr(api, "trellis_weight_gap", lambda host=None: ([], "16.5 GB"))
    status = api.setup_status()
    assert status["ready"] is True
    assert status["mlx_attention"]["ready"] is False


def test_a_built_mac_trellis_with_no_weights_is_not_ready(monkeypatch):
    """An empty weight cache must not count as ready. The first generate used to fetch it."""
    monkeypatch.setattr(api, "clean_port_build_present", lambda: True)
    monkeypatch.setattr(api, "trellis_weight_gap", lambda host=None: (
        ["TRELLIS.2-4B", "DINOv3 image encoder"], "16.5 GB"))
    status = api.setup_status()
    assert status["ready"] is False
    assert "TRELLIS.2-4B" in status["missing_weights"]
    warning = status["warning"] or ""
    assert "TRELLIS" in warning and "16.5 GB" in warning and "Setup" in warning


def test_generate_child_cannot_fetch_hub_weights(monkeypatch):
    """A missed readiness check must not fall through to a hub download."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    for backend_id in ("trellis", "sf3d", "hunyuan-mlx"):
        assert api.generate_child_env(backend_id)["HF_HUB_OFFLINE"] == "1"
    assert api.generate_child_env("pixal3d").get("HF_HUB_OFFLINE") == "0"


def test_overall_progress_is_stage_weighted():
    assert api._overall_pct("load", 100) == 14
    assert api._overall_pct("bake", 50) == 93


# --- backend env hygiene (the conv_none crash class) ---
def test_job_env_drops_backend_selection_keys(monkeypatch):
    for key in ("SPARSE_CONV_BACKEND", "ATTN_BACKEND", "SPARSE_ATTN_BACKEND",
                "FLEX_GEMM_AUTOTUNE_CACHE_PATH"):
        monkeypatch.setenv(key, "stale-value")
    monkeypatch.setenv("SOME_UNRELATED_VAR", "kept")
    env = api._job_env()
    for key in ("SPARSE_CONV_BACKEND", "ATTN_BACKEND", "SPARSE_ATTN_BACKEND",
                "FLEX_GEMM_AUTOTUNE_CACHE_PATH"):
        assert key not in env, f"{key} must be owned by the generator, not inherited"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["SOME_UNRELATED_VAR"] == "kept"  # everything else is inherited


def test_human_bytes_rounds():
    assert api._human_bytes(0) == "0 B"
    assert api._human_bytes(1023) == "1023 B"
    assert api._human_bytes(1536) == "1.5 KB"
    assert api._human_bytes(14 * 1024 ** 3) == "14.0 GB"


def test_weights_on_disk_reports_present_and_missing(tmp_path):
    present = tmp_path / "models--microsoft--TRELLIS.2-4B"
    (present / "snapshots").mkdir(parents=True)
    (present / "snapshots" / "model.safetensors").write_bytes(b"\x00" * 2048)
    result = api.weights_on_disk(cache_dir=tmp_path)
    trellis = result["models--microsoft--TRELLIS.2-4B"]
    assert trellis["present"] is True
    assert trellis["bytes"] == 2048
    assert trellis["human"] == "2.0 KB"
    dino = result["models--facebook--dinov3-vitl16-pretrain-lvd1689m"]
    assert dino["present"] is False
    tinyclip = result["models--wkcn--TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"]
    assert tinyclip["present"] is False


def test_trellis_input_advisor_runs_in_backend_environment(monkeypatch, tmp_path):
    interpreter = tmp_path / "python"
    script = tmp_path / "advisor.py"
    image = tmp_path / "input.png"
    for path in (interpreter, script, image):
        path.write_bytes(b"x")
    monkeypatch.setattr(api, "PYTHON", interpreter)
    monkeypatch.setattr(api, "TINYCLIP_ADVISOR", script)
    monkeypatch.setattr(api, "host_platform", lambda: "apple-silicon")

    class Result:
        stdout = json.dumps({"verdict": "likely_flat", "flat_risk": 0.91}) + "\n"

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Result()

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    result = api.run_trellis_input_advisor(image)

    assert result["verdict"] == "likely_flat"
    assert calls[0][0] == [str(interpreter), str(script), str(image)]
    assert calls[0][1]["timeout"] == api.TINYCLIP_TIMEOUT_SECONDS
    assert calls[0][1]["check"] is True


def test_trellis_input_advisor_rejects_malformed_output(monkeypatch, tmp_path):
    interpreter = tmp_path / "python"
    script = tmp_path / "advisor.py"
    image = tmp_path / "input.png"
    for path in (interpreter, script, image):
        path.write_bytes(b"x")
    monkeypatch.setattr(api, "PYTHON", interpreter)
    monkeypatch.setattr(api, "TINYCLIP_ADVISOR", script)

    class Result:
        stdout = "not-json\n"

    monkeypatch.setattr(api.subprocess, "run", lambda *args, **kwargs: Result())
    with pytest.raises(RuntimeError, match="invalid JSON|TRELLIS environment"):
        api.run_trellis_input_advisor(image)


# --- setup runner (bootstrap via the web UI) ---
def test_setup_available_reports_missing_uv(monkeypatch):
    monkeypatch.setattr(api.shutil, "which", lambda name: None if name == "uv" else "/usr/bin/uv")
    monkeypatch.setattr(api, "host_platform", lambda: api.APPLE)
    ok, reason = api.setup_available()
    assert ok is False and "uv" in reason


def test_setup_available_reports_missing_bootstrap(monkeypatch, tmp_path):
    monkeypatch.setattr(api.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(api, "REPO", tmp_path)
    monkeypatch.setattr(api, "host_platform", lambda: api.APPLE)
    ok, reason = api.setup_available()
    assert ok is False and "bootstrap" in reason


# --- hunyuan-mlx-xiong shape-weights status: must match the {label, present, human}
# shape every backend's Setup-panel `weights` field uses (see weights_on_disk) --
# 2026-08-20: this used to be a flat {name: bool} dict, and the frontend's
# `Object.values(s.weights).map(repo => repo.present / repo.label)` silently rendered
# "undefined ... not on disk" for all three models regardless of what was actually
# downloaded, because a JS boolean has no .present/.label property ---
def test_hunyuan_xiong_shape_weights_status_reports_present_and_missing(monkeypatch, tmp_path):
    present_dir = tmp_path / "2.0"
    present_dir.mkdir()
    (present_dir / "model.safetensors").write_bytes(b"\x00" * 2048)
    missing_dir = tmp_path / "2.1"  # never created
    monkeypatch.setattr(api, "HUNYUAN_XIONG_SHAPE_MODELS", {"2.0": present_dir, "2.1": missing_dir})

    status = api._hunyuan_xiong_shape_weights_status()

    assert status["2.0"]["present"] is True
    assert status["2.0"]["bytes"] == 2048
    assert status["2.0"]["human"] == "2.0 KB"
    assert isinstance(status["2.0"]["label"], str) and status["2.0"]["label"]
    assert status["2.1"]["present"] is False
    assert status["2.1"]["bytes"] == 0
    assert isinstance(status["2.1"]["label"], str) and status["2.1"]["label"]


def test_hunyuan_xiong_readiness_weights_field_has_label_and_present(monkeypatch, tmp_path):
    """The exact shape the frontend indexes into -- a regression test for the undefined-row bug."""
    monkeypatch.setattr(api, "HUNYUAN_XIONG_SHAPE_MODELS", {"2.0": tmp_path / "nope"})
    result = api._hunyuan_xiong_readiness()
    entry = result["weights"]["2.0"]
    assert set(entry) >= {"label", "present", "human"}
    assert entry["present"] is False


def test_setup_run_exposes_the_job_sse_contract():
    run = api.SetupRun("0" * 32)
    run.status = "running"
    run.emit({"phase": "setup", "message": "+ git clone https://github.com/..."})
    event = run.events[-1]
    assert event["phase"] == "setup"
    assert event["message"].startswith("+ git clone")
    assert "elapsed_seconds" in event


def test_clean_port_build_present(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "PYTHON", tmp_path / "no-such")
    monkeypatch.setattr(api, "WRAPPER", tmp_path / "no-such")
    assert api.clean_port_build_present() is False
    p = tmp_path / "exists"
    p.write_text("")
    monkeypatch.setattr(api, "PYTHON", p)
    monkeypatch.setattr(api, "WRAPPER", p)
    assert api.clean_port_build_present() is True


# --- silent-death diagnostics (exit code + RSS trajectory) ---
def test_signal_hint_decodes_kills():
    assert api._signal_hint(-9) == " — killed by SIGKILL"
    assert api._signal_hint(-15) == " — killed by SIGTERM"
    assert api._signal_hint(-11) == " — killed by SIGSEGV"
    assert api._signal_hint(1) == ""
    assert api._signal_hint(0) == ""


def test_process_rss_gb_parses_ps_output(monkeypatch):
    class FakeResult:
        stdout = "1048576\n"

    monkeypatch.setattr(api.subprocess, "run", lambda *a, **k: FakeResult())
    assert api._process_rss_gb(1234) == 1.0


def test_process_rss_gb_returns_zero_on_failure(monkeypatch):
    def boom(*a, **k):
        raise OSError("no such process")

    monkeypatch.setattr(api.subprocess, "run", boom)
    assert api._process_rss_gb(999999) == 0.0


# --- stage visibility: to_glb tqdm (it/s) and the decode/bake banner lines ---
def test_parse_tqdm_line_accepts_it_per_second_rate():
    event = api.parse_tqdm_line("Extracting GLB:  17%|█▋        | 1/6 [00:00<00:03,  1.59it/s]")
    assert event["label"] == "Extracting GLB"
    assert event["pct"] == 17 and event["step"] == 1 and event["total"] == 6
    assert event["remain"] == 3.0
    assert abs(event["s_per_it"] - 1.0 / 1.59) < 1e-6


def test_parse_tqdm_line_keeps_s_per_it_format():
    event = api.parse_tqdm_line("Sampling shape SLat:  33%|███▎ | 4/12 [07:59<15:58, 119.80s/it]")
    assert event["s_per_it"] == 119.8


def test_emit_banner_fires_decode_and_bake(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "trellis")
    api._emit_banner(job, "decode_latent (+face filter) done in 38.3s")
    assert job.events[-1]["phase"] == "decode"
    assert job.events[-1]["overall_pct"] == api._overall_pct("decode", 100)
    api._emit_banner(job, "bake (pre-cap + to_glb + export) done in 442.5s -> /x/out.glb")
    assert job.events[-1]["phase"] == "bake"


# --- job-status polling fallback: same payload shape as the SSE stream's own events, so
# a dropped/never-reconnected EventSource has something to recover from (2026-08-20: a
# fast SF3D run finished server-side with the browser never finding out) ---
def test_job_status_payload_reports_last_event(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "trellis")
    job.emit({"phase": "load", "overall_pct": 0, "message": "Starting"})
    job.emit({"phase": "done", "overall_pct": 100, "message": "Generation complete",
              "result_url": "/api/generate/x/result.glb"})
    job.status = "done"

    payload = api._job_status_payload(job)

    assert payload["status"] == "done"
    assert payload["last_event"]["phase"] == "done"
    assert payload["last_event"]["result_url"] == "/api/generate/x/result.glb"


def test_job_status_payload_handles_no_events_yet(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "trellis")
    payload = api._job_status_payload(job)
    assert payload == {"status": "queued", "last_event": None, "model": None}


def test_job_status_payload_names_the_model_once_it_is_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    run = tmp_path / "commercial_conditional" / "knight__pixal3d__20261006-210000"
    run.mkdir(parents=True)
    glb = run / f"{run.name}.glb"
    job = api.Job("0" * 32, run, tmp_path / "a.png", glb, {}, "pixal3d")
    job.status = "done"
    assert api._job_status_payload(job)["model"] is None      # done but no file yet
    glb.write_bytes(b"glb")
    assert api._job_status_payload(job)["model"] == f"commercial_conditional/{run.name}/{run.name}.glb"


# --- backend registry ------------------------------------------------------------------

def test_backend_registry_lists_every_backend():
    assert set(api.BACKENDS) == {
        "trellis", "sf3d", "hunyuan-mlx", "hunyuan-mlx-xiong", "pixal3d", "hunyuan-cuda",
        "hunyuan-rocm",
    }
    for spec in api.BACKENDS.values():
        assert spec.stages, f"{spec.id} must declare at least one stage"


def test_every_route_accepts_exactly_the_settings_it_declares_as_defaults():
    """A fresh job sends the route's own defaults and nothing else.

    The AMD Hunyuan route declares fewer defaults than it accepts, on purpose: the two
    paint settings are left out so the generator can fit them to the card. Its validator
    read them anyway, so every character died at the first job with a bare
    `KeyError: 'max_num_view'` in the UI and nothing on the server's terminal.
    """
    for backend_id, spec in api.BACKENDS.items():
        validate = spec.validate_settings
        if validate is None:
            continue
        out = validate(spec.default_settings)
        assert isinstance(out, dict), backend_id
        # And it must survive the round trip: defaults in, build args out.
        assert validate(out) == out, backend_id


def _rocm_job(tmp_path, settings):
    return api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb",
                   settings, "hunyuan-rocm")


def test_a_route_whose_defaults_are_a_subset_still_builds_its_command_line(tmp_path):
    """The shape of that failure: settings that validate, then a KeyError while building
    the command. Both halves are checked here, because either alone passes."""
    spec = api.BACKENDS["hunyuan-rocm"]
    settings = spec.validate_settings(spec.default_settings)
    assert "max_num_view" not in settings, "absent is what lets the generator fit it"
    args = spec.build_args(_rocm_job(tmp_path, settings))
    assert "--max-num-view" not in args, args
    assert "--paint-resolution" not in args, args
    assert "--octree-resolution" in args


def test_an_explicit_view_count_still_reaches_the_command_line(tmp_path):
    spec = api.BACKENDS["hunyuan-rocm"]
    settings = spec.validate_settings(
        {**api.HUNYUAN_ROCM_DEFAULT_SETTINGS, "max_num_view": 4, "paint_resolution": 256})
    args = spec.build_args(_rocm_job(tmp_path, settings))
    assert args[args.index("--max-num-view") + 1] == "4"
    assert args[args.index("--paint-resolution") + 1] == "256"


def test_every_stage_event_a_backend_emits_names_a_declared_stage(tmp_path):
    """`phase` is the row key the browser looks up, so it must be a declared stage id.

    Pixal3D shipped emitting `{"phase": "stage", "stage": "shape"}`, which left the panel
    frozen on "Choose an image to begin" while the job ran to completion.
    """
    lines = {
        "pixal3d": [
            "[1/6] Pixal3D multiview: load views",
            "[2/6] SS proj conditioning + flow",
            "[3/6] shape SLAT flow (LR 512 -> HR 1024 cascade)",
            "[4/6] FlexiDualGrid shape decode -> mesh @res1024",
            "[5/6] texture SLAT flow (HR 1024, NAF@1024) + PBR decode",
            "[6/6] write out.glb",
        ],
    }
    for backend_id, sample in lines.items():
        spec = api.BACKENDS[backend_id]
        job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb",
                      spec.validate_settings({}), backend_id)
        for line in sample:
            spec.parse_line(job, line)
        emitted = [event["phase"] for event in job.events]
        assert emitted, f"{backend_id} emitted no stage events"
        unknown = sorted(set(emitted) - set(spec.stages))
        assert not unknown, f"{backend_id} emitted phases that are not stages: {unknown}"


def test_pixal3d_progress_climbs_with_the_banners(tmp_path):
    spec = api.BACKENDS["pixal3d"]
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb",
                  spec.validate_settings({}), "pixal3d")
    for line in ("[2/6] SS", "[4/6] decode", "[6/6] write"):
        spec.parse_line(job, line)
    percentages = [event["overall_pct"] for event in job.events]
    assert percentages == sorted(percentages)
    assert percentages[-1] <= 99


def test_pixal3d_settings_reject_an_unavailable_resolution():
    """No res-512 texture flow, and trellis-cli --sv-image refuses 1536."""
    for res in (512, 1536):
        with pytest.raises(ValueError):
            api._pixal3d_validate_settings({"res": res})
    assert api._pixal3d_validate_settings({"res": 1024})["res"] == 1024


def test_pixal3d_settings_reject_a_fov_given_in_degrees():
    """The gauge camera is radians; 20 would be a plausible-looking disaster."""
    with pytest.raises(ValueError):
        api._pixal3d_validate_settings({"fov": 20})


def test_pixal3d_build_args_carry_the_camera(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb",
                  api._pixal3d_validate_settings({}), "pixal3d")
    args = api._pixal3d_build_args(job)
    assert args[:2] == [str(tmp_path / "input.png"), str(tmp_path / "model.glb")]
    assert "--fov" in args


def test_pixal3d_build_args_pass_a_back_picture_the_server_saved(tmp_path):
    settings = api._pixal3d_validate_settings({})
    settings["back_name"] = "back.png"  # set by the server after it saved the upload
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb",
                  settings, "pixal3d")
    args = api._pixal3d_build_args(job)
    assert args[args.index("--back") + 1] == str(tmp_path / "back.png")


def test_pixal3d_settings_never_take_a_back_path_from_the_client():
    settings = api._pixal3d_validate_settings({"back_name": "../../etc/passwd"})
    assert "back_name" not in settings


def test_a_front_only_pixal3d_job_has_no_back(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb",
                  api._pixal3d_validate_settings({}), "pixal3d")
    assert "--back" not in api._pixal3d_build_args(job)


def test_sf3d_build_args_matches_pipeline_cli(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb",
                   api._sf3d_validate_settings({}), "sf3d")
    args = api._sf3d_build_args(job)
    assert args[0] == "--fast"
    assert "--output-dir" in args and str(tmp_path) in args
    assert args[-1] == str(tmp_path / "input.png")


# 2026-08-20: the old version of this test hand-derived <stem>_sf3d.glb -- a fictional
# filename that matched _sf3d_finalize's own (wrong) assumption, not what pipeline.py's
# provenance system actually produces. It passed while every real SF3D run through the
# web UI failed with "generator exited 0 but produced no output file". Uses the real
# finalize_output() to build the fixture so this can't drift from reality the same way.
def test_sf3d_finalize_moves_output_into_place(tmp_path):
    from image_to_3dlab.provenance import LICENSES, finalize_output

    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb", {}, "sf3d")
    image = tmp_path / "input.png"
    image.write_bytes(b"fake-png")
    generated = tmp_path / "raw_generated.glb"
    generated.write_bytes(valid_glb())
    finalize_output(
        generated=generated, image=image, output_root=tmp_path, backend="sf3d",
        profile=LICENSES["sf3d"], intent={}, parameters={}, source_manifest=None,
    )

    api._sf3d_finalize(job)

    assert read_glb(job.output_path.read_bytes())[0]["asset"]["generator"] == f"AssetFurnace {__version__}"
    assert job.manifest_path.is_file()
    assert json.loads(job.manifest_path.read_text())["model"]["backend"] == "sf3d"


def test_sf3d_finalize_is_a_noop_when_nothing_was_produced(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb", {}, "sf3d")
    api._sf3d_finalize(job)  # must not raise
    assert not job.output_path.exists()


@pytest.mark.parametrize("payload", [
    {"remesh": "invalid"},
    {"texture_resolution": 0},
    {"foreground_ratio": 1.5},
    {"foreground_ratio": 0},
])
def test_sf3d_validate_settings_rejects_invalid_values(payload):
    with pytest.raises(ValueError):
        api._sf3d_validate_settings(payload)


def test_hunyuan_build_args_matches_wrapper_cli(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb",
                   api._hunyuan_validate_settings({}), "hunyuan-mlx")
    args = api._hunyuan_build_args(job)
    assert args[0] == str(tmp_path / "input.png")
    assert args[1] == str(tmp_path / "model.glb")
    assert "--octree-resolution" in args and "512" in args


@pytest.mark.parametrize("payload", [
    {"octree_resolution": 128},
    {"decimation_target": 0},
    {"decimation_target": 700_000},  # past the confirmed xatlas wall (500k-700k, 2026-08-18)
])
def test_hunyuan_validate_settings_rejects_invalid_values(payload):
    with pytest.raises(ValueError):
        api._hunyuan_validate_settings(payload)


def test_hunyuan_xiong_build_args_matches_wrapper_cli(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "input.png", tmp_path / "model.glb",
                   api._hunyuan_xiong_validate_settings({}), "hunyuan-mlx-xiong")
    args = api._hunyuan_xiong_build_args(job)
    assert args[0] == str(tmp_path / "input.png")
    assert args[1] == str(tmp_path / "model.glb")
    assert "--octree-resolution" in args and "512" in args
    assert "--quantize" in args and "8" in args  # default, see wrapper script's speed caveat


@pytest.mark.parametrize("payload", [
    {"octree_resolution": 128},
    {"quantize": 2},  # only 0 (off), 4, or 8 are real quantization levels here
    {"decimation_target": 0},
    {"decimation_target": 700_000},  # same shared xatlas wall as the other Hunyuan backend
])
def test_hunyuan_xiong_validate_settings_rejects_invalid_values(payload):
    with pytest.raises(ValueError):
        api._hunyuan_xiong_validate_settings(payload)


@pytest.mark.parametrize("line,expected_phase,expected_pct", [
    # Real lines captured from output/hunyuan_mlx_zimeng_test/flicker_octree512/*.log,
    # 2026-08-18 -- the exact format both hunyuan_mlx_generate.py and run_paint_pbr.py print.
    ("shape generated (301s): 191099 verts, 382196 faces", "shape", 100),
    # Real lines captured 2026-08-19 from the shape stage itself (hunyuan_mlx_xiong_generate.py
    # / hy3dmlx pipeline.py) -- these were silently unrecognized before that date, so the
    # shape stage showed no progress in the browser for its whole (often multi-minute) run.
    ("loaded Hunyuan3DDiT [8-bit DiT+DINO]: dino 727 (+0), dit 656 (+0), vae 266 (+0)",
     "shape", 5),
    ("[vae] grid (513, 513, 513) (range -1.047..1.063, active 1.7%) in 34.5s", "shape", 80),
    ("[mesh] 395339 verts, 790626 faces, total 105.4s", "shape", 95),
    ("simplified to 500,000 faces (0.4s)", "remesh", 100),
    ("mesh at/under decimation target (382,196 <= 500,000); no remesh needed (0s)",
     "remesh", 100),
    ("mesh loaded: 500000 faces (2s)", "paint_setup", None),
    ("xatlas parametrize done (158s)", "paint_setup", None),
    ("controls + dino ready (159s)", "paint_setup", None),
    ("views decoded (370s)", "paint_finish", None),
    ("super-res x4 (454s, views -> 2048px)", "paint_finish", None),
    ("DONE 484s -> outputs/textured_mesh_pbr.glb (+ pbr_albedo/mr textures)",
     "paint_finish", 100),
])
def test_hunyuan_parse_line_real_captured_lines(tmp_path, line, expected_phase, expected_pct):
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "hunyuan-mlx")
    api._hunyuan_parse_line(job, line)
    assert job.events, f"no event emitted for: {line!r}"
    event = job.events[-1]
    assert event["phase"] == expected_phase
    if expected_pct is not None:
        assert event.get("stage_pct") == expected_pct


def test_hunyuan_parse_line_step_progress(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "hunyuan-mlx")
    api._hunyuan_parse_line(job, "  step 8/15 178s")
    event = job.events[-1]
    assert event["phase"] == "paint_diffusion"
    assert event["step"] == 8 and event["total"] == 15
    assert event["stage_pct"] == round(8 / 15 * 100)


def test_hunyuan_parse_line_shape_denoise_progress(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "hunyuan-mlx-xiong")
    api._hunyuan_parse_line(job, "[denoise] 15/30")
    event = job.events[-1]
    assert event["phase"] == "shape"
    assert event["step"] == 15 and event["total"] == 30
    assert event["stage_pct"] == round(15 / 30 * 60)


def test_hunyuan_parse_line_shape_denoise_summary_is_not_mistaken_for_a_step(tmp_path):
    """The final `[denoise] N steps (...) in Xs` summary must not match the per-step regex --
    it has non-digit trailing content, but a careless prefix check could still catch it."""
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "hunyuan-mlx-xiong")
    api._hunyuan_parse_line(job, "[denoise] 30 steps (CFG) in 57.3s")
    assert job.events == []


def test_hunyuan_parse_line_ignores_unrecognized_lines(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "m.glb", {}, "hunyuan-mlx")
    api._hunyuan_parse_line(job, "Fetching 5 files: 100%|##########| 5/5")
    assert job.events == []


# --- job folder naming ------------------------------------------------------------------

def test_job_folder_name_uses_requested_slug_when_given():
    assert api._job_folder_name("flicker", "trellis", "my run 1!") == "my-run-1"


def test_job_folder_name_falls_back_to_image_backend_timestamp():
    name = api._job_folder_name("3-4th-flicker-alpha", "hunyuan-mlx", None)
    assert name.startswith("3-4th-flicker-alpha__hunyuan-mlx__")
    assert "/" not in name and ".." not in name


def test_slugify_strips_unsafe_characters():
    assert api._slugify("../../etc/passwd") == "etc-passwd"
    assert api._slugify("   ") == "job"


# --- output directory + debug-file cleanup ------------------------------------------------

def test_resolve_output_base_defaults_to_repo_output():
    assert api._resolve_output_base(None) == (api.REPO / "output").resolve()
    assert api._resolve_output_base("  ") == (api.REPO / "output").resolve()


def test_resolve_output_base_accepts_subdir_inside_output():
    resolved = api._resolve_output_base("output/my-runs")
    assert resolved == (api.REPO / "output" / "my-runs").resolve()


@pytest.mark.parametrize("escape", ["../vendor", "/etc", "../../etc/passwd"])
def test_resolve_output_base_rejects_escape_attempts(escape):
    with pytest.raises(ValueError):
        api._resolve_output_base(escape)


def test_job_manager_matches_folder_and_file_name(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    jobs = api.JobManager()
    job = jobs.create(tmp_path / "in.png", {}, "hunyuan-mlx", "flicker", "my-run", tmp_path)
    assert job.directory.name == "my-run"
    assert job.output_path == job.directory / "my-run.glb"
    assert job.manifest_path == job.directory / "my-run.json"


def test_a_pixal3d_job_serves_its_provenance_record_as_the_manifest(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "run.glb", {}, "pixal3d")
    assert job.manifest_path == tmp_path / "run.provenance.json"


def test_job_manager_disambiguates_colliding_folder_names(tmp_path):
    jobs = api.JobManager()
    job1 = jobs.create(tmp_path / "in.png", {}, "trellis", "flicker", "dup", tmp_path)
    jobs.active = None  # simulate job1 finishing so a second job can be created
    job2 = jobs.create(tmp_path / "in.png", {}, "trellis", "flicker", "dup", tmp_path)
    assert job1.directory != job2.directory
    assert job2.directory.name == "dup-2"
    assert job2.output_path.name == "dup-2.glb"


def test_cleanup_debug_files_keeps_the_glb_and_its_record(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "run.glb", {}, "trellis")
    job.output_path.write_bytes(b"glb")
    job.manifest_path.write_text("{}")
    (tmp_path / "run_latents.pt").write_bytes(b"x")
    (tmp_path / "run.log").write_text("log")
    api._cleanup_debug_files(job)
    # The manifest is the run's record (for Pixal3D, its licence record), not debug output.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.glb", "run.json"]


# --- alpha-transparency check: a missing Pillow install is a broken environment, not a
# fact about the image (2026-08-20: this silently reported "no alpha" for every image) ---

def test_image_has_transparent_alpha_raises_when_pillow_missing(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="Pillow is not installed"):
        api.image_has_transparent_alpha(tmp_path / "whatever.png")


def test_image_has_transparent_alpha_true_for_real_transparency(tmp_path):
    from PIL import Image

    path = tmp_path / "transparent.png"
    img = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    img.save(path)
    assert api.image_has_transparent_alpha(path) is True


def test_image_has_transparent_alpha_false_for_fully_opaque_rgba(tmp_path):
    from PIL import Image

    path = tmp_path / "opaque.png"
    img = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    img.save(path)
    assert api.image_has_transparent_alpha(path) is False


# --- "has alpha" is not "is cut out" (2026-09-03): a letterboxed image passed the alpha
# check on its bars alone, and its opaque backdrop was rebuilt as 3D geometry ---
def _save(tmp_path, name, alpha_rows):
    import numpy as np
    from PIL import Image

    a = np.zeros((64, 64, 4), dtype=np.uint8)
    a[..., :3] = 200
    a[..., 3] = alpha_rows
    path = tmp_path / name
    Image.fromarray(a, "RGBA").save(path)
    return path


def test_border_opaque_fraction_flags_letterboxed_upload(tmp_path):
    import numpy as np

    alpha = np.full((64, 64), 255, dtype=np.uint8)
    alpha[:8] = 0
    alpha[-8:] = 0          # transparent bars only; left/right edges still opaque
    path = _save(tmp_path, "letterboxed.png", alpha)
    assert api.image_has_transparent_alpha(path) is True   # old gate lets it through
    assert api.image_border_opaque_fraction(path) > api.UNCUT_BORDER_LIMIT


def test_border_opaque_fraction_passes_real_cutout(tmp_path):
    import numpy as np

    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[8:-8, 8:-8] = 255
    path = _save(tmp_path, "cutout.png", alpha)
    assert api.image_border_opaque_fraction(path) == 0.0


def test_border_opaque_fraction_none_for_non_rgba(tmp_path):
    from PIL import Image

    path = tmp_path / "rgb.png"
    Image.new("RGB", (16, 16), (1, 2, 3)).save(path)
    assert api.image_border_opaque_fraction(path) is None


def test_border_opaque_fraction_none_when_unreadable(tmp_path):
    """Unmeasurable must not mean "blocked" -- the wrapper still enforces the same rule."""
    assert api.image_border_opaque_fraction(tmp_path / "missing.png") is None


def test_a_fake_alpha_is_cut_out_like_no_alpha(tmp_path):
    """Qwen-Image writes RGBA that cuts nothing; it gets cut out, not refused."""
    from PIL import Image

    rgb, opaque, framed, cutout = (tmp_path / n for n in ("rgb.png", "o.png", "f.png", "c.png"))
    Image.new("RGB", (40, 40), "white").save(rgb)
    Image.new("RGBA", (40, 40), (255, 255, 255, 255)).save(opaque)
    fake = Image.new("RGBA", (40, 40), (255, 255, 255, 255))
    fake.putpixel((20, 20), (0, 0, 0, 0))  # one transparent pixel, a backdrop all round
    fake.save(framed)
    real = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    real.paste((200, 50, 50, 255), (10, 10, 30, 30))
    real.save(cutout)
    assert [api.needs_cut(p) for p in (rgb, opaque, framed, cutout)] == [True, True, True, False]


def test_image_has_transparent_alpha_false_for_rgb_no_alpha_channel(tmp_path):
    from PIL import Image

    path = tmp_path / "rgb.png"
    img = Image.new("RGB", (4, 4), (255, 0, 0))
    img.save(path)
    assert api.image_has_transparent_alpha(path) is False


# --- pid-file lifecycle (the anchor for orphan reconciliation on server restart) -------

def test_pid_file_write_and_remove_roundtrip(tmp_path):
    api._write_pid_file(tmp_path, 4242)
    note = api.processes.parse_pid_record(api._pid_file_path(tmp_path).read_text())
    assert (note.pid, note.owner, note.owner_started) == (4242, os.getpid(), api.processes.process_started(os.getpid()))
    api._remove_pid_file(tmp_path)
    assert not api._pid_file_path(tmp_path).exists()


def test_remove_pid_file_is_a_noop_when_missing(tmp_path):
    api._remove_pid_file(tmp_path)  # must not raise


# --- graceful-shutdown counterpart to orphan reconciliation ----------------------------

class _FakeProcess:
    def __init__(self, pid, alive=True):
        self.pid = pid
        self._alive = alive

    def poll(self):
        return None if self._alive else 0


def test_terminate_active_job_kills_the_running_process_group(tmp_path, monkeypatch):
    jobs = api.JobManager()
    monkeypatch.setattr(api, "JOBS", jobs)
    job = jobs.create(tmp_path / "in.png", {}, "trellis", "flicker", None, tmp_path)
    job.process = _FakeProcess(4242)
    killed = []
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    api._terminate_active_job()

    assert killed == [4242]


def test_terminate_active_job_is_a_noop_with_no_active_job(monkeypatch):
    jobs = api.JobManager()
    monkeypatch.setattr(api, "JOBS", jobs)
    killed = []
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    api._terminate_active_job()  # must not raise

    assert killed == []


def _valid_rig_sidecar(asset: bytes, scene: bytes) -> bytes:
    import hashlib

    return json.dumps({
        "schemaVersion": 1,
        "rigProfile": "test",
        "assetFingerprint": "sha256:" + hashlib.sha256(asset).hexdigest(),
        "coordinateSpace": "armature-local",
        "mirror": {"axis": "X", "origin": 0},
        "joints": {"joint": {
            "label": "Joint", "position": [0, 0, 0], "sourceBone": "DEF-joint",
            "parent": None, "mirrorOf": None,
        }},
        "corrections": {"joint": {
            "sourcePosition": [0, 0, 0], "targetPosition": [0, 1, 0],
            "delta": [0, 1, 0], "mirrored": False,
        }},
        "binding": {
            "adapter": "test",
            "sceneFingerprint": "sha256:" + hashlib.sha256(scene).hexdigest(),
            "metarigObjectId": "object",
            "joints": {"joint": {"targets": [
                {"boneId": "bone", "boneName": "bone", "endpoint": "head"}
            ]}},
        },
    }).encode()


def test_terminate_active_job_also_kills_a_running_rebind(tmp_path, monkeypatch):
    rig_jobs = api.RIG_JOBS.__class__(tmp_path)
    job = rig_jobs.create(
        "asset.glb", b"glb", b"blend", _valid_rig_sidecar(b"glb", b"blend")
    )
    job.process = _FakeProcess(5252)
    killed = []
    monkeypatch.setattr(api, "RIG_JOBS", rig_jobs)
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    api._terminate_active_job()

    assert killed == [5252]


def test_terminate_active_job_also_kills_a_running_prop_bake(tmp_path, monkeypatch):
    props_jobs = api.PROPS_JOBS.__class__(tmp_path)
    job = props_jobs.create("sheet.glb", b"glb", {})
    job.process = _FakeProcess(6262)
    killed = []
    monkeypatch.setattr(api, "PROPS_JOBS", props_jobs)
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    api._terminate_active_job()

    assert killed == [6262]


def test_a_prop_bake_waits_for_a_running_rig_rebind(tmp_path, monkeypatch):
    """Both are headless Blender; a generation already refused to start beside either."""
    rig_jobs = api.RIG_JOBS.__class__(tmp_path)
    monkeypatch.setattr(api, "RIG_JOBS", rig_jobs)
    assert api.busy_reason("props") is None
    job = rig_jobs.create(
        "asset.glb", b"glb", b"blend", _valid_rig_sidecar(b"glb", b"blend")
    )
    assert api.busy_reason("props") == "a rig rebind is running; wait for it to finish"
    job.status = "done"
    assert api.busy_reason("props") is None


@pytest.mark.posix
def test_terminate_active_job_stops_picture_animate_skin_and_download(tmp_path, monkeypatch):
    """A server stop signals each of those children, not only generate and finish."""
    import signal
    import subprocess

    sleepers = []

    def sleeper():
        proc = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
        sleepers.append(proc)
        return proc

    try:
        pictures = api.image_api.ImageJobManager(tmp_path)
        picture = pictures.create("cat", {"steps": 1}, output_path=tmp_path / "pic" / "cat.png")
        picture.process = sleeper()
        picture.status = "running"
        monkeypatch.setattr(api.image_api, "MANAGER", pictures)

        import autorig_api

        animate = autorig_api.AnimateJobManager(tmp_path / "animate", tmp_path / "motions")
        clip = tmp_path / "clip"
        clip.mkdir()
        animate_job = autorig_api.AnimateJob(
            "a" * 32, "animate", clip, clip / "out.glb", [], 1.0, {},
        )
        animate_job.process = sleeper()
        animate_job.status = "running"
        animate.jobs[animate_job.id] = animate_job
        animate.active = animate_job.id
        monkeypatch.setattr(api, "ANIMATE_JOBS", animate)

        builds = api.skins_api.SkinBuilds(type("Store", (), {"output": tmp_path})())
        skin_job = api.skins_api.SkinBuild("b" * 32, "c" * 12)
        skin_job.process = sleeper()
        skin_job.status = "running"
        builds.jobs[skin_job.id] = skin_job
        builds.active = skin_job.id
        monkeypatch.setattr(api.skins_api, "BUILDS", builds)

        download = type("Run", (), {"process": sleeper(), "status": "running"})()
        monkeypatch.setattr(api, "DOWNLOADS", {"sf3d": download})

        api._terminate_active_job()

        for proc in sleepers:
            proc.wait(timeout=2)
            assert proc.returncode == -signal.SIGTERM
    finally:
        for proc in sleepers:
            if proc.poll() is None:
                import os
                os.killpg(proc.pid, signal.SIGKILL)


def test_terminate_active_job_also_kills_a_running_finish(tmp_path, monkeypatch):
    """Its repaint runs in a process group of its own, so the server's exit alone
    leaves it running until the next start's reconciliation finds its pid file."""
    finish_jobs = api.FINISH_JOBS.__class__(tmp_path)
    job = finish_jobs.create("asset.glb", b"glb", b"png", {})
    job.process = _FakeProcess(7272)
    killed = []
    monkeypatch.setattr(api, "FINISH_JOBS", finish_jobs)
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    api._terminate_active_job()

    assert killed == [7272]


def test_handler_exposes_typed_rig_rebind_routes():
    source = MODULE_PATH.read_text()

    assert '["api", "rig", "rebind"]' in source
    assert "_create_rig_job" in source
    assert "_rig_events" in source
    assert "_rig_status" in source
    assert "_rig_artifact" in source
    assert "_cancel_rig_job" in source


def test_terminate_active_job_is_a_noop_when_process_already_exited(tmp_path, monkeypatch):
    jobs = api.JobManager()
    monkeypatch.setattr(api, "JOBS", jobs)
    job = jobs.create(tmp_path / "in.png", {}, "trellis", "flicker", None, tmp_path)
    job.process = _FakeProcess(4242, alive=False)
    killed = []
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    api._terminate_active_job()

    assert killed == []


# --- startup reconciliation of pid files a dead server left behind ---------------------

@pytest.mark.posix
def test_reconcile_annotates_and_clears_a_dead_orphan(tmp_path, monkeypatch):
    job_dir = tmp_path / "some-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242")
    (job_dir / "run.log").write_text("views decoded (100s)\n")
    monkeypatch.setattr(api.os, "killpg", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))

    touched = api._reconcile_orphaned_jobs(tmp_path)

    assert touched == ["some-job"]
    assert not (job_dir / "pid").exists()
    assert "died mid-run" in (job_dir / "run.log").read_text()


def _group_ends_when_stopped(monkeypatch, stopped):
    """A fake process group that is running until it is asked to stop, then gone, as a worker that
    obeys the polite stop is. Records each pid asked to stop in `stopped`."""
    state = {"running": True}

    def stop(pid):
        stopped.append(pid)
        state["running"] = False

    monkeypatch.setattr(api, "_process_group_alive", lambda pid: state["running"])
    monkeypatch.setattr(api, "_killpg_if_alive", stop)


def test_reconcile_kills_and_annotates_a_live_orphan(tmp_path, monkeypatch):
    job_dir = tmp_path / "live-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242")
    (job_dir / "run.log").write_text("step 3/15\n")
    killed = []
    _group_ends_when_stopped(monkeypatch, killed)

    touched = api._reconcile_orphaned_jobs(tmp_path)

    assert touched == ["live-job"]
    assert killed == [4242]
    assert "orphaned generation" in (job_dir / "run.log").read_text()
    assert not (job_dir / "pid").exists()


@pytest.mark.posix
def test_reconcile_forces_a_real_worker_that_ignores_the_first_stop(tmp_path, monkeypatch):
    """On a Mac a worker that shrugs off the polite stop was logged as stopped and its pid file
    deleted while it ran on. The cleanup must confirm the group is gone, forcing it if need be."""
    import threading

    from deaf_worker import _DEAF_WORKER, kill_and_reap

    from image_to_3dlab import processes

    monkeypatch.setattr(api, "RESTART_STOP_GRACE_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(api, "RESTART_FORCE_GRACE_SECONDS", 0.5, raising=False)
    ready = tmp_path / "ready"
    worker = subprocess.Popen([sys.executable, "-c", _DEAF_WORKER, str(ready)], **processes.group_popen_kwargs())
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), "the worker never began ignoring SIGTERM"
        job_dir = tmp_path / "stubborn-job"
        job_dir.mkdir()
        (job_dir / "run.log").write_text("step 3/15\n")
        dead_owner = _an_ended_process()
        (job_dir / "pid").write_text(processes.pid_record(
            worker.pid, owner=dead_owner, started=processes.process_started(worker.pid)))
        # The worker is this test's child, so an ended one stays a zombie, which still counts as a
        # group, until reaped. Its real-life parent is gone and the system reaps it at once.
        reaper = threading.Thread(target=worker.wait, daemon=True)
        reaper.start()

        touched = api._reconcile_orphaned_jobs(tmp_path)

        reaper.join(2)
        assert worker.poll() is not None, "the worker is still running: the cleanup never forced it"
        assert touched == ["stubborn-job"]
        assert not (job_dir / "pid").exists()
        assert "terminated on restart" in (job_dir / "run.log").read_text()
    finally:
        kill_and_reap(worker)


def test_reconcile_keeps_the_pid_file_of_a_worker_it_cannot_stop(tmp_path, monkeypatch):
    job_dir = tmp_path / "unstoppable-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242")
    (job_dir / "run.log").write_text("step 3/15\n")
    asked, forced = [], []
    monkeypatch.setattr(api, "RESTART_STOP_GRACE_SECONDS", 0.05, raising=False)
    monkeypatch.setattr(api, "RESTART_FORCE_GRACE_SECONDS", 0.05, raising=False)
    monkeypatch.setattr(api, "_process_group_alive", lambda pid: True)
    monkeypatch.setattr(api, "_killpg_if_alive", asked.append)
    monkeypatch.setattr(api.processes, "kill_group", forced.append)

    touched = api._reconcile_orphaned_jobs(tmp_path)

    log = (job_dir / "run.log").read_text()
    assert touched == ["unstoppable-job"]
    assert asked == [4242] and forced == [4242]
    assert (job_dir / "pid").read_text() == "4242", "the note was removed while the worker still runs"
    assert "terminated on restart" not in log
    assert "4242" in log and "could not be stopped" in log and "still running" in log


@pytest.mark.posix
def test_reconcile_survives_a_missing_run_log(tmp_path, monkeypatch):
    job_dir = tmp_path / "no-log-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242")
    monkeypatch.setattr(api.os, "killpg", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))

    touched = api._reconcile_orphaned_jobs(tmp_path)

    assert touched == ["no-log-job"]
    assert not (job_dir / "pid").exists()


def test_reconcile_discards_an_unparseable_pid_file(tmp_path):
    job_dir = tmp_path / "bad-pid-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text("not-a-pid")

    touched = api._reconcile_orphaned_jobs(tmp_path)

    assert touched == []
    assert not (job_dir / "pid").exists()


@pytest.mark.parametrize("note", ["0", "-5", "4242 0"])
def test_reconcile_discards_a_note_naming_no_possible_process_and_stops_nothing(tmp_path, monkeypatch, note):
    # Before, a note of 0 passed the group check (killpg(0, 0) is the caller's own group) and
    # the studio sent SIGTERM to itself at startup; an owner of 0 left the job running.
    job_dir = tmp_path / "corrupt-note-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text(note)
    stopped = []
    monkeypatch.setattr(api, "_process_alive", lambda pid: True)
    monkeypatch.setattr(api, "_process_group_alive", lambda pid: True)
    monkeypatch.setattr(api, "_killpg_if_alive", stopped.append)

    touched = api._reconcile_orphaned_jobs(tmp_path)

    assert touched == []
    assert stopped == []
    assert not (job_dir / "pid").exists()


def test_reconcile_leaves_a_folder_named_pid_alone(tmp_path):
    """A prop, or anything else, called `pid` is a folder; unlinking it raised
    PermissionError and the viewer would not start until someone deleted it by hand."""
    folder = tmp_path / "sheet__props__20260926-100000" / "finished" / "pid"
    folder.mkdir(parents=True)
    (folder / "pid_LOD0.glb").write_bytes(b"glb")

    assert api._reconcile_orphaned_jobs(tmp_path) == []
    assert (folder / "pid_LOD0.glb").is_file()


def test_reconcile_is_a_noop_with_no_leftover_jobs(tmp_path):
    assert api._reconcile_orphaned_jobs(tmp_path) == []


def test_trellis_build_args_skips_resume_caches_unless_debug(tmp_path):
    settings = api.validate_settings({})
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "run.glb", settings,
                   "trellis", debug=False)
    args = api._trellis_build_args(job)
    assert "--no-save-latents" in args and "--no-save-decode" in args
    job.debug = True
    args = api._trellis_build_args(job)
    assert "--no-save-latents" not in args and "--no-save-decode" not in args


# --- a failed run must say why, not just "exited with code 1" (2026-09-03) ---
def test_failure_reason_returns_the_generators_last_words():
    log = [
        "[rss 0.13 GB]",
        "Sampling shape SLat:  50%|#####     | 6/12 [01:40<01:38, 16.38s/it]",
        "[rss 0.21 GB]",
        "dog.png carries an alpha channel, but 39% of its outer border is still opaque.",
        "Fix: re-export the image with a transparent background.",
        "generator exited with code 1",
    ]
    reason = api.failure_reason(log)
    assert reason is not None
    assert "39%" in reason
    assert "transparent background" in reason
    assert "rss" not in reason and "Sampling" not in reason


# --- GPU memory shortage: said once, in a sentence, instead of after a GDB backtrace ------
# What an actual Pixal3D run on an RX 7900 XTX left behind (2026-10-07) while ComfyUI-3D
# held 13.7 GB of the card. ggml aborts, so the last words are a backtrace and the wrapper
# restating the signal; the one line that explains anything is 40 lines up.
OOM_LOG = [
    "[5/6] texture SLAT flow (HR 1024, NAF@1024) + PBR decode",
    "[trellis] using ROCm0 (24560 MB) [auto]",
    ("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 11329.27 MiB on device 0: "
     "cudaMalloc failed: out of memory"),
    "ggml_gallocr_reserve_n_impl: failed to allocate ROCm0 buffer of size 11879596032",
    "#7  0x00005639cd310495 in trellis::naf_upsample_ggml()",
    "terminate called after throwing an instance of 'std::runtime_error'",
    "  what():  naf_upsample_ggml: graph alloc failed",
    "[rss 0.32 GB]",
    "trellis-cli exited with code -6",
    "generator exited with code 1",
]


def test_a_gpu_that_ran_out_of_memory_says_so_instead_of_the_signal():
    """-6 is SIGABRT and means nothing to a user. 'The GPU did not have enough free
    memory' means everything, and it was in the log all along."""
    reason = api.failure_reason(OOM_LOG)
    assert reason is not None
    assert "out of memory" in reason
    assert "free memory" in reason
    assert "Close it and run this again" in reason
    # The backtrace and the bare exit code are what it replaced.
    assert "GDB" not in reason and "naf_upsample_ggml() " not in reason
    assert "exited with code" not in reason


def test_a_normal_failure_still_reads_as_the_generator_spoke_it():
    """The memory message must not swallow every other failure's own words."""
    log = ["[rss 0.1 GB]", "RuntimeError: weights missing", "generator exited with code 1"]
    reason = api.failure_reason(log)
    assert reason is not None and "weights missing" in reason


def test_out_of_memory_is_only_called_when_the_log_says_so():
    assert api.out_of_memory_reason(["all fine", "generator exited with code 0"]) is None


def test_a_backend_with_no_declared_need_never_asks_the_gpu(monkeypatch):
    """A CPU route must not be refused for having no card."""
    monkeypatch.setattr(api, "gpu_busy_note", lambda *a, **k: pytest.fail("asked the GPU"))
    assert api.gpu_busy_check(api.BACKENDS["trellis"]) is None


def test_a_backend_that_declares_a_need_is_checked(monkeypatch):
    # Asking the real card made this a coin flip on a busy machine, which is how a green
    # suite turns red for reasons that have nothing to do with the change under test.
    monkeypatch.setattr(api, "gpu_busy_note", lambda wanted: None)
    spec = api.BACKENDS["pixal3d"]
    assert spec.gpu_memory_wanted is not None
    assert api.gpu_busy_check(spec) is None


def test_a_route_with_no_need_is_never_asked_about_the_card(monkeypatch):
    """A CPU route must not be warned about having no card, so the card is not asked."""
    def refuse(wanted):
        raise AssertionError("the card must not be asked for a route that needs none")

    monkeypatch.setattr(api, "gpu_busy_note", refuse)
    for backend_id, spec in api.BACKENDS.items():
        if spec.gpu_memory_wanted is None:
            assert api.gpu_busy_check(spec) is None, backend_id


# --- Stable Fast 3D: one route, two installs that must not be confused ---------------------

def test_sf3d_runs_in_its_own_venv_on_amd_and_in_this_interpreter_on_a_mac():
    """The Apple route installs SF3D into the interpreter the viewer runs in. The AMD route
    gives it a venv, because its pins break the shared environment -- so the two installs
    are in different places and a spec pointing at one is wrong on the other."""
    amd = api.sf3d_spec(api.AMD)
    apple = api.sf3d_spec(api.APPLE)
    assert amd.interpreter == api.SF3D_ROCM_PYTHON
    assert ".venv" in str(amd.interpreter)
    assert apple.interpreter != amd.interpreter
    # Not "no .venv in the path": the suite itself often runs from one.
    assert apple.interpreter == Path(sys.executable)
    # One id, so the studio's saved setting still names the same route either way.
    assert amd.id == apple.id == "sf3d"
    assert amd.wrapper == apple.wrapper, "only the interpreter differs"


def test_sf3d_readiness_proves_the_right_install_for_each_machine(monkeypatch):
    """A shared source file is true on a Mac that has only ever built the Apple install, and
    on a Linux box whose texture baker compiled with no GPU kernels in it -- which is the
    failure this route had. Each machine needs its own proof, and its own hint."""
    # This machine may well have it installed, so the not-installed hints are read against
    # paths that are definitely absent -- otherwise the test asserts on whatever the host
    # happens to have, and passes for the wrong reason.
    absent = Path("/nonexistent/stable-fast-3d")
    monkeypatch.setattr(api, "SF3D_ROCM_MARKER", absent / ".i2l-build-complete")
    monkeypatch.setattr(api, "SF3D_ROCM_PYTHON", absent / ".venv" / "bin" / "python")
    monkeypatch.setattr(api, "SF3D_REPO_DEFAULT", absent)

    amd = api._sf3d_readiness(api.AMD)
    apple = api._sf3d_readiness(api.APPLE)
    assert amd["ready"] is False and apple["ready"] is False
    # Each hint names its own installer, so "not installed" is actionable.
    assert "bootstrap_sf3d_rocm.py" in amd["build"]["hint"]
    assert "bootstrap_sf3d.py" in apple["build"]["hint"]
    assert "bootstrap_macos.sh" not in apple["build"]["hint"]
    assert "bootstrap_sf3d_rocm.py" not in apple["build"]["hint"]

    # And when it is installed, AMD proves it from its venv rather than from the checkout
    # the two routes share.
    monkeypatch.setattr(api, "SF3D_ROCM_MARKER", Path(__file__))
    monkeypatch.setattr(api, "SF3D_ROCM_PYTHON", Path(sys.executable))
    monkeypatch.setattr(api, "_sf3d_weights", lambda: [
        {"label": "Stable Fast 3D", "present": True, "human_present": "3.8 GB"}])
    installed = api._sf3d_readiness(api.AMD)
    assert installed["ready"] is True and installed["build"]["hint"] is None
    assert str(api.SF3D_ROCM_PYTHON) in installed["build"]["interpreter"]


def test_sf3d_on_amd_is_not_ready_without_its_weights(monkeypatch):
    """Built but never downloaded (code-only, or stopped by the gated licence): a run would
    have fetched ~4.9 GB nobody agreed to."""
    monkeypatch.setattr(api, "SF3D_ROCM_MARKER", Path(__file__))
    monkeypatch.setattr(api, "SF3D_ROCM_PYTHON", Path(sys.executable))
    monkeypatch.setattr(api, "_sf3d_weights", lambda: [
        {"label": "Stable Fast 3D", "present": False, "human_present": "0 B",
         "bytes_present": 0, "bytes_expected": 4},
        {"label": "DINOv2 image encoder", "present": True, "human_present": "1.1 GB",
         "bytes_present": 4, "bytes_expected": 4}])
    readiness = api._sf3d_readiness(api.AMD)
    assert readiness["ready"] is False
    assert readiness["missing_weights"] == ["Stable Fast 3D"]
    assert "--weights-only" in readiness["build"]["hint"]


def test_sf3d_on_a_mac_is_not_ready_with_only_the_checkout(tmp_path, monkeypatch):
    """system.py proves the code is there. It does not prove the weights are."""
    checkout = tmp_path / "stable-fast-3d"
    (checkout / "sf3d").mkdir(parents=True)
    (checkout / "sf3d" / "system.py").write_text("installed\n")
    monkeypatch.setattr(api, "SF3D_REPO_DEFAULT", checkout)
    monkeypatch.setattr(api, "_sf3d_weights", lambda host=None: [
        {"label": "Stable Fast 3D", "present": False, "human_present": "0 B", "note": "",
         "bytes_present": 0, "bytes_expected": 4},
        {"label": "DINOv2 image encoder", "present": False, "human_present": "0 B", "note": "",
         "bytes_present": 0, "bytes_expected": 4},
    ])
    readiness = api._sf3d_readiness(api.APPLE)
    assert readiness["ready"] is False
    assert readiness["missing_weights"] == ["Stable Fast 3D", "DINOv2 image encoder"]
    text = (readiness["build"]["hint"] or "") + (readiness.get("warning") or "")
    assert "Setup" in text
    assert "GB" in text or "MB" in text
    assert "bootstrap_sf3d_rocm.py" not in text

def test_sf3d_is_offered_on_an_amd_card_and_still_on_a_mac():
    import backend_catalog

    entry = backend_catalog.BY_ID["sf3d"]
    assert entry.runs_here(backend_catalog.AMD, "linux") is True
    assert entry.runs_here(backend_catalog.APPLE, "darwin") is True
    assert api.sf3d_spec(api.AMD).label != api.sf3d_spec(api.APPLE).label, \
        "two installs behind one label is how a user picks the wrong one"


def test_the_sf3d_download_command_is_the_amd_bootstrap_on_an_amd_card():
    """The Setup button runs a command, and the Mac one installs into the shared
    interpreter -- which is exactly what this route exists to stop doing on Linux."""
    import backend_catalog
    import download_api

    command = download_api.command_for("sf3d", backend_catalog.AMD)
    assert command is not None
    assert any("bootstrap_sf3d_rocm.py" in part for part in command), command
    assert "--yes" in command


def test_a_run_that_may_not_fit_is_flagged_before_it_starts(monkeypatch):
    monkeypatch.setattr(api, "gpu_busy_note", lambda wanted: "the GPU has 2.0 GB free")
    assert api.gpu_busy_check(api.BACKENDS["pixal3d"]) == "the GPU has 2.0 GB free"


def test_a_busy_card_is_a_heads_up_not_a_refusal():
    """An AMD APU can report a small VRAM figure while borrowing system RAM, so a busy note
    must ride along with the run rather than stop it."""
    warning = api.gpu_busy_warning("the GPU has 2.0 GB free.")
    assert warning.startswith("Heads up: the GPU has 2.0 GB free.")
    assert "may fail" in warning


def test_no_busy_note_means_no_warning():
    assert api.gpu_busy_warning(None) is None


def test_the_generate_handler_never_refuses_for_a_busy_card():
    """The handler used to answer 409 on a busy card; it must now start the run."""
    import inspect
    source = inspect.getsource(api.Handler)
    assert "gpu_busy_warning(busy)" in source
    assert '{"error": f"{spec.label}: {busy}"}' not in source


def test_a_bug_in_a_routes_settings_check_is_reported_as_a_sentence():
    """A `KeyError` on a setting name reached the browser as a bare `'max_num_view'` with
    nothing on the server's terminal, so the run looked like it had simply stopped.
    ValueError is still the user's problem and stays a 422; anything else is our bug."""
    import inspect
    source = inspect.getsource(api.Handler)
    assert "validate_settings raised" in source, "the traceback must reach the terminal"
    assert "_send_json(500" in source
    assert "bug in the route's settings" in source, "and say so in the browser"


def test_every_backend_answers_the_check_without_raising():
    """The check runs on every generate request, so a backend that forgot to declare a need
    must get a plain None rather than an AttributeError at click time."""
    for name, spec in api.BACKENDS.items():
        assert api.gpu_busy_check(spec) is None or "GPU has" in api.gpu_busy_check(spec), name


def test_failure_reason_is_none_when_only_progress_noise():
    log = ["[rss 0.13 GB]", "Sampling shape SLat: 100%|##########| 12/12 [02:49<00:00]",
           "Loading TRELLIS.2 pipeline (load_rembg=False)...", "generator exited with code 1"]
    assert api.failure_reason(log) is None


def test_failure_reason_stops_at_the_noise_above_the_message():
    """Only the trailing block is the reason; earlier output is not dragged in."""
    log = ["an unrelated earlier line", "[rss 0.13 GB]", "the actual failure"]
    assert api.failure_reason(log) == "the actual failure"


def test_failure_reason_keeps_a_traceback_together():
    log = ["[rss 0.1 GB]", "Traceback (most recent call last):",
           '  File "x.py", line 1, in <module>', "RuntimeError: weights missing"]
    reason = api.failure_reason(log)
    assert reason.startswith("Traceback")
    assert reason.endswith("RuntimeError: weights missing")


def test_pixal3d_steps_default_to_auto_and_leave_the_choice_to_the_wrapper():
    settings = api._pixal3d_validate_settings({})
    assert settings["steps"] == "auto"
    job = types.SimpleNamespace(image_path=Path("i.png"), output_path=Path("o.glb"),
                                settings=settings)
    assert "--steps" not in api._pixal3d_build_args(job)


def test_pixal3d_full_steps_are_passed_through():
    settings = api._pixal3d_validate_settings({"steps": "12"})
    job = types.SimpleNamespace(image_path=Path("i.png"), output_path=Path("o.glb"),
                                settings=settings)
    args = api._pixal3d_build_args(job)
    assert args[args.index("--steps") + 1] == "12"


@pytest.mark.parametrize("steps", [8, 0, "fast", None])
def test_pixal3d_steps_outside_the_offered_choices_are_refused(steps):
    with pytest.raises(ValueError):
        api._pixal3d_validate_settings({"steps": steps})


def test_reconcile_leaves_a_job_whose_owner_is_still_alive(tmp_path, monkeypatch):
    """A Finish run driven by another live process (a second viewer, a script) is not an
    orphan. Starting the viewer used to kill one mid-repaint (2026-09-29)."""
    job_dir = tmp_path / "someone-elses-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242 5151")
    killed = []
    monkeypatch.setattr(api, "_process_alive", lambda pid: pid == 5151)
    monkeypatch.setattr(api, "_process_group_alive", lambda pid: True)
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    assert api._reconcile_orphaned_jobs(tmp_path) == []
    assert killed == []
    assert (job_dir / "pid").read_text() == "4242 5151"


def test_reconcile_kills_a_live_job_whose_owner_died(tmp_path, monkeypatch):
    job_dir = tmp_path / "orphan"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242 5151")
    killed = []
    monkeypatch.setattr(api, "_process_alive", lambda pid: False)
    _group_ends_when_stopped(monkeypatch, killed)

    assert api._reconcile_orphaned_jobs(tmp_path) == ["orphan"]
    assert killed == [4242]


def test_reconcile_leaves_a_process_that_was_given_the_jobs_number_since(tmp_path, monkeypatch):
    """The job ended long ago and its number went to another process, which leads a group of
    its own (a terminal's shell does). Starting the studio stopped that process and its group."""
    job_dir = tmp_path / "ended-long-ago"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242 5151 Mon-Nov-23-10:00:00-2026")
    (job_dir / "run.log").write_text("step 3/15\n")
    killed = []
    monkeypatch.setattr(api, "_process_alive", lambda pid: False)
    monkeypatch.setattr(api, "_process_group_alive", lambda pid: True)
    monkeypatch.setattr(api.processes, "process_started", lambda _pid, windows=False: "Tue-Nov-24-09:00:00-2026")
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    assert api._reconcile_orphaned_jobs(tmp_path) == ["ended-long-ago"]
    assert killed == []
    assert "died mid-run" in (job_dir / "run.log").read_text()
    assert not (job_dir / "pid").exists()


@pytest.mark.parametrize("owner_now, left_alone", [("owner-then", True), ("owner-now", False)],
                         ids=["the studio that started it", "another process given its number"])
def test_reconcile_leaves_a_job_only_to_the_studio_that_started_it(tmp_path, monkeypatch, owner_now, left_alone):
    """The studio that started the job had died and its number had gone to another program,
    which counted as that studio still running the job: the job was left running for good."""
    job_dir = tmp_path / "someone-elses-job"
    job_dir.mkdir()
    (job_dir / "pid").write_text("4242 5151 job-then owner-then")
    killed = []
    monkeypatch.setattr(api, "_process_alive", lambda pid: pid == 5151)
    monkeypatch.setattr(api.processes, "process_started",
                        lambda pid, windows=False: {4242: "job-then", 5151: owner_now}[pid])
    _group_ends_when_stopped(monkeypatch, killed)

    assert api._reconcile_orphaned_jobs(tmp_path) == ([] if left_alone else ["someone-elses-job"])
    assert killed == ([] if left_alone else [4242])


@pytest.mark.posix
@pytest.mark.parametrize("owner_noted", ["as it started", "as starting at another time"])
def test_reconcile_with_real_processes_leaves_a_job_only_to_its_living_studio(tmp_path, owner_noted):
    import subprocess

    from image_to_3dlab import processes

    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        job_dir = tmp_path / "tracked-or-not"
        job_dir.mkdir()
        (job_dir / "pid").write_text(processes.pid_record(job.pid, owner=owner.pid) if owner_noted == "as it started"
                                     else processes.pid_record(job.pid, owner=owner.pid, owner_started="1.000001"))

        touched = api._reconcile_orphaned_jobs(tmp_path)

        try:
            job.wait(5 if owner_noted != "as it started" else 0.5)
            stopped = True
        except subprocess.TimeoutExpired:
            stopped = False
        assert (touched, stopped) == (([], False) if owner_noted == "as it started" else (["tracked-or-not"], True))
    finally:
        for process in (owner, job):
            process.kill()
            process.wait()


def _an_ended_process():
    import subprocess

    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    return ended.pid


@pytest.mark.posix
@pytest.mark.parametrize("note", ["the job's own", "one naming another start"])
def test_reconcile_stops_a_real_left_job_but_not_a_process_given_its_number(tmp_path, note):
    import subprocess

    from image_to_3dlab import processes

    # A real process leading a group of its own, as a job does and as a terminal's shell does.
    running = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        job_dir = tmp_path / "left-by-a-killed-studio"
        job_dir.mkdir()
        owner = _an_ended_process()     # the studio that started it, gone
        (job_dir / "pid").write_text(processes.pid_record(running.pid, owner=owner) if note == "the job's own"
                                     else f"{running.pid} {owner} Mon-Nov-23-10:00:00-2020")

        assert api._reconcile_orphaned_jobs(tmp_path) == ["left-by-a-killed-studio"]

        try:
            running.wait(5)
            stopped = True
        except subprocess.TimeoutExpired:
            stopped = False
        assert stopped is (note == "the job's own")
    finally:
        running.kill()
        running.wait()


def test_reconcile_notes_a_finish_run_in_its_steps_log(tmp_path, monkeypatch):
    job_dir = tmp_path / "fox__finish__20260929-101010"
    (job_dir / "steps").mkdir(parents=True)
    (job_dir / "steps" / "run.log").write_text("step 3/15\n")
    (job_dir / "pid").write_text("4242")
    monkeypatch.setattr(api, "_process_group_alive", lambda pid: False)

    api._reconcile_orphaned_jobs(tmp_path)
    assert "died mid-run" in (job_dir / "steps" / "run.log").read_text()


# --- TRELLIS.2 on NVIDIA: same id, Microsoft's own code, the Mac path unchanged ---
def test_trellis_on_a_mac_keeps_the_metal_port():
    spec = api.trellis_spec(api.APPLE)
    assert spec.wrapper == api.WRAPPER and spec.interpreter == api.PYTHON
    assert spec.requires_alpha is True
    assert spec.readiness is api.setup_status


def test_trellis_on_nvidia_runs_the_cuda_generator():
    spec = api.trellis_spec(api.backend_catalog.NVIDIA)
    assert spec.id == "trellis"
    assert spec.wrapper == api.TRELLIS_CUDA_WRAPPER and spec.wrapper.is_file()
    assert spec.interpreter == api.TRELLIS_CUDA_PYTHON
    # It mattes with our own remover, so an opaque upload is fine.
    assert spec.requires_alpha is False
    assert spec.readiness is api.cuda_setup_status


def test_trellis_is_offered_on_an_amd_card(monkeypatch):
    """It used not to be, for a reason that turned out not to be the card: the extensions
    all have working ROCm builds, and attention moved to AuleAttention. What matters now is
    that the spec names the ROCm venv rather than this interpreter or the NVIDIA one."""
    monkeypatch.setattr(api.backend_catalog, "host_platform", lambda: api.AMD)
    here = {b["id"]: b["runs_here"] for b in api.backends_payload()["backends"]}
    assert here["trellis"] is True

    spec = api.trellis_spec(api.AMD)
    assert spec.interpreter == api.TRELLIS_ROCM_PYTHON
    assert "trellis-rocm" in str(spec.interpreter)
    assert spec.wrapper == api.TRELLIS_ROCM_WRAPPER
    # Like the NVIDIA route it mattes images itself, so it must not demand alpha.
    assert spec.requires_alpha is False


def test_the_two_linux_trellis_specs_differ_only_in_where_they_run():
    """One pipeline, two cards: the settings, stages and line parser must not diverge."""
    cuda_spec = api.trellis_spec(api.NVIDIA)
    amd_spec = api.trellis_spec(api.AMD)
    assert amd_spec.default_settings == cuda_spec.default_settings
    assert amd_spec.stages == cuda_spec.stages
    assert amd_spec.parse_line is cuda_spec.parse_line
    assert amd_spec.validate_settings is cuda_spec.validate_settings
    assert amd_spec.interpreter != cuda_spec.interpreter


def test_pixal3d_runs_on_an_amd_card(monkeypatch):
    """The one 3D route with an api.AMD install, so the Generate dropdown must keep it there."""
    monkeypatch.setattr(api.backend_catalog, "host_platform", lambda: api.AMD)
    here = {b["id"]: b["runs_here"] for b in api.backends_payload()["backends"]}
    assert here["pixal3d"] is True


def test_cuda_args_drop_the_mac_only_flags(tmp_path):
    settings = api.validate_settings({"allow_rembg": True, "sparse_attn_backend": "mlx"})
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb",
                  settings, "trellis")
    args = api._trellis_cuda_build_args(job)
    assert args[:2] == [str(tmp_path / "in.png"), str(tmp_path / "out.glb")]
    assert "--allow-rembg" not in args and "--sparse-attn-backend" not in args
    assert "--no-save-latents" in args
    job.debug = True
    assert "--no-save-latents" not in api._trellis_cuda_build_args(job)


def test_cuda_args_are_ones_the_generator_accepts(tmp_path):
    import trellis_cuda_generate

    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb",
                  api.validate_settings({}), "trellis")
    parsed = trellis_cuda_generate.parse_args(api._trellis_cuda_build_args(job))
    assert parsed.resolution == "1024" and parsed.save_latents is False


def _cuda_install(tmp_path, monkeypatch, *, built=True, patched=True):
    vendor = tmp_path / "trellis-cuda"
    python = vendor / ".venv" / "bin" / "python"
    marker = vendor / ".i2l-build-complete"
    if built:
        python.parent.mkdir(parents=True)
        python.write_text("")
        marker.write_text("{}")
    monkeypatch.setattr(api, "TRELLIS_CUDA_PYTHON", python)
    monkeypatch.setattr(api, "TRELLIS_CUDA_MARKER", marker)
    monkeypatch.setattr(api, "weights_on_disk", lambda *a, **k: {})
    monkeypatch.setattr(api, "trellis_cuda_bria_patched", lambda *a: patched)


def test_cuda_route_is_ready_when_built_and_patched(tmp_path, monkeypatch):
    _cuda_install(tmp_path, monkeypatch)
    monkeypatch.setattr(api, "trellis_weight_gap", lambda host=None: ([], "16.5 GB"))
    assert api.cuda_setup_status(api.NVIDIA)["ready"] is True


def test_linux_trellis_is_not_ready_without_weights_or_a_local_pipeline(tmp_path, monkeypatch):
    """Patched code and an empty cache still has nothing to load. pipeline.json is the
    local tree; without it, and without the cache, generate would ask the hub."""
    _cuda_install(tmp_path, monkeypatch)
    monkeypatch.setattr(api, "TRELLIS_CUDA_VENDOR", tmp_path / "no-tree")
    monkeypatch.delenv("I2L_TRELLIS_MODEL_PATH", raising=False)
    monkeypatch.setattr(api, "trellis_weight_gap", lambda host=None: (
        ["TRELLIS.2-4B"], "16.5 GB"))
    status = api.cuda_setup_status(api.NVIDIA)
    assert status["ready"] is False
    warning = status["warning"] or ""
    assert "16.5 GB" in warning and "Setup" in warning and "TRELLIS" in warning


def test_linux_trellis_with_a_local_pipeline_does_not_need_the_cache(tmp_path, monkeypatch):
    _cuda_install(tmp_path, monkeypatch)
    vendor = tmp_path / "trellis-cuda"
    tree = vendor / "models" / "TRELLIS.2-4B"
    tree.mkdir(parents=True)
    (tree / "pipeline.json").write_text("{}\n")
    monkeypatch.setattr(api, "TRELLIS_CUDA_VENDOR", vendor)
    monkeypatch.delenv("I2L_TRELLIS_MODEL_PATH", raising=False)
    monkeypatch.setattr(api, "trellis_weight_gap", lambda host=None: (
        ["TRELLIS.2-4B"], "16.5 GB"))
    status = api.cuda_setup_status(api.NVIDIA)
    assert status["ready"] is True
    assert status["warning"] is None


def test_cuda_route_is_not_ready_without_the_bria_patch(tmp_path, monkeypatch):
    _cuda_install(tmp_path, monkeypatch, patched=False)
    status = api.cuda_setup_status()
    assert status["ready"] is False and status["bria_patched"] is False
    assert "patch_trellis_cuda_no_bria.py" in status["build"]["hint"]


def test_cuda_route_not_built_points_at_its_bootstrap(tmp_path, monkeypatch):
    _cuda_install(tmp_path, monkeypatch, built=False)
    status = api.cuda_setup_status(api.NVIDIA)
    assert status["ready"] is False
    assert "bootstrap_trellis_cuda.py" in status["build"]["hint"]


def test_the_rocm_route_not_built_points_at_its_own_bootstrap(tmp_path, monkeypatch):
    """A hint naming the CUDA bootstrap would send an api.AMD user to a script that refuses
    their card. The ROCm install is faked here because this machine has one, and a test
    that depends on what happens to be built passes for the wrong reason."""
    monkeypatch.setattr(api, "TRELLIS_ROCM_PYTHON", tmp_path / "nope" / "python")
    monkeypatch.setattr(api, "TRELLIS_ROCM_MARKER", tmp_path / "nope" / "marker")
    status = api.cuda_setup_status(api.AMD)
    assert status["ready"] is False
    assert "bootstrap_trellis_rocm.py" in status["build"]["hint"]
    assert "api.NVIDIA" not in status["build"]["hint"]


def _rocm_install(tmp_path, monkeypatch, *, attention=None):
    vendor = tmp_path / "trellis-rocm"
    python = vendor / ".venv" / "bin" / "python"
    marker = vendor / ".i2l-build-complete"
    python.parent.mkdir(parents=True)
    python.write_text("")
    marker.write_text("{}")
    monkeypatch.setattr(api, "TRELLIS_ROCM_VENDOR", vendor)
    monkeypatch.setattr(api, "TRELLIS_ROCM_PYTHON", python)
    monkeypatch.setattr(api, "TRELLIS_ROCM_MARKER", marker)
    monkeypatch.setattr(api, "TRELLIS_ROCM_WRAPPER", python)
    monkeypatch.setattr(api, "weights_on_disk", lambda *a, **k: {})
    monkeypatch.setattr(api, "trellis_cuda_bria_patched", lambda *a: True)
    return vendor


def test_the_rocm_route_is_not_ready_without_its_attention_patches(tmp_path, monkeypatch):
    _rocm_install(tmp_path, monkeypatch)
    status = api.cuda_setup_status(api.AMD)
    assert status["ready"] is False and status["build"]["present"] is False
    assert "patch_trellis_rocm.py" in status["build"]["hint"]


def test_the_rocm_route_is_not_ready_without_aule_installed(tmp_path, monkeypatch):
    import patch_trellis_rocm

    vendor = _rocm_install(tmp_path, monkeypatch)
    monkeypatch.setattr(patch_trellis_rocm, "is_patched", lambda root: True)
    monkeypatch.setattr(api, "trellis_weight_gap", lambda host=None: ([], "16.5 GB"))
    status = api.cuda_setup_status(api.AMD)
    assert status["ready"] is False
    assert "aule" in status["build"]["hint"]
    aule = vendor / ".venv" / "lib" / "python3.11" / "site-packages" / "aule"
    aule.mkdir(parents=True)
    (aule / "__init__.py").write_text("")
    assert api.cuda_setup_status(api.AMD)["ready"] is True


def test_the_nvidia_route_is_not_asked_about_aule(tmp_path, monkeypatch):
    _cuda_install(tmp_path, monkeypatch)
    monkeypatch.setattr(api, "trellis_weight_gap", lambda host=None: ([], "16.5 GB"))
    monkeypatch.setattr(api, "trellis_rocm_attention_problem",
                        lambda *a: pytest.fail("asked an NVIDIA card about aule"))
    assert api.cuda_setup_status(api.NVIDIA)["ready"] is True


def test_dgrauet_hunyuan_is_not_ready_without_its_shape_repo(tmp_path, monkeypatch):
    """The paint weights and the shape venv do not stand in for the shape model."""
    marker = tmp_path / "python"
    marker.write_text("")
    paint = tmp_path / "paint-weights"
    paint.mkdir()
    monkeypatch.setattr(api, "HUNYUAN_PYTHON", marker)
    monkeypatch.setattr(api, "HUNYUAN_WRAPPER", marker)
    monkeypatch.setattr(api, "HUNYUAN_PAINT_VENV", marker)
    monkeypatch.setattr(api, "HUNYUAN_PAINT_WEIGHTS", paint)
    monkeypatch.setattr(api, "HUNYUAN_SHAPE_REPO", tmp_path / "missing-shape-repo")
    readiness = api._hunyuan_readiness()
    assert readiness["ready"] is False
    text = (readiness["build"]["hint"] or "") + (readiness.get("warning") or "")
    assert "Setup" in text
    assert "GB" in text


def test_bria_patch_probe_reads_the_real_checkout_rule(tmp_path):
    assert api.trellis_cuda_bria_patched(tmp_path / "missing") is False


def test_the_old_mac_setup_runner_refuses_other_machines():
    ok, reason = api.setup_available(api.backend_catalog.NVIDIA)
    assert ok is False and "Setup & Status" in reason


def test_cleanup_keeps_the_provenance_sidecar(tmp_path):
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", {}, "trellis")
    for name in ("out.glb", "out.provenance.json", "out.json", "out_latents.pt", "run.log"):
        (tmp_path / name).write_text("x")
    api._cleanup_debug_files(job)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "out.glb", "out.json", "out.provenance.json"]


def test_cleanup_keeps_pixal3d_licence_record_and_camera(tmp_path):
    # Seen on a real NVIDIA pod: with Debug off, a Pixal3D model kept only its .glb. Its
    # licence record is <name>.json and its camera is <name>.svviews/, so it shipped with
    # no provenance, and Finish silently skipped Pixel Match. Both travel with the model.
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", {}, "pixal3d")
    for name in ("out.glb", "out.json", "input__matted.png", "run.log"):
        (tmp_path / name).write_text("x")
    (tmp_path / "out.svviews").mkdir()
    (tmp_path / "out.svviews" / "transforms.json").write_text("{}")
    api._cleanup_debug_files(job)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.glb", "out.json", "out.svviews"]
    assert (tmp_path / "out.svviews" / "transforms.json").is_file()


def test_cleanup_keeps_pixal3d_clean_up_dump(tmp_path):
    """2026-10-18: a studio run's dump was deleted here, so Finish fell back to the classic route."""
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", {}, "pixal3d")
    for name in ("out.glb", "out.json", "out.post.bin", "run.log"):
        (tmp_path / name).write_text("x")
    api._cleanup_debug_files(job)
    assert (tmp_path / "out.post.bin").is_file()


def test_cleanup_keeps_the_pixal3d_shape(tmp_path):
    """New skins repaint this file; deleting it means a full rebuild for every skin."""
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", {}, "pixal3d")
    for name in ("out.glb", "out.json", "out.shape.bin", "run.log"):
        (tmp_path / name).write_text("x")
    api._cleanup_debug_files(job)
    assert (tmp_path / "out.shape.bin").is_file()
    assert not (tmp_path / "run.log").exists()


def test_nvidia_trellis_hides_the_mac_only_controls():
    assert set(api.trellis_spec(api.backend_catalog.NVIDIA).hidden_fields) == {"generate-attention"}
    assert api.trellis_spec(api.APPLE).hidden_fields == ()


def test_catalog_names_the_setup_already_running(monkeypatch):
    monkeypatch.setattr(api, "running_payload", lambda: {"backend": "trellis"})
    assert api.catalog_payload()["running_setup"] == {"backend": "trellis"}
    monkeypatch.setattr(api, "running_payload", lambda: None)
    assert api.catalog_payload()["running_setup"] is None


def test_learned_timings_never_dirty_a_tracked_file(tmp_path, monkeypatch):
    # Seen on a real pod: the viewer rewrote the tracked viewer/generate_baseline.json after
    # a generation, and the curl installer then refused every update ("local edits to
    # tracked files"). Learned timings go to a git-ignored file; the shipped one is read-only.
    shipped = tmp_path / "shipped.json"
    shipped.write_text('{"seconds": {"decode": 100.0, "load": 10.0}}')
    learned = tmp_path / "output" / ".generate_baseline.json"
    monkeypatch.setattr(api, "BASELINE_PATH", shipped)
    monkeypatch.setattr(api, "LEARNED_BASELINE_PATH", learned)
    assert api._baseline() == {"decode": 100.0, "load": 10.0}
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", {}, "trellis")
    job.stage_durations = {"decode": 42.0}
    api._update_baseline(job)
    assert shipped.read_text() == '{"seconds": {"decode": 100.0, "load": 10.0}}'
    assert api._baseline() == {"decode": 42.0, "load": 10.0}


def test_learned_baseline_lives_under_the_ignored_output_folder():
    assert api.LEARNED_BASELINE_PATH.parent == api.REPO / "output"


# --- Hunyuan3D-2.1 on NVIDIA: Tencent's own code, NVIDIA only ---------------------------
def test_hunyuan_cuda_runs_the_cuda_generator():
    spec = api.BACKENDS["hunyuan-cuda"]
    assert spec.wrapper == api.HUNYUAN_CUDA_WRAPPER and spec.wrapper.is_file()
    assert spec.interpreter == api.HUNYUAN_CUDA_PYTHON
    assert spec.requires_alpha is False  # the generator mattes with our own remover


def test_hunyuan_cuda_defaults_match_the_generator():
    import hunyuan_cuda_generate as gen

    for key, value in api.HUNYUAN_CUDA_DEFAULT_SETTINGS.items():
        assert gen.DEFAULTS[key] == value, key


@pytest.mark.parametrize("payload", [{"octree_resolution": 1024}, {"max_num_view": 12},
                                     {"paint_resolution": 1024}, {"steps": 0},
                                     {"seed": "x"}, "not a dict"])
def test_hunyuan_cuda_rejects_bad_settings(payload):
    with pytest.raises(ValueError):
        api._hunyuan_cuda_validate_settings(payload)


def test_hunyuan_cuda_args_are_ones_the_generator_accepts(tmp_path):
    import hunyuan_cuda_generate as gen

    settings = api._hunyuan_cuda_validate_settings({"octree_resolution": 512})
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", settings,
                  "hunyuan-cuda")
    args = gen.parse_args(api._hunyuan_cuda_build_args(job))
    assert args.octree_resolution == 512 and args.output == tmp_path / "out.glb"


def test_hunyuan_cuda_progress_moves_through_its_stages(tmp_path):
    """The generator's own progress lines, through the shared Hunyuan parser."""
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", {},
                  "hunyuan-cuda")
    for line in ("loaded shape pipeline in 12.0s",
                 "shape generated in 40.0s -> /x/shape.glb",
                 "mesh loaded; paint models ready in 30.0s",
                 "paint stage done in 90.0s -> /x/out.glb",
                 "DONE in 130.0s -> /x/out.glb"):
        api._hunyuan_parse_line(job, line)
    phases = [event["phase"] for event in job.events]
    assert phases == ["shape", "shape", "paint_setup", "paint_finish", "paint_finish"]
    assert job.events[-1]["overall_pct"] == 100


def test_hunyuan_cuda_is_not_ready_with_weights_missing(tmp_path, monkeypatch):
    """Upstream would fetch them unannounced on the first run; the button must not allow it."""
    for name in ("HUNYUAN_CUDA_MARKER", "HUNYUAN_CUDA_PYTHON"):
        path = tmp_path / name
        path.write_text("")
        monkeypatch.setattr(api, name, path)
    import backend_catalog

    monkeypatch.setattr(backend_catalog, "_dir_state", lambda path: (False, 0))
    status = api._hunyuan_cuda_readiness()
    assert status["build"]["present"] is True
    assert status["ready"] is False
    assert "--weights-only" in status["build"]["hint"]


def test_hunyuan_cuda_is_ready_when_built_and_fetched(tmp_path, monkeypatch):
    for name in ("HUNYUAN_CUDA_MARKER", "HUNYUAN_CUDA_PYTHON"):
        path = tmp_path / name
        path.write_text("")
        monkeypatch.setattr(api, name, path)
    import backend_catalog

    monkeypatch.setattr(backend_catalog, "_dir_state", lambda path: (True, 1))
    assert api._hunyuan_cuda_readiness()["ready"] is True


def test_hunyuan_cuda_is_not_ready_before_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "HUNYUAN_CUDA_MARKER", tmp_path / "absent")
    status = api._hunyuan_cuda_readiness()
    assert status["ready"] is False and "bootstrap_hunyuan_cuda.py" in status["build"]["hint"]


def test_progress_streams_tell_proxies_not_to_buffer():
    # Seen through RunPod's proxy: progress arrived in batches, minutes behind, because
    # proxies (nginx, Cloudflare, RunPod) hold event streams back unless told not to.
    sent = []

    class Fake:
        def send_response(self, code):
            sent.append(("status", code))

        def send_header(self, name, value):
            sent.append((name, value))

        def end_headers(self):
            sent.append(("end",))

    api.Handler._start_event_stream(Fake())
    assert ("Content-Type", "text/event-stream") in sent
    assert ("X-Accel-Buffering", "no") in sent and sent[-1] == ("end",)


def test_backends_say_whether_they_run_on_this_machine(monkeypatch):
    # The Generate dropdown offered the Mac-only Hunyuan-MLX routes on an NVIDIA pod.
    monkeypatch.setattr(api.backend_catalog, "host_platform", lambda: api.backend_catalog.NVIDIA)
    # An NVIDIA Linux pod: on Windows the CUDA Hunyuan route is ruled out by the OS as well.
    monkeypatch.setattr(api.backend_catalog._host, "os_family", lambda *a: "linux")
    here = {b["id"]: b["runs_here"] for b in api.backends_payload()["backends"]}
    assert here["hunyuan-cuda"] is True and here["hunyuan-mlx-xiong"] is False
    monkeypatch.setattr(api.backend_catalog, "host_platform", lambda: api.APPLE)
    monkeypatch.setattr(api.backend_catalog._host, "os_family", lambda *a: "macos")
    here = {b["id"]: b["runs_here"] for b in api.backends_payload()["backends"]}
    assert here["hunyuan-mlx-xiong"] is True and here["hunyuan-cuda"] is False


def test_sign_in_answers_with_status_or_a_plain_error(monkeypatch):
    monkeypatch.setattr(api.hf_api, "sign_in", lambda token: (
        {"signed_in": True, "user": "ada", "repos": []} if token == "good"
        else {"error": "Hugging Face refused that token."}))
    assert api.hf_sign_in_response({"token": "good"}) == (
        200, {"signed_in": True, "user": "ada", "repos": []})
    code, body = api.hf_sign_in_response({"token": "nope"})
    assert code == 422 and "error" in body
    assert api.hf_sign_in_response("not a dict")[0] == 400


def test_blender_install_is_refused_when_it_cannot_or_should_not_run():
    ok = {"blender_installable": True}
    assert api.blender_install_refusal(ok, waiting=None, setting_up=False) is None
    assert api.blender_install_refusal(ok, waiting="a picture is being made; wait for it to finish",
                                       setting_up=False) == (409, "a picture is being made; wait for it to finish")
    assert api.blender_install_refusal(ok, waiting=None, setting_up=True)[0] == 409
    code, message = api.blender_install_refusal(
        {"blender_installable": False}, waiting=None, setting_up=False)
    assert code == 409 and "blender.org" in message


def test_gltfpack_install_is_refused_when_it_cannot_or_should_not_run():
    ok = {"gltfpack_installable": True}
    assert api.gltfpack_install_refusal(ok, waiting=None, setting_up=False) is None
    assert api.gltfpack_install_refusal(ok, waiting="a picture is being made; wait for it to finish",
                                       setting_up=False) == (409, "a picture is being made; wait for it to finish")
    assert api.gltfpack_install_refusal(ok, waiting=None, setting_up=True)[0] == 409
    code, message = api.gltfpack_install_refusal(
        {"gltfpack_installable": False}, waiting=None, setting_up=False)
    assert code == 409 and "meshoptimizer/releases" in message


def test_blender_install_runs_the_bootstrap_with_yes():
    command = api.blender_install_command()
    assert command[-2].endswith("bootstrap_blender.py") and command[-1] == "--yes"


def test_a_setup_run_streams_its_progress_at_the_address_it_hands_out():
    # Found on a pod 2026-10-02: Install Blender (and the Mac Run setup button) hand out
    # /api/setup/run/<id>/events, but the route only matched four path parts, so the
    # page's progress feed was a 404 since the day it was written.
    import http.server
    import threading
    import urllib.request
    import uuid

    run_id = uuid.uuid4().hex
    run = api.SetupRun(run_id)
    run.emit({"phase": "setup", "message": "Downloading blender..."})
    run.status = "done"
    run.emit({"phase": "setup_done", "status": "done", "message": "exit 0"})
    api.SETUP_RUNS[run_id] = run
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), api.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/setup/run/{run_id}/events"
        # A live feed: read events until the last one, as the page's EventSource does,
        # rather than waiting for the connection to close.
        lines = []
        with urllib.request.urlopen(url, timeout=30) as response:
            assert response.status == 200
            for raw in response:
                lines.append(raw.decode())
                if '"setup_done"' in lines[-1]:
                    break
        body = "".join(lines)
        assert "Downloading blender" in body and '"setup_done"' in body
    finally:
        server.shutdown()
        server.server_close()
        api.SETUP_RUNS.pop(run_id, None)


def test_old_allow_rembg_setting_is_ignored_not_passed_on(tmp_path):
    """BRIA is never loaded; a stale client sending the old flag must not reach the wrapper."""
    settings = api.validate_settings({"allow_rembg": True})
    assert "allow_rembg" not in settings
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", settings, "trellis")
    assert "--allow-rembg" not in api._trellis_build_args(job)


def test_matted_upload_records_the_remover(tmp_path):
    settings = {**api.validate_settings({}), "matted_with": "birefnet-general-lite"}
    job = api.Job("0" * 32, tmp_path, tmp_path / "in.png", tmp_path / "out.glb", settings, "trellis")
    args = api._trellis_build_args(job)
    assert args[args.index("--matted-with") + 1] == "birefnet-general-lite"


def test_matte_upload_cuts_out_and_keeps_the_original(tmp_path, monkeypatch):
    from PIL import Image

    from image_to_3dlab import matte

    upload = tmp_path / "input.jpg"
    Image.new("RGB", (8, 8), "white").save(upload)
    monkeypatch.setattr(matte, "cut_out", lambda image: (Image.new("RGBA", image.size), "u2net"))
    cut, model = api.matte_upload(upload)
    assert (cut.name, model) == ("input.png", "u2net")
    assert Image.open(cut).mode == "RGBA"
    assert (tmp_path / "original.jpg").is_file()


# --- every engine gets a real cut-out ------------------------------------------------------
# Qwen-Image writes RGBA whose alpha is opaque noise, so an engine that trusts the alpha
# builds the backdrop as geometry: the Mac Hunyuan routes put a grey wall behind a knight
# (2026-10-12). Each route either has the server cut the picture (requires_alpha) or cuts
# it in its own code with our remover; this keeps a new route from slipping through.


@pytest.mark.parametrize("host", [api.APPLE, api.backend_catalog.NVIDIA,
                                  api.backend_catalog.AMD])
def test_every_route_gets_a_real_cut_out(host):
    specs = {**api.BACKENDS, "trellis": api.trellis_spec(host)}
    for backend_id, spec in specs.items():
        if spec.requires_alpha:
            continue
        cutter = api.SELF_CUTTING.get((backend_id, host)) or api.SELF_CUTTING.get((backend_id, None))
        assert cutter is not None, f"{backend_id} on {host}: nothing cuts its picture out"
        source = (api.REPO / cutter).read_text()
        assert "image_to_3dlab.matte" in source or "from image_to_3dlab import matte" in source, \
            f"{backend_id}: {cutter} does not use our remover"


def test_the_mac_hunyuan_routes_have_the_server_cut_the_picture():
    assert api.BACKENDS["hunyuan-mlx"].requires_alpha is True
    assert api.BACKENDS["hunyuan-mlx-xiong"].requires_alpha is True

def test_front_back_readiness_follows_the_multiview_manifest(tmp_path):
    models = tmp_path / "pixal3d-q8_0-v1"
    models.mkdir()
    (models / "pixal3d-models.json").write_text(json.dumps(
        {"files": [{"name": "a_mv.gguf", "required": True}, {"name": "b.gguf", "required": True}]}))
    (models / "a_mv.gguf").write_text("")
    ready, hint = api.pixal3d_front_back_ready(models)
    assert not ready and "b.gguf" in hint and "--multiview" in hint
    (models / "b.gguf").write_text("")
    assert api.pixal3d_front_back_ready(models) == (True, None)


def test_front_back_readiness_without_the_folder_says_how_to_get_it(tmp_path):
    ready, hint = api.pixal3d_front_back_ready(tmp_path / "missing")
    assert not ready and "5.9 GB" in hint


def test_front_back_is_ready_only_with_the_shape_weights_and_a_back_drawer():
    assert api.front_back_status(lambda: (True, None), lambda: True) == {
        "ready": True, "shape_ready": True, "hint": None}
    for weights, drawer in (((True, None), False), ((False, "x"), True), ((False, "x"), False)):
        status = api.front_back_status(lambda w=weights: w, lambda d=drawer: d)
        assert not status["ready"] and "Front + back" in status["hint"]
        # an uploaded back needs only the shape weights, not a picture engine to draw it
        assert status["shape_ready"] is weights[0]


def test_flux_alone_can_draw_backs_but_qwen_needs_its_vision_projector(monkeypatch):
    """Flux reads the front by itself; a Flux-only machine must not be told to fetch Qwen's projector."""
    installed = {"flux": False, "flux-light": False, "qwen": True}
    monkeypatch.setattr(api.image_api, "resolve_weights", lambda engine=None: (
        {} if installed[engine.id] else (_ for _ in ()).throw(api.image_api.MissingWeights(["x"], engine))))
    monkeypatch.setattr(api.image_api, "resolve_vision", lambda engine=None: None)
    assert api.back_drawer_ready() is False          # Qwen without its projector
    installed["flux"] = True
    assert api.back_drawer_ready() is True           # Flux needs nothing more


# --- One heavy job at a time (2026-10-19): every start waits for every other kind -----------
HEAVY = ("setup", "generate", "image", "finish", "props", "rebind", "animate")


@pytest.mark.parametrize("running", HEAVY)
@pytest.mark.parametrize("starting", HEAVY)
def test_every_heavy_job_waits_for_every_other_kind(monkeypatch, running, starting):
    """Before this, a picture (Qwen, the biggest memory user) started beside anything and
    nothing waited for it; generation ignored Finish; rebind and Animate ignored each other."""
    monkeypatch.setattr(api, "HEAVY_JOBS", {kind: (lambda k=kind: k == running) for kind in HEAVY})
    why = api.busy_reason(starting)
    if starting == running:
        assert why is None          # a second of the same kind is its own manager's refusal
    else:
        assert why is not None and why.endswith("wait for it to finish")


def test_nothing_running_means_nothing_waits(monkeypatch):
    monkeypatch.setattr(api, "HEAVY_JOBS", {kind: (lambda: False) for kind in HEAVY})
    assert all(api.busy_reason(kind) is None for kind in HEAVY)


def test_a_running_picture_is_seen(monkeypatch, tmp_path):
    manager = api.image_api.ImageJobManager(tmp_path)
    monkeypatch.setattr(api.image_api, "MANAGER", manager)
    assert api.HEAVY_JOBS["image"]() is False
    job = types.SimpleNamespace(status="running")
    manager.jobs["x"], manager.active = job, "x"
    assert api.HEAVY_JOBS["image"]() is True
    job.status = "done"
    assert api.HEAVY_JOBS["image"]() is False


def test_the_real_checks_run_against_the_real_managers():
    """Each check reads its own manager's fields; a wrong name would only show at a 409."""
    for kind, running in api.HEAVY_JOBS.items():
        assert running() in (True, False), kind
    assert set(api.HEAVY_JOBS) == set(api.BUSY_WORDS)


def test_a_running_rebind_is_seen_by_the_shared_check(tmp_path, monkeypatch):
    rig_jobs = api.RIG_JOBS.__class__(tmp_path)
    monkeypatch.setattr(api, "RIG_JOBS", rig_jobs)
    job = rig_jobs.create("asset.glb", b"glb", b"blend", _valid_rig_sidecar(b"glb", b"blend"))
    assert api.busy_reason("animate") == "a rig rebind is running; wait for it to finish"
    job.status = "done"
    assert api.busy_reason("animate") is None


# --- Add-on runs are heavy jobs too: they wait, are waited for, and end with the server ------
def _addon_run_in_progress(monkeypatch, process=None):
    """An add-on tool the studio is running right now."""
    manager = api.addons_api.AddonJobManager()
    job = api.addons_api.AddonJob("d" * 32, "vehicle-kit", "build", {}, "run")
    job.status = "running"
    job.process = process
    manager.jobs[job.id] = job
    manager.active = job.id
    monkeypatch.setattr(api.addons_api, "ADDON_JOBS", manager)
    return job


def test_every_other_heavy_job_waits_for_a_running_add_on(monkeypatch):
    # An add-on's Blender run was not on the list every other start checks, so it ran beside a
    # generation and the two fought over memory.
    job = _addon_run_in_progress(monkeypatch)
    assert api.busy_reason("generate") == "an add-on is running; wait for it to finish"
    job.status = "done"
    assert api.busy_reason("generate") is None


def test_an_add_on_run_waits_for_the_other_heavy_jobs(monkeypatch, tmp_path):
    import http.server
    import urllib.error
    import urllib.request

    monkeypatch.setattr(api.addons_api, "ADDONS_DIR", tmp_path / "addons")      # nothing is installed here
    monkeypatch.setattr(api.addons_api, "ADDON_JOBS", api.addons_api.AddonJobManager())
    generating = {"now": True}
    monkeypatch.setattr(api, "HEAVY_JOBS", {**{kind: (lambda: False) for kind in api.HEAVY_JOBS},
                                            "generate": lambda: generating["now"]})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), api.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def run_tool():
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/api/addons/vehicle-kit/run/build",
            data=json.dumps({"inputs": {}}).encode(),
            headers={"Content-Type": "application/json", "X-AssetFurnace-Request": "studio"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    try:
        assert run_tool() == (409, {"error": "a generation is running; wait for it to finish"})
        generating["now"] = False
        # Nothing is in the way now, so the request reaches the add-on itself: not installed here.
        assert run_tool() == (422, {"error": "vehicle-kit is not installed"})
    finally:
        server.shutdown()
        server.server_close()


def test_terminate_active_job_also_stops_a_running_add_on(monkeypatch):
    _addon_run_in_progress(monkeypatch, process=_FakeProcess(7373))
    killed = []
    monkeypatch.setattr(api, "_killpg_if_alive", killed.append)

    api._terminate_active_job()

    assert killed == [7373]


def test_a_backend_is_found_by_its_catalogue_id_too():
    # Issue #151: the studio sends the catalogue's id ("hunyuan_xiong"); the generator's own key
    # is "hunyuan-mlx-xiong", so generating answered "unknown backend 'hunyuan_xiong'".
    assert api.backend_spec("hunyuan_xiong") is api.BACKENDS["hunyuan-mlx-xiong"]
    assert api.backend_spec("hunyuan-mlx-xiong") is api.BACKENDS["hunyuan-mlx-xiong"]
    assert api.backend_spec("trellis") is api.BACKENDS["trellis"]
    assert api.backend_spec("no-such-engine") is None


def _job_for(backend_id, tmp_path, monkeypatch):
    """A job the real runner can run, with a fresh job list so `finish` can be checked."""
    jobs = api.JobManager()
    monkeypatch.setattr(api, "JOBS", jobs)
    monkeypatch.setattr(api, "_update_baseline", lambda job: None)
    job = api.Job("job1", tmp_path, tmp_path / "in.png", tmp_path / "out.glb", {}, backend_id)
    jobs.jobs[job.id] = job
    jobs.active = job.id
    return job, jobs


def test_a_job_sent_with_the_catalogue_id_runs(tmp_path, monkeypatch):
    # The studio sends "hunyuan_xiong"; the runner looked up BACKENDS["hunyuan_xiong"] directly,
    # so the job thread died with a KeyError before its process started.
    writer = tmp_path / "writer.py"
    writer.write_text("import sys; print('shape 1/1', flush=True); open(sys.argv[1], 'wb').write(b'glb')\n",
                      encoding="utf-8")
    parsed = []
    fake = dataclasses.replace(api.BACKENDS["hunyuan-mlx-xiong"], interpreter=Path(sys.executable),
                               wrapper=writer, build_args=lambda job: [str(job.output_path)],
                               parse_line=lambda job, line: parsed.append(line), finalize=None)
    monkeypatch.setitem(api.BACKENDS, "hunyuan-mlx-xiong", fake)
    job, jobs = _job_for("hunyuan_xiong", tmp_path, monkeypatch)

    api._run_job(job)

    assert job.status == "done", list(job.log_lines)
    assert job.events[-1]["phase"] == "done"
    assert "shape 1/1" in parsed    # the output reader found the backend too
    assert jobs.active is None


def test_a_job_whose_engine_is_unknown_fails_instead_of_running_forever(tmp_path, monkeypatch):
    # A lookup outside the runner's try left the job "running" and never finished, so the
    # studio showed "Working..." for good and Cancel could not stop it.
    job, jobs = _job_for("no-such-engine", tmp_path, monkeypatch)

    api._run_job(job)

    assert job.status == "error"
    assert job.events[-1]["phase"] == "error"
    assert "no-such-engine" in job.events[-1]["message"]
    assert jobs.active is None


# More output than a pipe holds (about 64 KB): a generator nobody is reading stops at a print.
CHATTY_GENERATOR = ("import sys\n"
                    "for _ in range(4000): print('x' * 80, flush=True)\n"
                    "open(sys.argv[1], 'wb').write(b'glb')\n")


def _chatty_job(tmp_path, monkeypatch, parse_line):
    writer = tmp_path / "writer.py"
    writer.write_text(CHATTY_GENERATOR, encoding="utf-8")
    fake = dataclasses.replace(api.BACKENDS["hunyuan-mlx-xiong"], interpreter=Path(sys.executable),
                               wrapper=writer, build_args=lambda job: [str(job.output_path)],
                               parse_line=parse_line, finalize=None)
    monkeypatch.setitem(api.BACKENDS, "hunyuan-mlx-xiong", fake)
    return _job_for("hunyuan_xiong", tmp_path, monkeypatch)


def _run_job_or_fail(job, seconds=30):
    """The real runner, on a thread: a job that never ends fails this test instead of hanging the suite."""
    runner = threading.Thread(target=api._run_job, args=(job,), daemon=True)
    runner.start()
    runner.join(seconds)
    if runner.is_alive():
        if job.process is not None:
            job.process.kill()      # the generator is stuck at a print; do not leave it behind
        runner.join(10)
        pytest.fail("the job never ended: nobody was reading the generator's output")


def test_a_progress_parser_that_fails_does_not_hang_the_generation(tmp_path, monkeypatch):
    # The reader thread died on the first line, the pipe filled, the generator stopped at its
    # next print and the job stayed "running" for good, with Cancel the only way out.
    def broken(job, line):
        raise ValueError("a line this parser did not expect")
    job, jobs = _chatty_job(tmp_path, monkeypatch, broken)
    job.debug = True        # a debug run keeps run.log, where the reader says what went wrong

    _run_job_or_fail(job)

    assert job.status == "done", list(job.log_lines)
    assert jobs.active is None
    log = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert log.count("a line this parser did not expect") == 1     # said once, not 4000 times


def test_a_log_that_cannot_be_written_does_not_cost_the_generation(tmp_path, monkeypatch):
    # A full disk, or a locked run.log: the model is still made, so the run still ends as done.
    (tmp_path / "run.log").mkdir()      # opening it to append now fails, as a full disk would
    job, jobs = _chatty_job(tmp_path, monkeypatch, lambda job, line: None)

    _run_job_or_fail(job)

    assert job.status == "done", list(job.log_lines)
    assert jobs.active is None


@pytest.mark.posix
@pytest.mark.parametrize("failing_start", [1, 2], ids=["reader", "memory monitor"])
def test_a_generation_that_fails_after_its_process_started_stops_that_process(
        tmp_path, monkeypatch, failing_start):
    # A thread that could not start ended the job as an error and freed its place, but the
    # generator it had already launched kept running: unread, with its pid note gone, so
    # nothing would ever find it and the next generation fought it for GPU memory.
    starts = []

    class FailsOnStart(threading.Thread):
        def start(self):
            starts.append(self.name)
            if len(starts) == failing_start:
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(api, "threading", types.SimpleNamespace(
        **{**vars(threading), "Thread": FailsOnStart}))
    sleeper = dataclasses.replace(
        api.BACKENDS["hunyuan-mlx-xiong"], interpreter=Path(sys.executable), wrapper="-c",
        build_args=lambda job: ["import time; time.sleep(30)"],
        parse_line=lambda job, line: None, finalize=None)
    monkeypatch.setitem(api.BACKENDS, "hunyuan-mlx-xiong", sleeper)
    job, jobs = _job_for("hunyuan_xiong", tmp_path, monkeypatch)
    try:
        api._run_job(job)

        assert job.status == "error"
        assert jobs.active is None
        assert not api._pid_file_path(tmp_path).exists()
        try:
            job.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        assert job.process.poll() is not None, "the generator is still running"
    finally:
        if job.process is not None:
            if job.process.poll() is None:
                try:
                    os.killpg(job.process.pid, 9)
                except OSError:
                    job.process.kill()
            job.process.wait(timeout=10)



def test_front_back_says_to_install_a_picture_engine_when_only_that_is_missing():
    status = api.front_back_status(lambda: (True, None), lambda: False)
    assert status["shape_ready"] and "FLUX.2 klein" in status["hint"]



def _brush_form(picture, mask=True, instruction="a red satchel"):
    import io as _io

    from PIL import Image
    form = {"picture": {"value": picture}, "instruction": {"value": instruction}}
    if mask:
        buffer = _io.BytesIO()
        Image.new("L", (8, 8), 255).save(buffer, "PNG")
        form["mask"] = {"filename": "mask.png", "data": buffer.getvalue()}
    return form


def test_a_brush_request_takes_a_back_or_a_front_no_model_was_made_from(tmp_path):
    folder = tmp_path / "images" / "orc"
    folder.mkdir(parents=True)
    (folder / "orc.png").write_bytes(b"front")
    (folder / "orc__back.png").write_bytes(b"back")
    (folder / "notes.png").write_bytes(b"not an asset's picture")
    picture, stroke, words, seed, keep = api.brush_request(_brush_form("images/orc/orc__back.png"), tmp_path)
    assert picture.name == "orc__back.png" and stroke.size == (8, 8) and words == "a red satchel" and seed == 42
    assert keep is True                                            # a back keeps the one it replaces
    picture, *_, keep = api.brush_request(_brush_form("images/orc/orc.png"), tmp_path)
    assert picture.name == "orc.png" and keep is False             # a front: the fixed one is the picture
    with pytest.raises(ValueError, match="front or back picture"):
        api.brush_request(_brush_form("images/orc/notes.png"), tmp_path)
    gen = "orc__pixal3d__20261027-120000"
    (tmp_path / "commercial_conditional" / gen).mkdir(parents=True)
    (tmp_path / "commercial_conditional" / gen / f"{gen}.glb").write_bytes(b"MODEL")
    with pytest.raises(ValueError, match="3D model was already made"):
        api.brush_request(_brush_form("images/orc/orc.png"), tmp_path)
    with pytest.raises(ValueError, match="not a picture in output"):
        api.brush_request(_brush_form("../../etc/passwd"), tmp_path)
    with pytest.raises(ValueError, match="paint over"):
        api.brush_request(_brush_form("images/orc/orc__back.png", mask=False), tmp_path)
    with pytest.raises(ValueError, match="say what goes"):
        api.brush_request(_brush_form("images/orc/orc__back.png", instruction=" "), tmp_path)


# --- Kept versions of a back: use one again, or delete one (2026-10-30) ------------------------

def _back_with_versions(tmp_path):
    folder = tmp_path / "images" / "orc"
    folder.mkdir(parents=True)
    (folder / "orc.png").write_bytes(b"front")
    for name, words in (("orc__back", "now"), ("orc__back_prev_20261030-200000", "first"),
                        ("orc__back_prev_20261030-210000", "second")):
        (folder / f"{name}.png").write_bytes(words.encode())
        (folder / f"{name}.provenance.json").write_text(json.dumps({"brush": {"instruction": words}}))
    (folder / "orc__back_brush_mask.png").write_bytes(b"not a version")
    return folder


def test_a_backs_kept_versions_are_listed_newest_first_with_how_they_were_made(tmp_path):
    _back_with_versions(tmp_path)
    got = api.back_versions_payload("images/orc/orc__back.png", tmp_path)
    assert got["current"] == {"file": "images/orc/orc__back.png", "note": "Brushed: now"}
    assert [v["file"] for v in got["versions"]] == ["images/orc/orc__back_prev_20261030-210000.png",
                                                    "images/orc/orc__back_prev_20261030-200000.png"]
    with pytest.raises(ValueError, match="back pictures"):
        api.back_versions_payload("images/orc/orc.png", tmp_path)


def test_using_a_kept_back_keeps_the_one_it_replaces_each_with_its_own_record(tmp_path):
    folder = _back_with_versions(tmp_path)
    body = {"back": "images/orc/orc__back.png", "version": "images/orc/orc__back_prev_20261030-200000.png"}
    got = api.change_back_version("use", body, tmp_path)
    assert (folder / "orc__back.png").read_bytes() == b"first"
    assert "first" in (folder / "orc__back.provenance.json").read_text()
    assert got["current"]["note"] == "Brushed: first"
    replaced = [v for v in got["versions"] if v["note"] == "Brushed: now"]
    assert len(replaced) == 1 and (tmp_path / replaced[0]["file"]).read_bytes() == b"now"
    assert len(got["versions"]) == 2                                   # nothing lost, nothing doubled


def test_using_kept_backs_twice_in_one_second_overwrites_nothing(tmp_path):
    _back_with_versions(tmp_path)
    for note in ("Brushed: first", "Brushed: second"):
        listed = api.back_versions_payload("images/orc/orc__back.png", tmp_path)["versions"]
        pick = next(v["file"] for v in listed if v["note"] == note)
        api.change_back_version("use", {"back": "images/orc/orc__back.png", "version": pick}, tmp_path)
    got = api.back_versions_payload("images/orc/orc__back.png", tmp_path)
    notes = sorted([got["current"]["note"]] + [v["note"] for v in got["versions"]])
    assert notes == ["Brushed: first", "Brushed: now", "Brushed: second"]


def test_deleting_a_kept_back_removes_it_and_its_record_only(tmp_path):
    folder = _back_with_versions(tmp_path)
    body = {"back": "images/orc/orc__back.png", "version": "images/orc/orc__back_prev_20261030-200000.png"}
    got = api.change_back_version("delete", body, tmp_path)
    assert not (folder / "orc__back_prev_20261030-200000.png").exists()
    assert not (folder / "orc__back_prev_20261030-200000.provenance.json").exists()
    assert [v["note"] for v in got["versions"]] == ["Brushed: second"]
    assert (folder / "orc__back.png").read_bytes() == b"now"


@pytest.mark.parametrize("version", ["images/orc/orc__back.png", "images/orc/orc.png",
                                     "images/orc/orc__back_brush_mask.png", "../../etc/passwd"])
def test_only_a_kept_version_can_be_used_or_deleted(tmp_path, version):
    """The back in use, the front, a working file or anything outside output/ is refused."""
    folder = _back_with_versions(tmp_path)
    before = sorted(p.name for p in folder.iterdir())
    for action in ("use", "delete"):
        with pytest.raises(ValueError):
            api.change_back_version(action, {"back": "images/orc/orc__back.png", "version": version}, tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == before


@pytest.mark.parametrize("length, ok", [(-1, False), (0, False), (1, True), (100, True), (101, False)])
def test_an_upload_length_must_be_something_and_under_the_limit(length, ok):
    """A negative Content-Length made read() take everything (security review 2026-10-31)."""
    assert api.upload_length_ok(length, 100) is ok


def test_a_use_that_fails_halfway_puts_the_back_back(tmp_path, monkeypatch):
    """A half swap left no back in use (security review 2026-10-31)."""
    folder = _back_with_versions(tmp_path)
    before = sorted(p.name for p in folder.iterdir())
    real = Path.rename

    def flaky(self, target):
        if self.name == "orc__back_prev_20261030-200000.png":   # the second move: the old version in
            raise OSError("disk went away")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    body = {"back": "images/orc/orc__back.png", "version": "images/orc/orc__back_prev_20261030-200000.png"}
    with pytest.raises(OSError):
        api.change_back_version("use", body, tmp_path)
    monkeypatch.setattr(Path, "rename", real)
    assert sorted(p.name for p in folder.iterdir()) == before
    assert (folder / "orc__back.png").read_bytes() == b"now"


def test_back_version_changes_take_one_lock(tmp_path):
    """A "use" and a "delete" that cross must not both pass their checks first."""
    _back_with_versions(tmp_path)
    body = {"back": "images/orc/orc__back.png", "version": "images/orc/orc__back_prev_20261030-200000.png"}
    assert api.BACK_VERSIONS_LOCK.acquire(blocking=False)
    try:
        import threading
        t = threading.Thread(target=api.change_back_version, args=("delete", body, tmp_path))
        t.start()
        t.join(0.3)
        assert t.is_alive()                                                   # waiting its turn
        assert (tmp_path / body["version"]).exists()
    finally:
        api.BACK_VERSIONS_LOCK.release()
    t.join(2)
    assert not (tmp_path / body["version"]).exists()


def test_the_rig_upload_reads_the_bone_names_choice_and_refuses_an_unknown_one():
    source = MODULE_PATH.read_text(encoding="utf-8")
    rig = source[source.index("def _create_animate_rig"):source.index("def _create_animate_play")]
    assert "bone_names_choice(form)" in rig and "bone_names=" in rig
    assert "except ValueError" in rig


def _deaf_job(tmp_path, monkeypatch):
    """A job whose generator is a real child that ignores SIGTERM, with its pid note failing."""
    from deaf_worker import failing_pid_note, use_deaf_popen

    fake = dataclasses.replace(api.BACKENDS["hunyuan-mlx-xiong"], interpreter=Path(sys.executable),
                               wrapper=tmp_path / "unused.py", build_args=lambda job: [],
                               parse_line=lambda job, line: None, finalize=None)
    monkeypatch.setitem(api.BACKENDS, "hunyuan-mlx-xiong", fake)
    job, jobs = _job_for("hunyuan-mlx-xiong", tmp_path, monkeypatch)
    use_deaf_popen(api, monkeypatch, tmp_path)
    failing_pid_note(monkeypatch)
    return job, jobs


@pytest.mark.posix
def test_a_failed_generation_is_not_over_until_its_generator_has_been_stopped(tmp_path, monkeypatch):
    # The job was marked "error" first and only then stopped its generator (up to 5 s), so the
    # heavy-job gate was open and a new generation could start beside a generator still holding the GPU.
    from deaf_worker import (
        assert_still_running_when_stop_began,
        kill_and_reap,
        watch_status_at_stop,
    )

    job, jobs = _deaf_job(tmp_path, monkeypatch)
    seen = watch_status_at_stop(api, monkeypatch, lambda: job.status)
    try:
        api._run_job(job)

        assert_still_running_when_stop_began(seen)
        assert job.status == "error"
        assert jobs.active is None
        assert job.process.poll() is not None
    finally:
        kill_and_reap(job.process)


@pytest.mark.posix
def test_a_generator_is_stopped_and_the_slot_freed_when_its_pid_note_cannot_be_removed(
        tmp_path, monkeypatch):
    # A pid note that could not be removed (PermissionError, not "not found") raised out of the
    # finally before the slot was freed: the error escaped the runner's thread, the job stayed
    # the active one, and the next generation was refused for good.
    from deaf_worker import kill_and_reap, unremovable_pid_note, watch_slot

    job, jobs = _deaf_job(tmp_path, monkeypatch)
    seen = watch_slot(jobs, job)
    unremovable_pid_note(monkeypatch)
    try:
        api._run_job(job)

        assert job.status == "error"
        assert jobs.active is None
        assert seen["alive_when_freed"] is False, "the slot was freed with the generator still running"
        assert job.process.poll() is not None
    finally:
        kill_and_reap(job.process)


@pytest.mark.posix
def test_a_generation_whose_generator_cannot_be_stopped_says_so_in_its_log(tmp_path, monkeypatch):
    # Before: the warning that stopping the generator failed was thrown away, so the log said
    # nothing while a generator could still be holding the GPU. Every other runner logs it.
    from deaf_worker import kill_and_reap

    job, _jobs = _deaf_job(tmp_path, monkeypatch)
    monkeypatch.setattr(api.processes, "stop_and_reap", lambda proc, **_more: "the generator would not stop")
    try:
        api._run_job(job)

        assert job.status == "error"
        assert "cleanup warning: the generator would not stop" in list(job.log_lines)
    finally:
        kill_and_reap(job.process)


def test_shape_only_and_paint_from_args_and_path_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    shape_bin = tmp_path / "run" / "hero.shape.bin"
    shape_pt = tmp_path / "run" / "hero_shape.pt"
    shape_bin.parent.mkdir(parents=True)
    shape_bin.write_bytes(b"bin")
    shape_pt.write_bytes(b"pt")

    px_shape = api._pixal3d_validate_settings({"shape_only": True})
    assert px_shape["shape_only"] is True
    px_job = api.Job("0" * 32, tmp_path, tmp_path / "a.png", tmp_path / "out.glb", px_shape, "pixal3d")
    assert "--shape-only" in api._pixal3d_build_args(px_job)

    px_paint = api._pixal3d_validate_settings({"paint_from": "run/hero.shape.bin"})
    px_paint_job = api.Job("1" * 32, tmp_path, tmp_path / "a.png", tmp_path / "out.glb", px_paint, "pixal3d")
    assert "--reuse-shape" in api._pixal3d_build_args(px_paint_job)

    tr_paint = api.validate_settings({"paint_from": "run/hero_shape.pt"})
    tr_job = api.Job("2" * 32, tmp_path, tmp_path / "a.png", tmp_path / "out.glb", tr_paint, "trellis")
    assert "--paint-from" in api._trellis_build_args(tr_job)
    assert "--paint-from" in api._trellis_cuda_build_args(tr_job)

    with pytest.raises(ValueError, match="cannot both"):
        api._pixal3d_validate_settings({"shape_only": True, "paint_from": "run/hero.shape.bin"})
    with pytest.raises(ValueError, match="inside output"):
        api._pixal3d_validate_settings({"paint_from": "../etc/passwd.bin"})
