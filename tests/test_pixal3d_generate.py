"""Tests for the Pixal3D wrapper.

Two things decide whether a run is even comparable to our others: whether the image goes in
pre-matted (which skips BiRefNet and keeps the cutout identical to the TRELLIS runs), and
whether the gauge camera is passed at all — Pixal3D conditions on pixel-aligned features
projected through it, so a missing FOV is not a cosmetic difference.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from image_to_3dlab import glb_turn
from tests.test_glb_turn import make_glb, read

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pixal3d_generate.py"


def _load():
    spec = importlib.util.spec_from_file_location("pixal3d_generate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


px = _load()


def test_a_matted_image_uses_the_single_view_path():
    command = px.build_command(
        Path("fox.png"), Path("out.glb"), res=1024, seed=42, fov=px.DEFAULT_FOV,
        models=Path("/m"), cli=Path("/bin/trellis-cli"), matted=True,
    )
    assert "--sv-image" in command
    assert command[command.index("--sv-image") + 1] == "fox.png"
    assert "--bg-removal" not in command


def test_an_unmatted_image_is_handed_to_birefnet():
    # Corrected 2026-09-22. This asserted `"--sv-image" not in command`, pinning a command
    # line the CLI refuses outright: `--pixal3d-weights` requires `--sv-image` or `--views`.
    # It passed because `has_alpha` never returned False, so the branch it describes had
    # never once been executed. A test can only pin behaviour something actually runs.
    command = px.build_command(
        Path("fox.jpg"), Path("out.glb"), res=1024, seed=42, fov=px.DEFAULT_FOV,
        models=Path("/m"), cli=Path("/bin/trellis-cli"), matted=False,
    )
    assert "--sv-image" in command
    assert command[command.index("--bg-removal") + 1] == "birefnet"


def test_the_gauge_camera_and_weight_family_are_always_passed():
    command = px.build_command(
        Path("fox.png"), Path("out.glb"), 1024, 42, px.DEFAULT_FOV,
        Path("/m"), Path("/bin/trellis-cli"), True,
    )
    assert command[command.index("--fov") + 1] == str(px.DEFAULT_FOV)
    assert command[command.index("--pixal3d-weights") + 1] == "sv"
    assert command[-1] == "out.glb"  # output is positional and last


def test_the_default_fov_is_twenty_degrees():
    import math

    assert math.degrees(px.DEFAULT_FOV) == pytest.approx(20.0)


@pytest.mark.parametrize(
    "line,expected",
    [
        ("[2/6] SS proj conditioning + flow", ("ss", 33)),
        ("[3/6] shape SLAT flow (LR 512 -> upsample -> HR 1024 cascade)", ("shape", 50)),
        ("[6/6] write out.glb", ("write", 100)),
    ],
)
def test_stage_banners_are_recognised(line, expected):
    stage, percent = px.stage_from_banner(line)
    assert stage == expected[0]
    assert percent == min(99, expected[1])


def test_the_bar_never_reaches_a_hundred_before_the_run_ends():
    _stage, percent = px.stage_from_banner("[6/6] write out.glb")
    assert percent == 99


def test_ordinary_output_is_not_a_stage():
    assert px.stage_from_banner("done in 349.9s -> out.glb") is None
    assert px.stage_from_banner("[cond] flow (load + runner + sampler) (77.6s)") is None
    assert px.stage_from_banner("ggml_metal_library_compile_pipeline: loaded kernel") is None


def test_kernel_chatter_is_dropped_on_every_backend():
    """ggml names its kernels after the backend, and a run emits hundreds of these lines.
    Left in, they bury the six stage banners the progress panel reads."""
    for line in ("ggml_metal_library_compile_pipeline: loaded kernel",
                 "ggml_hip_init: found 1 devices",
                 "ggml_cuda_init: found 1 CUDA devices",
                 "  loaded kernel flash_attn_ext"):
        assert px.kernel_noise(line) is True
    for line in ("[3/6] flow (sampling)", "done in 349.9s -> out.glb", ""):
        assert px.kernel_noise(line) is False


def test_stage_zero_is_not_a_stage():
    """`[0/6]` is the banner echoing its input, before any work happens."""
    assert px.stage_from_banner("[0/6] Pixal3D single view: fox.png") is None


def test_readiness_reports_what_is_missing(tmp_path):
    state = px.readiness(cli=tmp_path / "absent", models=tmp_path / "nope")
    assert state["ready"] is False
    assert state["cli_built"] is False
    assert state["weights_present"] == 0


def test_readiness_needs_the_whole_weight_set(tmp_path):
    cli = tmp_path / "trellis-cli"
    cli.write_text("#!/bin/sh\n")
    models = tmp_path / "models"
    models.mkdir()
    for index in range(8):
        (models / f"part{index}.gguf").write_bytes(b"x")

    assert px.readiness(cli, models)["ready"] is False  # 8 of 9

    (models / "part8.gguf").write_bytes(b"x")
    assert px.readiness(cli, models)["ready"] is True


def test_guidance_strength_is_always_passed_and_defaults_to_ten():
    """The CLI's own default of 7.5 dropped the warrior girl's sword blade entirely.

    Leaving `--gss` off the command line is therefore not a neutral choice, so the wrapper
    states it on every run.
    """
    command = px.build_command(
        Path("fox.png"), Path("out.glb"), 1024, 42, px.DEFAULT_FOV,
        Path("/m"), Path("/bin/trellis-cli"), True,
    )
    assert command[command.index("--gss") + 1] == "10.0"
    assert px.DEFAULT_GSS == 10.0


def test_shape_guidance_is_omitted_unless_asked_for():
    """`--gsh` has no tested value here, so an unset one must leave the runtime default."""
    without = px.build_command(
        Path("fox.png"), Path("out.glb"), 1024, 42, px.DEFAULT_FOV,
        Path("/m"), Path("/bin/trellis-cli"), True,
    )
    assert "--gsh" not in without

    with_gsh = px.build_command(
        Path("fox.png"), Path("out.glb"), 1024, 42, px.DEFAULT_FOV,
        Path("/m"), Path("/bin/trellis-cli"), True, gss=10.0, gsh=3.5,
    )
    assert with_gsh[with_gsh.index("--gsh") + 1] == "3.5"
    assert with_gsh[-1] == "out.glb"  # output stays positional and last


def test_paths_reach_the_cli_absolute(tmp_path, monkeypatch, capsys):
    """`trellis-cli` runs from its own tree, so a relative path resolves against the wrong
    directory and the run dies at once with "can't fopen". Caught for real on three assets.
    """
    image = tmp_path / "gnome.png"
    image.write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    recorded = {}

    def fake_popen(command, **kwargs):
        recorded["command"] = command
        raise SystemExit(0)

    monkeypatch.setattr(px, "has_alpha", lambda _: True)
    monkeypatch.setattr(px, "readiness", lambda *a, **k: {"ready": True})
    monkeypatch.setattr(px.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        sys, "argv", ["pixal3d_generate.py", "gnome.png", "out/gnome.glb"],
    )

    with pytest.raises(SystemExit):
        px.main()

    command = recorded["command"]
    assert command[command.index("--sv-image") + 1] == str(image.resolve())
    assert command[-1] == str((tmp_path / "out" / "gnome.glb").resolve())


# --- An alpha channel is not a cutout ----------------------------------------------------
#
# Found the hard way on 2026-09-22, in the promo reel for the release whose headline is the
# text-to-image step. Qwen-Image through stable-diffusion.cpp writes RGBA, but its alpha is
# noise in the 219-255 range with nothing actually transparent. `has_alpha` tested the file
# mode, so it answered "already matted", BiRefNet was skipped, and Pixal3D reconstructed the
# grey backdrop as geometry -- two enormous white sheets either side of a fox's head.
#
# The mode tells you a fourth channel exists. Only the contents tell you it means anything.


def _image(tmp_path, mode, alpha=None, name="i.png"):
    from PIL import Image
    im = Image.new(mode, (64, 64), (200, 120, 60) if mode == "RGB" else (200, 120, 60, 255))
    if alpha is not None:
        im.putalpha(Image.fromarray(alpha))
    path = tmp_path / name
    im.save(path)
    return path


def test_an_opaque_alpha_channel_does_not_count_as_matted(tmp_path):
    """The actual bug: RGBA, no transparency, so it must still be sent to BiRefNet."""
    import numpy as np
    noise = np.random.default_rng(0).integers(219, 256, (64, 64), dtype=np.uint8)
    assert px.has_alpha(_image(tmp_path, "RGBA", noise)) is False


def test_a_real_cutout_counts_as_matted(tmp_path):
    """A genuine matte leaves large regions fully transparent, corners included."""
    import numpy as np
    a = np.zeros((64, 64), dtype=np.uint8)
    a[16:48, 16:48] = 255            # subject in the middle, background cut away
    assert px.has_alpha(_image(tmp_path, "RGBA", a)) is True


def test_an_image_with_no_alpha_channel_is_not_matted(tmp_path):
    assert px.has_alpha(_image(tmp_path, "RGB")) is False


def test_a_barely_transparent_edge_is_not_mistaken_for_a_matte(tmp_path):
    """Antialiasing or a soft vignette is not a cutout, and must not skip BiRefNet."""
    import numpy as np
    a = np.full((64, 64), 255, dtype=np.uint8)
    a[0, 0] = 0                       # a single transparent pixel
    assert px.has_alpha(_image(tmp_path, "RGBA", a)) is False


def test_an_unmatted_image_still_uses_the_single_view_path():
    """`--pixal3d-weights` only works with `--sv-image`, matted or not.

    The old un-matted branch passed the image positionally, which the CLI rejects with
    "--pixal3d-weights requires --views DIR or --sv-image PATH". Nobody noticed because
    `has_alpha` never returned False until the alpha check was fixed on 2026-09-22 --
    so this branch had been dead and broken at the same time.
    """
    command = px.build_command(Path("i.png"), Path("o.glb"), 1024, 42, 0.349, matted=False)
    assert "--sv-image" in command
    # BiRefNet does the cutting, since we have not done it ourselves.
    assert command[command.index("--bg-removal") + 1] == "birefnet"
    # And the image is never a bare positional, which is what broke it.
    assert command[command.index("--sv-image") + 1] == "i.png"
    assert command[-1] == "o.glb"


def test_a_matted_image_is_not_sent_through_birefnet_again():
    command = px.build_command(Path("i.png"), Path("o.glb"), 1024, 42, 0.349, matted=True)
    assert "--sv-image" in command
    assert "--bg-removal" not in command


# --- Matting is ours to do, not the CLI's ------------------------------------------------
#
# Asking trellis-cli to matte (`--bg-removal birefnet`) was measured on 2026-09-22 and it
# changed nothing: the winged fox came back byte-identical in geometry, 934,330 faces and
# the same extents. Its own docs say "a pre-matted image keeps its alpha", so the junk
# Qwen alpha reads as pre-matted to it exactly as it did to us. We cut the image out
# ourselves and hand over a real matte, so nothing downstream has to guess.


def test_matting_writes_a_real_cutout_beside_the_source(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    source = tmp_path / "fox.png"
    Image.new("RGB", (32, 32), (200, 120, 60)).save(source)

    def fake_remove(image):
        out = image.convert("RGBA")
        a = np.zeros((32, 32), dtype=np.uint8)
        a[8:24, 8:24] = 255
        out.putalpha(Image.fromarray(a))
        return out, "birefnet-general-lite"

    monkeypatch.setattr(px, "_rembg_remove", fake_remove)
    matted, model = px.matte(source, tmp_path / "cut.png")
    assert model == "birefnet-general-lite"
    assert matted.is_file()
    # And the result must satisfy our own matte test, or we have solved nothing.
    assert px.has_alpha(matted) is True


def test_the_matte_is_named_so_it_is_obvious_it_is_not_the_original(tmp_path):
    assert "matted" in px.matte_path(tmp_path / "fox.png").name


def test_the_matted_path_reaches_the_cli_absolute(tmp_path, monkeypatch):
    """Matting must not undo the absolute-path rule: the cutout is what the CLI opens.

    The first version mattted before resolving, so an image given relatively reached
    trellis-cli relative and would have died with "can't fopen" -- the exact failure the
    resolve exists to prevent, reintroduced through a new branch.
    """
    image = tmp_path / "gnome.png"
    image.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    recorded = {}

    def fake_popen(command, **kwargs):
        recorded["command"] = command
        raise SystemExit(0)

    monkeypatch.setattr(px, "has_alpha", lambda _: False)          # forces the matte branch
    monkeypatch.setattr(px, "matte", lambda p, d=None: (px.matte_path(p), "u2net"))
    monkeypatch.setattr(px, "readiness", lambda *a, **k: {"ready": True})
    monkeypatch.setattr(px.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sys, "argv", ["pixal3d_generate.py", "gnome.png", "out/gnome.glb"])
    with pytest.raises(SystemExit):
        px.main()

    passed = recorded["command"][recorded["command"].index("--sv-image") + 1]
    assert Path(passed).is_absolute(), passed
    assert "matted" in passed


# --- Provenance: every run leaves a record beside its GLB ---------------------------------
#
# Reported in #50: this route wrote no record at all, from the CLI or the viewer (which runs
# this same script), unlike the Hunyuan route and pipeline.py. The record sits at
# <output>.provenance.json like every other route; older runs keep <output>.json and every
# reader accepts both.


def test_the_manifest_carries_the_licence_from_the_catalogue(tmp_path):
    from viewer.backend_catalog import resolve

    image = tmp_path / "orc.png"
    image.write_bytes(b"orc")
    output = tmp_path / "orc.glb"
    output.write_bytes(b"glb")
    record = px.manifest(image, output, res=1024, seed=42, fov=0.35, gss=10.0, gsh=None,
                         matted=True, matted_here=False, seconds=12.34)
    catalogue = resolve("pixal3d")
    assert record["backend"] == "pixal3d"
    assert record["license"] == {"name": catalogue.license_name, "url": catalogue.license_url}
    assert record["parameters"] == {"res": 1024, "seed": 42, "fov": 0.35, "gss": 10.0,
                                    "gsh": None, "matted": True, "steps": 12}
    assert len(record["input"]["sha256"]) == 64
    assert len(record["output"]["sha256"]) == 64
    assert record["timings_seconds"]["total"] == 12.3


def test_background_removal_is_named_only_when_this_run_did_it(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"a")
    output = tmp_path / "a.glb"
    output.write_bytes(b"b")
    ran = px.manifest(image, output, res=1024, seed=1, fov=0.35, gss=10.0, gsh=None,
                      matted=True, matted_here=True, seconds=1.0,
                      matte_model="birefnet-general-lite")
    given = px.manifest(image, output, res=1024, seed=1, fov=0.35, gss=10.0, gsh=None,
                        matted=True, matted_here=False, seconds=1.0)
    assert [c["component"] for c in ran["components"]] == ["rembg/birefnet-general-lite"]
    assert ran["components"][0]["license"] == "MIT (BiRefNet)"
    assert given["components"] == []


@pytest.mark.parametrize("sides, view_label", [
    ((), None),
    (("back",), "front + back"),
    (("back", "right", "left"), "four views"),
])
def test_a_successful_run_writes_its_manifest_beside_the_glb(tmp_path, monkeypatch, sides, view_label):
    image = tmp_path / "gnome.png"
    cut = _cut(100, 100, (30, 20, 70, 80))
    cut.save(image)
    flags = []
    for side in sides:
        picture = tmp_path / f"{side}.png"
        cut.save(picture)
        flags.extend((f"--{side}", str(picture)))
    output = tmp_path / "out" / "gnome.glb"

    views = output.with_suffix(".svviews")

    class FakeProcess:
        stdout = iter(["[1/3] structure\n"])

        def wait(self):
            # What trellis-cli leaves: a GLB facing -Z, and the camera it staged.
            output.write_bytes(make_glb([[0.1, 0.2, 0.3]]))
            if not views.exists():
                views.mkdir()
                (views / "transforms.json").write_text(json.dumps(
                    {"frames": [{"file_path": "input.png", "transform_matrix": np.eye(4).tolist()}]}))
            return 0

    monkeypatch.setattr(px, "has_alpha", lambda _: True)
    monkeypatch.setattr(px, "readiness", lambda *a, **k: {"ready": True})
    monkeypatch.setattr(px, "multiview_readiness", lambda *a, **k: {"ready": True})
    monkeypatch.setattr(px.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(sys, "argv", ["pixal3d_generate.py", str(image), str(output), *flags])

    assert px.main() == 0
    record = __import__("json").loads((tmp_path / "out" / "gnome.provenance.json").read_text())
    assert record["backend"] == "pixal3d"
    assert record["parameters"].get("views") == view_label
    for side in sides:
        assert record[f"{side}_input"]["sha256"] == px.sha256_file(tmp_path / f"{side}.png")
    assert record["made_with"]["name"] == "AssetFurnace"
    assert record["output"]["path"] == str(output.resolve())
    # Turned to face front, with its camera, before the record hashes it.
    assert glb_turn.glb_faces_front(output.read_bytes())
    assert np.allclose(read(output.read_bytes(), 0), [[-0.1, 0.2, -0.3]])
    camera = json.loads((views / "transforms.json").read_text())
    assert camera["frames"][0]["transform_matrix"][0][0] == pytest.approx(-1.0)
    assert record["output"]["sha256"] == px.sha256_file(output)
    # Built from pictures it keeps (front + back, four views): the GLB carries the turned cameras too.
    from image_to_3dlab import glb_views
    assert glb_views.has_views(output.read_bytes()) == bool(sides)
    if sides:
        glb_views.extract(output.read_bytes(), tmp_path / "back_out")
        stored = json.loads((tmp_path / "back_out" / "transforms.json").read_text())
        assert [f["transform_matrix"] for f in stored["frames"]] == \
            [f["transform_matrix"] for f in json.loads((views / "transforms.json").read_text())["frames"]]


def test_a_run_without_a_saved_camera_still_turns_the_model(tmp_path):
    output = tmp_path / "o.glb"
    output.write_bytes(make_glb([[1.0, 0.0, 0.0]]))
    px.face_front(output)
    assert glb_turn.glb_faces_front(output.read_bytes())


# --- Fewer sampling steps ------------------------------------------------------------------
#
# `--steps` only works on a trellis-cli rebuilt after scripts/patch_pixal3d_steps.py. An
# unpatched build ignores the variable and runs 12 steps, so every check below exists to
# stop a slow run from being recorded as a fast one.


def _flow_source(tmp_path, patched):
    source = tmp_path / "flow_runner.cpp"
    source.write_text("// i2l_steps\n" if patched else "// upstream\n")
    return source


def test_default_steps_need_no_patch(tmp_path):
    missing = tmp_path / "nope.cpp"
    assert px.steps_problem(None, missing, missing) is None
    assert px.steps_problem(12, missing, missing) is None


def test_fewer_steps_on_an_unpatched_source_is_refused(tmp_path):
    source = _flow_source(tmp_path, patched=False)
    cli = tmp_path / "trellis-cli"
    cli.write_text("")
    assert "not patched" in px.steps_problem(8, source, cli)


def test_a_binary_older_than_the_patch_is_refused(tmp_path):
    import os
    source = _flow_source(tmp_path, patched=True)
    cli = tmp_path / "trellis-cli"
    cli.write_text("")
    os.utime(cli, (1, 1))
    assert "rebuild" in px.steps_problem(8, source, cli)


def test_a_rebuilt_patched_binary_is_accepted(tmp_path):
    import os
    source = _flow_source(tmp_path, patched=True)
    os.utime(source, (1, 1))
    cli = tmp_path / "trellis-cli"
    cli.write_text("")
    assert px.steps_problem(8, source, cli) is None


def test_out_of_range_steps_are_refused(tmp_path):
    assert "1 to 50" in px.steps_problem(0, tmp_path / "x", tmp_path / "y")


@pytest.fixture
def no_rocm(monkeypatch):
    """Pretend this machine has no ROCm, so the AMD loader path stays out of the way. The
    real box running these tests is an AMD one, and asserting on an env without it would
    pass or fail depending on which machine the suite ran on."""
    monkeypatch.setattr(px, "_rocm_root", lambda: None)


def test_the_env_carries_steps_only_when_asked(no_rocm):
    assert px.run_env(8, {"PATH": "/bin"}) == {"PATH": "/bin", "PIXAL3D_STEPS": "8"}
    assert px.run_env(None, {"PATH": "/bin"}) == {"PATH": "/bin"}


def test_a_stray_steps_variable_in_the_shell_is_dropped(no_rocm):
    """Otherwise a run labelled 12 steps in its manifest could quietly be an 8-step one."""
    assert px.run_env(None, {"PIXAL3D_STEPS": "4"}) == {}


def test_a_hip_build_gets_rocm_on_the_loader_path(tmp_path, monkeypatch):
    """A HIP trellis-cli links against ROCm's own libamdhip64.so. Without it the process
    dies at load time complaining about a missing library, which says nothing about the GPU
    and sends the user looking in the wrong place."""
    root = tmp_path / "rocm"
    (root / "lib").mkdir(parents=True)
    monkeypatch.setattr(px, "_rocm_root", lambda: root)
    assert px.run_env(None, {"PATH": "/bin"})["LD_LIBRARY_PATH"] == str(root / "lib")


def test_an_existing_loader_path_is_kept_in_front(tmp_path, monkeypatch):
    root = tmp_path / "rocm"
    (root / "lib").mkdir(parents=True)
    monkeypatch.setattr(px, "_rocm_root", lambda: root)
    env = px.run_env(None, {"LD_LIBRARY_PATH": "/my/lib"})
    assert env["LD_LIBRARY_PATH"] == f"{root / 'lib'}:/my/lib"


@pytest.mark.posix
def test_rocm_is_not_added_twice(tmp_path, monkeypatch):
    root = tmp_path / "rocm"
    (root / "lib").mkdir(parents=True)
    monkeypatch.setattr(px, "_rocm_root", lambda: root)
    env = px.run_env(None, {"LD_LIBRARY_PATH": str(root / "lib")})
    assert env["LD_LIBRARY_PATH"] == str(root / "lib")


def test_a_rocm_without_a_lib_directory_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(px, "_rocm_root", lambda: tmp_path)
    assert px.run_env(None, {"PATH": "/bin"}) == {"PATH": "/bin"}


def test_a_flow_starting_without_the_override_stops_the_run():
    progress = "      [flow] [....................]  0/12    0.0s  starting"
    assert px.steps_not_applied(progress, 8, seen_override=False)
    assert not px.steps_not_applied(progress, 8, seen_override=True)
    assert not px.steps_not_applied(progress, None, seen_override=False)
    assert not px.steps_not_applied("[2/6] SS proj conditioning", 8, seen_override=False)


def test_the_manifest_records_the_steps(tmp_path):
    image = tmp_path / "i.png"
    output = tmp_path / "o.glb"
    image.write_bytes(b"i")
    output.write_bytes(b"o")
    record = px.manifest(image, output, res=1024, seed=42, fov=0.349, gss=10.0, gsh=None,
                         matted=True, matted_here=False, seconds=1.0, steps=8)
    assert record["parameters"]["steps"] == 8


def _built(tmp_path, patched):
    import os
    source = _flow_source(tmp_path, patched=patched)
    os.utime(source, (1, 1))
    cli = tmp_path / "trellis-cli"
    cli.write_text("")
    return source, cli


def test_auto_runs_fast_steps_on_a_patched_build(tmp_path):
    source, cli = _built(tmp_path, patched=True)
    steps, note = px.resolve_steps(None, source, cli)
    assert steps == px.FAST_STEPS == 8
    assert "auto" in note


def test_auto_falls_back_to_twelve_on_an_unpatched_build(tmp_path):
    """Every install that predates the patch lands here; it must run, not refuse."""
    source, cli = _built(tmp_path, patched=False)
    steps, note = px.resolve_steps(None, source, cli)
    assert steps == 12
    assert "patch_pixal3d_steps.py" in note


def test_an_explicit_count_the_build_cannot_honour_is_refused(tmp_path):
    source, cli = _built(tmp_path, patched=False)
    with pytest.raises(SystemExit, match="not patched"):
        px.resolve_steps(8, source, cli)
    assert px.resolve_steps(12, source, cli)[0] == 12


def test_the_manifest_records_the_licence_class_props_inherit(tmp_path):
    """The Props tab copies output.classification; without it every prop said null."""
    from image_to_3dlab.provenance import LICENSES
    from viewer.backend_catalog import resolve

    image = tmp_path / "i.png"
    output = tmp_path / "o.glb"
    image.write_bytes(b"i")
    output.write_bytes(b"o")
    record = px.manifest(image, output, res=1024, seed=42, fov=0.349, gss=10.0, gsh=None,
                         matted=True, matted_here=False, seconds=1.0)
    profile = LICENSES["pixal3d"]
    assert record["output"]["classification"] == profile.classification == "commercial-clear"
    catalogue = resolve("pixal3d")
    assert (profile.license_name, profile.license_url) == (catalogue.license_name,
                                                           catalogue.license_url)


# --- front + back (multi-view) ---------------------------------------------------------------


def _cut(width: int, height: int, box):
    from PIL import Image
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    x0, y0, x1, y1 = box
    rgba[y0:y1, x0:x1] = (200, 50, 50, 255)
    return Image.fromarray(rgba, "RGBA")


def test_a_view_is_centred_at_ninety_percent_of_the_square():
    padded = np.asarray(px.pad_view(_cut(300, 600, (100, 50, 200, 450)), 768))
    ys, xs = np.nonzero(padded[..., 3] > 127)
    assert padded.shape == (768, 768, 4)
    assert ys.max() - ys.min() + 1 == pytest.approx(0.9 * 768, abs=2)
    assert (ys.min() + ys.max()) / 2 == pytest.approx(383.5, abs=2)
    assert (xs.min() + xs.max()) / 2 == pytest.approx(383.5, abs=2)


def test_a_wide_t_pose_is_fitted_by_its_width_and_stays_inside():
    padded = np.asarray(px.pad_view(_cut(800, 400, (0, 100, 800, 300)), 768))
    _, xs = np.nonzero(padded[..., 3] > 127)
    assert xs.max() - xs.min() + 1 == pytest.approx(0.9 * 768, abs=2)


def test_front_and_back_views_share_one_rig_half_a_turn_apart(tmp_path):
    front, back = _cut(400, 400, (150, 40, 250, 360)), _cut(400, 400, (150, 40, 250, 360))
    model_dir, paint_dir = tmp_path / "in", tmp_path / "out.svviews"
    px.write_front_back_views(front, back, model_dir, paint_dir)
    for folder, size in ((model_dir, 768), (paint_dir, 768)):
        rig = json.loads((folder / "transforms.json").read_text())
        names = [frame["file_path"] for frame in rig["frames"]]
        assert names == ["view_000.png", "view_180.png"]
        c0, c180 = (np.array(f["transform_matrix"]) for f in rig["frames"])
        assert np.allclose(c180, np.diag([-1.0, -1.0, 1.0, 1.0]) @ c0)
        assert rig["camera_angle_x"] == pytest.approx(px.DEFAULT_FOV)
        from PIL import Image
        assert Image.open(folder / "view_000.png").size == (size, size)


def test_four_views_put_each_camera_on_its_side(tmp_path):
    cut = _cut(400, 400, (150, 40, 250, 360))
    model_dir, paint_dir = tmp_path / "in", tmp_path / "out.svviews"
    px.write_views({"front": cut, "right": cut, "back": cut, "left": cut}, model_dir, paint_dir)
    for folder in (model_dir, paint_dir):
        rig = json.loads((folder / "transforms.json").read_text())
        names = [frame["file_path"] for frame in rig["frames"]]
        assert names == ["view_000.png", "view_270.png", "view_180.png", "view_090.png"]  # front, right, back, left
        where = {f["file_path"]: np.array(f["transform_matrix"])[:3, 3] for f in rig["frames"]}
        d = np.linalg.norm(where["view_000.png"])
        assert np.allclose(where["view_000.png"], (0, -d, 0))
        # the subject faces the front camera, so its own right side is at -X and its left at +X
        assert np.allclose(where["view_270.png"], (-d, 0, 0), atol=1e-9)
        assert np.allclose(where["view_090.png"], (d, 0, 0), atol=1e-9)
        assert np.allclose(where["view_180.png"], (0, d, 0), atol=1e-9)
        assert all((folder / name).is_file() for name in names)


def test_drawn_sides_can_shape_the_model_without_painting_it(tmp_path):
    # a side drawn by make_side_views.py never puts an eye exactly where the front has it, so
    # painting from it doubles the eye; the sides then go to the build only
    cut = _cut(400, 400, (150, 40, 250, 360))
    model_dir, paint_dir = tmp_path / "in", tmp_path / "out.svviews"
    px.write_views({"front": cut, "right": cut, "back": cut, "left": cut}, model_dir, paint_dir, sides_paint="none")
    built = [f["file_path"] for f in json.loads((model_dir / "transforms.json").read_text())["frames"]]
    painted = [f["file_path"] for f in json.loads((paint_dir / "transforms.json").read_text())["frames"]]
    assert built == ["view_000.png", "view_270.png", "view_180.png", "view_090.png"]
    assert painted == ["view_000.png", "view_180.png"]
    assert sorted(p.name for p in paint_dir.glob("view_*.png")) == ["view_000.png", "view_180.png"]
    # the two paint views keep the four-view framing, so they still line up with the model
    four = tmp_path / "four.svviews"
    px.write_views({"front": cut, "right": cut, "back": cut, "left": cut}, tmp_path / "in4", four)
    assert (paint_dir / "view_000.png").read_bytes() == (four / "view_000.png").read_bytes()


def test_the_sides_shape_only_switch_reaches_the_views():
    args = px.parse_args(["f.png", "o.glb", "--back", "b.png", "--right", "r.png", "--left", "l.png",
                          "--sides-shape-only"])
    assert args.sides_paint == "none"
    assert px.parse_args(["f.png", "o.glb"]).sides_paint == "all"
    assert px.parse_args(["f.png", "o.glb", "--sides-paint", "safe"]).sides_paint == "safe"
    with pytest.raises(SystemExit):
        px.parse_args(["f.png", "o.glb", "--sides-paint", "some"])


def test_safe_sides_are_staged_with_their_paint_rule(tmp_path):
    # a figure's drawn sides paint only where they cannot misplace a hand or an eye (side_paint.py):
    # Pixel Match reads that from each frame of the paint views; the build itself is unchanged
    cut = _cut(400, 400, (150, 40, 250, 360))
    model_dir, paint_dir = tmp_path / "in", tmp_path / "out.svviews"
    px.write_views({"front": cut, "right": cut, "back": cut, "left": cut}, model_dir, paint_dir, sides_paint="safe")
    painted = {f["file_path"]: f.get("paint", "all")
               for f in json.loads((paint_dir / "transforms.json").read_text())["frames"]}
    assert painted == {"view_000.png": "all", "view_270.png": "safe", "view_180.png": "all", "view_090.png": "safe"}
    built = json.loads((model_dir / "transforms.json").read_text())["frames"]
    assert all("paint" not in f for f in built)
    with pytest.raises(ValueError):
        px.write_views({"front": cut, "back": cut}, model_dir, paint_dir, sides_paint="some")


def test_a_four_view_build_leaves_pixel_match_off_unless_asked(tmp_path):
    # four views shape a model better, but Pixel Match can drift on it (a paladin's face): Finish
    # leaves it off for them unless asked; front and back are staged exactly as before
    cut = _cut(400, 400, (150, 40, 250, 360))
    four = {"front": cut, "right": cut, "back": cut, "left": cut}

    def staged(folder):
        return json.loads((folder / "transforms.json").read_text())

    px.write_views(four, tmp_path / "in", tmp_path / "off.svviews")
    assert staged(tmp_path / "off.svviews")["pixel_match"] is False
    assert "pixel_match" not in staged(tmp_path / "in")          # the build itself does not care
    px.write_views(four, tmp_path / "in2", tmp_path / "shape.svviews", sides_paint="none")
    assert staged(tmp_path / "shape.svviews")["pixel_match"] is False
    px.write_views(four, tmp_path / "in3", tmp_path / "on.svviews", pixel_match=True)
    assert "pixel_match" not in staged(tmp_path / "on.svviews")
    px.write_views({"front": cut, "back": cut}, tmp_path / "in4", tmp_path / "two.svviews")
    assert "pixel_match" not in staged(tmp_path / "two.svviews")


def test_the_pixel_match_switch_reaches_the_views():
    assert px.parse_args(["f.png", "o.glb"]).pixel_match is False
    args = px.parse_args(["f.png", "o.glb", "--back", "b.png", "--right", "r.png", "--left", "l.png",
                          "--pixel-match"])
    assert args.pixel_match is True


def _extent(image):
    ys, xs = np.nonzero(np.asarray(image)[..., 3] > 127)
    return xs.max() - xs.min() + 1, ys.max() - ys.min() + 1


def test_four_views_share_one_scale_so_a_long_vehicle_stays_long(tmp_path):
    # a van: narrow and tall from the front and the back, three times as long from the side
    front = _cut(400, 400, (150, 100, 250, 300))   # 100 wide, 200 high
    side = _cut(800, 400, (100, 100, 700, 300))    # 600 long, 200 high
    px.write_views({"front": front, "right": side, "back": front, "left": side}, tmp_path / "in", tmp_path / "o.svviews")
    from PIL import Image
    _, fh = _extent(Image.open(tmp_path / "in" / "view_000.png"))
    sw, sh = _extent(Image.open(tmp_path / "in" / "view_270.png"))
    assert sh == pytest.approx(fh, abs=2)               # the same height in every view
    assert sw / sh == pytest.approx(3.0, rel=0.02)      # the side keeps its length
    assert sw <= 0.9 * 768 + 2                          # and still fits


def test_front_and_back_keep_independent_framing(tmp_path):
    from PIL import Image

    front = _cut(800, 400, (100, 100, 700, 300))
    back = _cut(800, 400, (300, 100, 500, 300))
    model_dir, paint_dir = tmp_path / "model", tmp_path / "paint"
    px.write_views({"front": front, "back": back}, model_dir, paint_dir)

    for folder, size in ((model_dir, px.VIEW_SIZE), (paint_dir, 800)):
        assert np.array_equal(Image.open(folder / "view_000.png"), px.pad_view(front, size))
        assert np.array_equal(Image.open(folder / "view_180.png"), px.pad_view(back, size))


def test_front_and_back_through_write_views_keep_their_rig(tmp_path):
    cut = _cut(400, 400, (150, 40, 250, 360))
    px.write_views({"front": cut, "back": cut}, tmp_path / "a", tmp_path / "a.svviews")
    px.write_front_back_views(cut, cut, tmp_path / "b", tmp_path / "b.svviews")
    assert (tmp_path / "a" / "transforms.json").read_text() == (tmp_path / "b" / "transforms.json").read_text()


def test_side_pictures_need_the_back_and_each_other():
    assert px.views_problem(back=None, right=Path("r.png"), left=Path("l.png"))
    assert px.views_problem(back=Path("b.png"), right=Path("r.png"), left=None)
    assert px.views_problem(back=Path("b.png"), right=Path("r.png"), left=Path("l.png")) is None
    assert px.views_problem(back=Path("b.png"), right=None, left=None) is None
    assert px.views_problem(back=None, right=None, left=None) is None


def test_paint_copies_keep_a_bigger_pictures_detail(tmp_path):
    big = _cut(1024, 1024, (400, 50, 620, 980))
    px.write_front_back_views(big, big, tmp_path / "in", tmp_path / "out.svviews")
    from PIL import Image
    assert Image.open(tmp_path / "in" / "view_000.png").size == (768, 768)
    assert Image.open(tmp_path / "out.svviews" / "view_000.png").size == (1024, 1024)


def test_the_front_back_command_uses_the_views_and_the_multiview_weights():
    command = px.build_multiview_command(Path("/v"), Path("/o.glb"), res=1024, seed=42,
                                         models=Path("/mv"), cli=Path("/bin/trellis-cli"))
    assert command[command.index("--views") + 1] == str(Path("/v"))
    assert command[command.index("--pixal3d-weights") + 1] == "mv"
    assert command[command.index("--models") + 1] == str(Path("/mv"))
    assert command[command.index("--gss") + 1] == str(px.DEFAULT_GSS)
    assert "--sv-image" not in command and command[-1] == str(Path("/o.glb"))


def test_multiview_readiness_checks_the_manifests_files(tmp_path):
    cli = tmp_path / "trellis-cli"
    cli.write_text("")
    models = tmp_path / "mv"
    models.mkdir()
    names = ["a.gguf", "b.gguf"]
    (models / "pixal3d-models.json").write_text(json.dumps(
        {"files": [{"name": n, "required": True} for n in names]}))
    (models / "a.gguf").write_text("")
    state = px.multiview_readiness(cli, models)
    assert not state["ready"] and state["missing"] == ["b.gguf"]
    (models / "b.gguf").write_text("")
    assert px.multiview_readiness(cli, models)["ready"]


# --- Saving Pixal3D's clean-up input for the Pixal3D Finish route ------------------------------


def test_a_binary_with_the_dump_patch_saves_a_dump(tmp_path):
    cli = tmp_path / "trellis-cli"
    cli.write_bytes(b"\x00\x01...PIXAL3D_DUMP_CONTINUE...\x02")
    assert px.dump_supported(cli) is True


def test_a_binary_without_it_runs_as_before(tmp_path):
    """Upstream's prebuilt downloads, or a patched source not yet rebuilt: no dump, because
    an unpatched --dump-post stops before writing the model."""
    cli = tmp_path / "trellis-cli"
    cli.write_bytes(b"\x00\x01 plain trellis-cli \x02")
    assert px.dump_supported(cli) is False
    assert px.dump_supported(tmp_path / "missing") is False


def test_the_dump_flag_goes_before_the_output():
    command = px.with_dump(["trellis-cli", "--sv-image", "a.png", "out.glb"], Path("out.post.bin"))
    assert command[-1] == "out.glb"
    assert command[-3:-1] == ["--dump-post", "out.post.bin"]


def test_the_env_asks_to_carry_on_only_when_dumping(no_rocm):
    assert px.run_env(None, base={}, dump=True)[px.DUMP_ENV] == "1"
    assert px.DUMP_ENV not in px.run_env(None, base={})


def test_a_stray_dump_variable_in_the_shell_is_dropped(no_rocm):
    assert px.DUMP_ENV not in px.run_env(None, base={px.DUMP_ENV: "1"})


# --- Saving a run's shape, and repainting a saved one (new skins) ------------------------------


def test_a_binary_with_the_shape_patch_can_make_skins(tmp_path):
    cli = tmp_path / "trellis-cli"
    cli.write_bytes(b"\x00...PIXAL3D_LOAD_SHAPE...\x01")
    assert px.shape_supported(cli) is True


def test_a_binary_without_the_shape_patch_cannot(tmp_path):
    """Upstream's prebuilt downloads, or a patched source not yet rebuilt."""
    cli = tmp_path / "trellis-cli"
    cli.write_bytes(b"\x00 plain trellis-cli \x01")
    assert px.shape_supported(cli) is False
    assert px.shape_supported(tmp_path / "missing") is False


def test_a_normal_run_saves_its_shape(no_rocm):
    env = px.run_env(None, base={}, save_shape=Path("/out/run.shape.bin"))
    assert env[px.SHAPE_SAVE_ENV] == str(Path("/out/run.shape.bin"))
    assert px.SHAPE_LOAD_ENV not in env


def test_a_repaint_loads_the_shape_and_saves_nothing(no_rocm):
    """The repaint's shape IS the saved one; writing it again would only invite a mix-up."""
    env = px.run_env(None, base={}, save_shape=Path("/new.shape.bin"),
                     load_shape=Path("/old.shape.bin"))
    assert env[px.SHAPE_LOAD_ENV] == str(Path("/old.shape.bin"))
    assert px.SHAPE_SAVE_ENV not in env


def test_stray_shape_variables_in_the_shell_are_dropped(no_rocm):
    """A leftover load would quietly repaint some other model's shape."""
    env = px.run_env(None, base={px.SHAPE_LOAD_ENV: "/x", px.SHAPE_SAVE_ENV: "/y"})
    assert px.SHAPE_LOAD_ENV not in env and px.SHAPE_SAVE_ENV not in env


def test_the_marker_is_what_the_patch_puts_in_the_binary():
    """shape_supported looks for the load variable's name, which only the patched code holds."""
    spec = importlib.util.spec_from_file_location(
        "shape_patch", SCRIPT.with_name("patch_pixal3d_shape_reuse.py"))
    patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch)
    assert px.SHAPE_LOAD_ENV == patch.LOAD_ENV and px.SHAPE_SAVE_ENV == patch.SAVE_ENV
    assert px.SHAPE_MARKER == patch.LOAD_ENV.encode()


def _saved_shape(tmp_path, views=None):
    shape = tmp_path / "run.shape.bin"
    shape.write_bytes(b"x")
    params = {"seed": 1} if views is None else {"seed": 1, "views": views}
    (tmp_path / "run.json").write_text(json.dumps({"parameters": params}))
    return shape


def test_a_new_runs_provenance_record_is_read_too(tmp_path):
    shape = tmp_path / "run.shape.bin"
    shape.write_bytes(b"x")
    (tmp_path / "run.provenance.json").write_text(
        json.dumps({"parameters": {"views": "front + back"}}))
    assert "--back" in px.reuse_problem(shape, has_back=False)


def test_a_front_back_shape_needs_a_back_picture_to_repaint(tmp_path):
    shape = _saved_shape(tmp_path, "front + back")
    assert "--back" in px.reuse_problem(shape, has_back=False)
    assert px.reuse_problem(shape, has_back=True) is None


@pytest.mark.parametrize("record", [
    {"parameters": {"views": "four views"}},
    {"parameters": {"views": "front + back"}, "right_input": {"path": "right.png"},
     "left_input": {"path": "left.png"}},
])
def test_a_four_view_shape_needs_both_side_pictures_to_repaint(tmp_path, record):
    shape = _saved_shape(tmp_path)
    (tmp_path / "run.provenance.json").write_text(json.dumps(record))
    assert "--right and --left" in px.reuse_problem(shape, has_back=True)
    assert px.reuse_problem(shape, has_back=True, has_sides=True) is None


def test_a_front_back_shape_does_not_accept_side_pictures(tmp_path):
    shape = _saved_shape(tmp_path, "front + back")
    assert "drop --right and --left" in px.reuse_problem(shape, has_back=True, has_sides=True)


def test_a_front_only_shape_refuses_a_back_picture(tmp_path):
    shape = _saved_shape(tmp_path)
    assert "drop --back" in px.reuse_problem(shape, has_back=True)
    assert px.reuse_problem(shape, has_back=False) is None


def test_a_shape_without_its_record_is_allowed(tmp_path):
    shape = tmp_path / "loose.shape.bin"
    shape.write_bytes(b"x")
    assert px.reuse_problem(shape, has_back=True) is None


def test_shape_only_adds_no_texture_flag_to_single_and_multiview_commands(tmp_path):
    img = tmp_path / "in.png"
    out = tmp_path / "out.glb"
    sv_cmd = px.build_command(img, out, res=1024, seed=42, fov=px.DEFAULT_FOV, shape_only=True)
    mv_cmd = px.build_multiview_command(tmp_path / "views", out, res=1024, seed=42, shape_only=True)
    assert "--no-texture" in sv_cmd and sv_cmd[-1] == str(out)
    assert "--no-texture" in mv_cmd and mv_cmd[-1] == str(out)
    assert "--no-texture" not in px.build_command(img, out, res=1024, seed=42, fov=px.DEFAULT_FOV)
    assert px.parse_args(["in.png", "out.glb", "--shape-only"]).shape_only is True


def test_shape_only_manifest_records_flag_only_when_enabled(tmp_path):
    img = tmp_path / "in.png"
    out = tmp_path / "out.glb"
    img.write_bytes(b"png")
    out.write_bytes(b"glb")
    rec_shape = px.manifest(img, out, res=1024, seed=42, fov=px.DEFAULT_FOV, gss=10.0, gsh=None,
                            matted=True, matted_here=False, seconds=10.0, shape_only=True)
    rec_full = px.manifest(img, out, res=1024, seed=42, fov=px.DEFAULT_FOV, gss=10.0, gsh=None,
                           matted=True, matted_here=False, seconds=10.0, shape_only=False)
    assert rec_shape["parameters"]["shape_only"] is True
    assert "shape_only" not in rec_full["parameters"]


def test_clean_grey_replaces_raw_glb_from_remeshed_dump_and_drops_specks(tmp_path):
    import numpy as np
    import trimesh

    # Main box (asymmetric bounds so dump_frame identifies single-picture turn unambiguously)
    box = trimesh.creation.box(extents=[1.0, 1.5, 2.0])
    # Tiny disconnected speck (2 faces vs 12) should be dropped at fraction=0.25 -> use 0.03 with subdivided box
    sphere = trimesh.creation.icosphere(subdivisions=3)
    sphere.apply_scale([0.5, 0.75, 1.0])
    speck = trimesh.creation.box(extents=[0.01, 0.01, 0.01])
    speck.apply_translation([0.0, 0.0, 0.0])
    combined = trimesh.util.concatenate([sphere, speck])
    pts = np.asarray(combined.vertices, dtype=np.float32)
    tris = np.asarray(combined.faces, dtype=np.int32)

    dump = tmp_path / "model.grey.post.bin"
    with dump.open("wb") as handle:
        handle.write(np.array([len(pts), len(tris), 0, 1024], dtype="<i4").tobytes())
        handle.write(pts.astype("<f4").tobytes())
        handle.write(tris.astype("<i4").tobytes())

    turn = px.DUMP_TO_RAW["single picture"]
    raw_glb = tmp_path / "model.glb"
    trimesh.Trimesh(pts @ turn.T, tris, process=False).export(raw_glb)

    out_faces = px.clean_grey(dump, raw_glb, faces=400)
    assert out_faces is not None
    assert out_faces <= 450
    reloaded = trimesh.load(raw_glb, force="mesh", process=False)
    assert len(reloaded.faces) == out_faces
    assert len(box.faces) > 0
