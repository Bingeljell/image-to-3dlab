#!/usr/bin/env python3
"""End-to-end Pixal3D generation: image -> textured GLB, on a Mac, NVIDIA or AMD.

    python scripts/pixal3d_generate.py input.png output.glb [--res 1024] [--seed 42]

Wraps `trellis-cli` from `vendor/pixal3d-cpp` (raven38/pixal3d.cpp), a C++/GGML runtime
with Metal kernels on a Mac, CUDA on NVIDIA and HIP on AMD. Install it with
`scripts/bootstrap_pixal3d.py`.

**Why this port and not the PyTorch one.** `pawel-mazurkiewicz/Pixal3D-mac` loads ~22 GB of
bf16 weights before sampling and its low-VRAM mode moves models between CPU and GPU, which
frees nothing on unified memory. This one runs the same model from 8 GB of Q8_0 weights,
with real Metal flash-attention, and finishes in about 6 minutes where the PyTorch port
could not finish on a 32 GB machine at all.

**Single-view needs a camera.** Pixal3D conditions on pixel-aligned features projected
through an explicit camera, so `--sv-image` synthesizes a front gauge camera at `--fov`
(20 degrees by default). A pre-matted RGBA image goes straight in; anything else is cut out
with u2net first (~5s), because a background left in becomes *geometry* -- a grey studio
backdrop came back as two enormous white sheets either side of a fox's head. `--no-matte`
skips it, `--matte` forces it.

Note that an alpha *channel* is not a matte: Qwen-Image writes RGBA whose alpha is opaque
noise, and both this wrapper and trellis-cli used to read that as "already cut out".

Deliberately not `--pipeline-type 512`: the single-view weight family has no res-512
texture flow.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np

from image_to_3dlab import glb_views
from image_to_3dlab.glb_turn import turn_cameras, turn_glb
from image_to_3dlab.host import executable
from image_to_3dlab.matte import cut_out, fallback_note, is_matted, matte_model
from image_to_3dlab.models_home import vendor_models
from image_to_3dlab.provenance import (
    LICENSES,
    pixal3d_four_views,
    set_glb_generator,
    sha256_file,
    write_provenance,
)

PIXAL3D_ROOT = REPO / "vendor" / "pixal3d-cpp"
CLI = executable(PIXAL3D_ROOT / "build", "trellis-cli")
MODELS = vendor_models("pixal3d-cpp") / "pixal3d-sv"
# Front + back: the multi-view set (scripts/bootstrap_pixal3d.py --multiview).
MV_MODELS = vendor_models("pixal3d-cpp") / "pixal3d-q8_0-v1"

# The gauge camera the single-view path is designed around: 20 degrees, as radians.
DEFAULT_FOV = 0.3490658503988659

# Structure guidance strength. `trellis-cli` defaults to 7.5, which can drop thin parts
# (a sword blade vanished entirely); 10 keeps them. 13 is worse: thin parts detach.
DEFAULT_GSS = 10.0

# Sampling steps. `trellis-cli` hard-codes 12 for every flow; `--steps` lowers it through
# `PIXAL3D_STEPS`, which only a build patched by `scripts/patch_pixal3d_steps.py` reads.
DEFAULT_STEPS = 12
# What "auto" picks when the build can honour it: same shape and front as 12 on the robot
# and murloc tests (2026-09-28), 16-31% faster; small painted marks on unseen sides soften.
FAST_STEPS = 8
STEPS_ENV = "PIXAL3D_STEPS"
STEPS_MARKER = "i2l_steps"
FLOW_SOURCE = PIXAL3D_ROOT / "src" / "flow_runner.cpp"

# Pixal3D's own clean-up input, saved beside every model whose trellis-cli carries
# scripts/patch_pixal3d_dump_continue.py. Finish reruns that clean-up from it at any face
# count through post-replay (scripts/pixal3d_native.py). ~230 MB per model.
DUMP_ENV = "PIXAL3D_DUMP_CONTINUE"
DUMP_MARKER = DUMP_ENV.encode()
DUMP_SUFFIX = ".post.bin"

# The run's shape (voxel coordinates + shape latent, ~650 KB), saved beside every model whose
# trellis-cli carries scripts/patch_pixal3d_shape_reuse.py. `--reuse-shape` paints that same
# shape from new pictures: same mesh, UVs and normal map, so a new skin fits the old rig.
SHAPE_SAVE_ENV = "PIXAL3D_SAVE_SHAPE"
SHAPE_LOAD_ENV = "PIXAL3D_LOAD_SHAPE"
SHAPE_MARKER = SHAPE_LOAD_ENV.encode()
SHAPE_SUFFIX = ".shape.bin"

# `--shape-only` asks trellis-cli for geometry only (`--no-texture`), which writes its raw
# decoded mesh (~4.8M triangles, ~85 MB). When trellis-cli supports `--dump-post`, we take
# its own narrow-band remeshed surface (the same clean mesh Paint uses), cut it to
# `GREY_FACES` (~1M triangles), drop tiny loose specks, and replace the displayed GLB while
# leaving `.shape.bin` untouched.
GREY_FACES = 1_000_000
GREY_DUMP_SUFFIX = ".grey.post.bin"
SPECK_FRACTION = 0.03
DUMP_TO_RAW = {
    "front + back": np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
    "single picture": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
}

STAGES = ["stage", "views", "ss", "shape", "decode", "texture", "write"]
STAGE_LABELS = {
    "views": "Preparing view",
    "ss": "Sparse structure",
    "shape": "Shape SLAT (512 -> 1024 cascade)",
    "decode": "Shape decode",
    "texture": "Texture SLAT + PBR decode",
    "write": "Writing GLB",
}
# `trellis-cli` announces progress as `[n/6] ...`; this maps n to a stage id.
BANNER_STAGES = {1: "views", 2: "ss", 3: "shape", 4: "decode", 5: "texture", 6: "write"}


# The remover that did the cut, recorded in the manifest. Chosen by image_to_3dlab/matte.py:
# BiRefNet-lite when installed, u2net otherwise. Never BRIA RMBG -- a licence guardrail.
MATTE_LICENSES = {
    "birefnet-lite-lean": "MIT (BiRefNet)",
    "birefnet-general-lite": "MIT (BiRefNet)",
    "u2net": "MIT code / Apache-2.0 U-2-Net",
}

# Must match viewer/backend_catalog.py's "pixal3d" entry; a test holds them together.
PROFILE = LICENSES["pixal3d"]
LICENSE_NAME = PROFILE.license_name
LICENSE_URL = PROFILE.license_url


def manifest(image: Path, output: Path, *, res: int, seed: int, fov: float, gss: float,
             gsh: float | None, matted: bool, matted_here: bool,
             seconds: float, steps: int = DEFAULT_STEPS,
             matte_model: str | None = None, shape_only: bool = False) -> dict[str, object]:
    """The run's provenance record, written beside the GLB as `<output>.provenance.json`.

    Same place and shape as the Hunyuan route's manifest, so the viewer serves it as the
    job's manifest without special-casing, plus the licence and file hashes.
    """
    params: dict[str, object] = {"res": res, "seed": seed, "fov": fov, "gss": gss, "gsh": gsh,
                                 "matted": matted, "steps": steps}
    if shape_only:
        params["shape_only"] = True
    return {
        "schema_version": 1,
        "backend": "pixal3d",
        "input": {"path": str(image), "sha256": sha256_file(image)},
        "output": {"path": str(output), "sha256": sha256_file(output),
                   "classification": PROFILE.classification},
        "parameters": params,
        "license": {"name": LICENSE_NAME, "url": LICENSE_URL},
        "components": [{
            "component": f"rembg/{matte_model}",
            "purpose": "background removal",
            "license": MATTE_LICENSES.get(matte_model, "see rembg"),
        }] if matted_here and matte_model else [],
        "timings_seconds": {"total": round(seconds, 1)},
    }


# --- Front + back -------------------------------------------------------------------------
#
# Two pictures through two cameras half a turn apart, both the single-view gauge camera's
# distance and field of view, so a front + back run frames its subject the way a
# single-view run does. Validated on eight characters, 2026-10-10 to 10-12.

GAUGE_CAMERA = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.83564091],
                         [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
HALF_TURN = np.diag([-1.0, -1.0, 1.0, 1.0])
VIEW_SIZE = 768
# Where each picture's camera stands, in degrees about the vertical axis. The subject faces the
# front camera (at -Y), so its own right side is at -X (270) and its left at +X (90).
SIDES = {"front": 0, "right": 270, "back": 180, "left": 90}
SIDE_ORDER = ("front", "right", "back", "left")  # frame 0 is the main view


def turn(degrees: float) -> np.ndarray:
    """A turn of the camera rig about the vertical (Z) axis."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.round(np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0]]), 12)


def pad_view(cut_out, size: int = VIEW_SIZE):
    """The subject centred on a transparent square, its longer side at 90% of it.

    Height decides for a standing figure; width for anything wider than tall (a T-pose),
    which would otherwise spill off the sides.
    """
    from PIL import Image

    rgba = cut_out.convert("RGBA")
    box = rgba.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox()
    subject = rgba.crop(box) if box else rgba
    scale = 0.9 * size / max(subject.width, subject.height)
    subject = subject.resize((max(1, round(subject.width * scale)),
                              max(1, round(subject.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(subject, ((size - subject.width) // 2, (size - subject.height) // 2), subject)
    return canvas


def pad_views(cuts: dict, size: int = VIEW_SIZE) -> dict:
    """Every view on its own transparent square at one shared scale: the subject has the same
    height in each, and the widest view fills 90% of the square.

    Fitting each view on its own (`pad_view`) is right for one picture, but it would draw a van's
    long side as large as its narrow front, and Pixal3D would build a short box from that.
    """
    from PIL import Image

    subjects = {}
    for side, cut in cuts.items():
        rgba = cut.convert("RGBA")
        box = rgba.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox()
        subjects[side] = rgba.crop(box) if box else rgba
    widest = max(max(s.width, s.height) / s.height for s in subjects.values())
    height = 0.9 * size / widest
    out = {}
    for side, subject in subjects.items():
        scale = height / subject.height
        resized = subject.resize((max(1, round(subject.width * scale)),
                                  max(1, round(subject.height * scale))), Image.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2), resized)
        out[side] = canvas
    return out


def _rig(fov: float = DEFAULT_FOV, sides: tuple[str, ...] = ("front", "back"), paint: dict | None = None,
         pixel_match: bool = True) -> dict:
    out = {"camera_angle_x": fov, "mesh_scale": 1, "frames": []}
    if not pixel_match:
        out["pixel_match"] = False   # Finish leaves Pixel Match off for these views unless asked
    for side in sides:
        frame = {"file_path": f"view_{SIDES[side]:03d}.png",
                 "transform_matrix": (turn(SIDES[side]) @ GAUGE_CAMERA).tolist(), "camera_angle_x": fov}
        if paint and side in paint:
            frame["paint"] = paint[side]
        out["frames"].append(frame)
    return out


SIDES_PAINT = ("all", "safe", "none")


def write_views(cuts: dict, model_dir: Path, paint_dir: Path, sides_paint: str = "all",
                pixel_match: bool | None = None) -> None:
    """Stage the cut-outs of each side ("front", "right", "back", "left") with one camera rig,
    for Pixal3D (`model_dir`, 768 px) and for Pixel Match (`paint_dir`, at least the pictures'
    own size). Front and back alone is the usual case; all four add the sides. `sides_paint`
    says how Pixel Match uses the sides: "all" paints from them everywhere (real side photos, a
    vehicle's doors), "safe" only where a drawn picture cannot be wrong (a figure's ears, side
    hair, arms and legs: `image_to_3dlab/side_paint.py`), "none" not at all, they only shape the
    model (the front and back still framed as in the four-view build, so they line up with it).
    `pixel_match` says whether Finish paints from the views at all; by default it does for front
    and back and does not for a four-view build, where the paint can drift (around a face most of
    all). Off, the views are staged all the same, marked `"pixel_match": false`, so Finish can
    still be asked to paint from them (`retopo_repaint.py --pixel-match`).
    """
    if sides_paint not in SIDES_PAINT:
        raise ValueError(f"sides_paint must be one of {SIDES_PAINT}, not {sides_paint!r}")
    sides = tuple(side for side in SIDE_ORDER if side in cuts)
    painted = sides if sides_paint != "none" else tuple(side for side in sides if side in ("front", "back"))
    paint = {"right": "safe", "left": "safe"} if sides_paint == "safe" else None
    has_sides = "right" in cuts or "left" in cuts
    if pixel_match is None:
        pixel_match = not has_sides
    paint_size = max(VIEW_SIZE, *(n for cut in cuts.values() for n in cut.size))
    for folder, size, which, how, match in ((model_dir, VIEW_SIZE, sides, None, True),
                                            (paint_dir, paint_size, painted, paint, pixel_match)):
        folder.mkdir(parents=True, exist_ok=True)
        padded = pad_views(cuts, size) if has_sides else {side: pad_view(cuts[side], size) for side in which}
        for side in which:
            padded[side].save(folder / f"view_{SIDES[side]:03d}.png")
        rig = _rig(sides=which, paint=how, pixel_match=match)
        (folder / "transforms.json").write_text(json.dumps(rig, indent=2) + "\n")


def views_problem(back: Path | None, right: Path | None, left: Path | None) -> str | None:
    """Why a set of extra pictures cannot be used together, or None."""
    if (right is None) != (left is None):
        return "give both sides, --right and --left, or neither"
    if right is not None and back is None:
        return "side pictures go with a back picture: give --back too"
    return None


def write_front_back_views(front, back, model_dir: Path, paint_dir: Path) -> None:
    """Stage the two cut-outs for Pixal3D (`model_dir`, 768 px) and for Pixel Match
    (`paint_dir`, the run's `.svviews`), with one camera rig for both.

    Pixel Match gets copies at the pictures' own size (never below 768), framed the same
    way, so a 1024 picture keeps its detail in the paint; the camera is angle-based, so
    the same rig serves both sizes.
    """
    write_views({"front": front, "back": back}, model_dir, paint_dir)


def build_multiview_command(views: Path, output: Path, res: int, seed: int,
                            models: Path = MV_MODELS, cli: Path = CLI,
                            gss: float = DEFAULT_GSS, gsh: float | None = None,
                            shape_only: bool = False) -> list[str]:
    """The `trellis-cli` invocation for a front + back run: cameras come from `views`."""
    command = [str(cli), "--views", str(views), "--models", str(models),
               "--pixal3d-weights", "mv", "--res", str(res), "--seed", str(seed),
               "--gss", str(gss)]
    if gsh is not None:
        command += ["--gsh", str(gsh)]
    if shape_only:
        command.append("--no-texture")
    return command + [str(output)]


def multiview_readiness(cli: Path = CLI, models: Path = MV_MODELS) -> dict[str, object]:
    """Whether a front + back run can start: the CLI and every file the set's manifest
    marks required."""
    listing = models / "pixal3d-models.json"
    required = ([entry["name"] for entry in json.loads(listing.read_text())["files"]
                 if entry.get("required", True)] if listing.is_file() else ["pixal3d-models.json"])
    missing = [name for name in required if not (models / name).is_file()]
    return {"cli_built": cli.is_file(), "models_dir": str(models), "missing": missing,
            "ready": cli.is_file() and not missing}


def face_front(output: Path) -> None:
    """Turn the GLB trellis-cli wrote to face +Z, glTF's front, and its saved camera with it.

    pixal3d.cpp writes models facing -Z, so every viewer showed the back first. The camera
    in `<output>.svviews/` turns too, or Pixel Match would paint the photo on the back.
    The .ply beside it is left as written: nothing here reads it.
    """
    turned = output.with_name(output.name + ".turning")
    turned.write_bytes(turn_glb(output.read_bytes()))
    turned.replace(output)
    cameras = output.with_suffix(".svviews") / "transforms.json"
    if cameras.is_file():
        cameras.write_text(json.dumps(turn_cameras(json.loads(cameras.read_text())),
                                      indent=2) + "\n")


def store_views(output: Path) -> float | None:
    """Keep the run's cameras and pictures (`<output>.svviews/`) inside the GLB too, so the model
    carries what Pixel Match needs when it is shared or uploaded on its own. The folder stays.
    Returns the MB added, or None when there is nothing to store; never fails the run."""
    views = output.with_suffix(".svviews")
    if not (views / "transforms.json").is_file():
        return None
    before = output.stat().st_size
    try:
        stored = glb_views.embed(output.read_bytes(), views)
    except (ValueError, OSError, KeyError) as error:
        print(f"[pixal3d] note: cameras not stored in the GLB ({error}); they stay in {views.name}", flush=True)
        return None
    partial = output.with_name(output.name + ".views")
    partial.write_bytes(stored)
    partial.replace(output)
    return (output.stat().st_size - before) / 1048576


def has_alpha(image: Path) -> bool:
    """Whether the image carries a matte already -- a real one, not just a fourth channel.

    A pre-matted RGBA image skips BiRefNet entirely, which is both faster and a better
    comparison: the cutout is then identical to whatever else was run on that image.

    **The mode is not the question.** Qwen-Image through `stable-diffusion.cpp` writes RGBA
    whose alpha is noise in the 219-255 range with nothing transparent in it. Trusting the
    mode meant skipping BiRefNet on an image that had never been cut out, so Pixal3D
    reconstructed the backdrop as geometry: the grey studio background of a low-poly fox
    came back as two enormous white sheets either side of its head (2026-09-22).

    So the contents decide. An image counts as matted only when a meaningful share of it is
    actually transparent, which a stray antialiased pixel or a soft vignette will not reach.
    """
    from PIL import Image

    with Image.open(image) as opened:
        return is_matted(opened)


def _rembg_remove(image):
    """Indirection so a test can stand in for a model download. Returns (RGBA, model)."""
    return cut_out(image)


def matte_path(image: Path) -> Path:
    return image.with_name(f"{image.stem}__matted.png")


def matte(image: Path, destination: Path | None = None) -> tuple[Path, str]:
    """Cut the subject out ourselves and write an RGBA beside the source.

    Returns the cutout's path and the remover that made it (see image_to_3dlab/matte.py).

    We do this rather than passing `--bg-removal birefnet` because that was measured and
    does nothing: trellis-cli decides "already matted" from the alpha channel's presence,
    the same mistake `has_alpha` used to make, so a Qwen image with its junk alpha sails
    straight through uncut. Handing over a real cutout removes the guess entirely.

    **Never BRIA RMBG**, which this repo's generation pipeline must not load.
    """
    from PIL import Image

    destination = destination or matte_path(image)
    with Image.open(image) as opened:
        cut, model = _rembg_remove(opened.convert("RGB"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    cut.save(destination)
    return destination, model


def build_command(
    image: Path, output: Path, res: int, seed: int, fov: float,
    models: Path = MODELS, cli: Path = CLI, matted: bool = True,
    gss: float = DEFAULT_GSS, gsh: float | None = None,
    shape_only: bool = False,
) -> list[str]:
    """The `trellis-cli` invocation.

    Everything takes `--sv-image`, which crops to the alpha bounding box the way the
    reference preprocess does and synthesizes the gauge camera. An image that is not
    already cut out additionally asks the CLI for BiRefNet matting.

    `--gss` is always passed rather than left to the CLI default, because that default
    (7.5) is the setting that dropped the warrior girl's sword blade.
    """
    # Always `--sv-image`, matted or not: `--pixal3d-weights` is refused without it
    # ("--pixal3d-weights requires --views DIR or --sv-image PATH"), and those weights are
    # the entire reason to use this backend. An unmatted image is handed to BiRefNet by the
    # CLI instead of being pre-cut by us.
    head = [str(cli), "--sv-image", str(image)]
    if not matted:
        head += ["--bg-removal", "birefnet"]
    command = head + [
        "--fov", str(fov),
        "--models", str(models),
        "--seed", str(seed),
        "--res", str(res),
        "--pixal3d-weights", "sv",
        "--gss", str(gss),
    ]
    if gsh is not None:
        command += ["--gsh", str(gsh)]
    if shape_only:
        command.append("--no-texture")
    return command + [str(output)]


def steps_problem(steps: int | None, source: Path = FLOW_SOURCE,
                  cli: Path = CLI) -> str | None:
    """Why `--steps` cannot be honoured, or None when it can.

    An unpatched build ignores `PIXAL3D_STEPS` and quietly runs 12 steps, which would give
    a 27-minute run a label that is a lie. Checked before starting, in seconds.
    """
    if steps is None or steps == DEFAULT_STEPS:
        return None
    if not 1 <= steps <= 50:
        return "--steps must be 1 to 50"
    if not source.is_file() or STEPS_MARKER not in source.read_text():
        return ("trellis-cli is not patched for --steps: run "
                "scripts/patch_pixal3d_steps.py, then rebuild trellis-cli")
    if not cli.is_file() or cli.stat().st_mtime < source.stat().st_mtime:
        return ("trellis-cli is older than the patched flow_runner.cpp: rebuild it with "
                "cmake --build vendor/pixal3d-cpp/build --target trellis-cli")
    return None


def resolve_steps(requested: int | None, source: Path = FLOW_SOURCE,
                  cli: Path = CLI) -> tuple[int, str]:
    """The step count a run will use, and a log line saying why.

    Unset means auto: FAST_STEPS on a patched, rebuilt trellis-cli, otherwise the stock 12
    -- never a refusal, because every install that predates the patch lands here. An
    explicit `--steps` the build cannot honour is refused instead (see steps_problem).
    """
    if requested is None:
        if steps_problem(FAST_STEPS, source, cli) is None:
            return FAST_STEPS, f"steps={FAST_STEPS} (auto)"
        return DEFAULT_STEPS, (f"steps={DEFAULT_STEPS} (auto: this trellis-cli has no steps "
                               "patch; run scripts/patch_pixal3d_steps.py and rebuild for "
                               f"{FAST_STEPS})")
    problem = steps_problem(requested, source, cli)
    if problem:
        raise SystemExit(problem)
    return requested, f"steps={requested}"


def dump_supported(cli: Path = CLI) -> bool:
    """Whether this trellis-cli can save its clean-up input and still write the model.

    Read from the binary itself, not the source: a patched source with a stale build would
    stop after the dump and write no model at all. Upstream's prebuilt downloads never have
    it, so they run exactly as before.
    """
    try:
        return cli.is_file() and DUMP_MARKER in cli.read_bytes()
    except OSError:
        return False


def shape_supported(cli: Path = CLI) -> bool:
    """Whether this trellis-cli can save a shape and repaint a saved one. Read from the
    binary, like `dump_supported`: upstream's prebuilt downloads never have it."""
    try:
        return cli.is_file() and SHAPE_MARKER in cli.read_bytes()
    except OSError:
        return False


def reuse_problem(shape: Path, has_back: bool, has_sides: bool = False) -> str | None:
    """Why `shape` cannot be repainted from these pictures, or None.

    Single-view, two-view and four-view runs frame their pictures differently. The run
    that saved the shape recorded its view mode in `<name>.provenance.json`, or
    `<name>.json` on older runs. Without a record, allow it.
    """
    base = shape.with_name(shape.name.removesuffix(SHAPE_SUFFIX))
    for record in (base.with_suffix(".provenance.json"), base.with_suffix(".json")):
        try:
            source = json.loads(record.read_text())
            parameters = source["parameters"]
            if not isinstance(parameters, dict):
                continue
            views = parameters.get("views")
        except (OSError, ValueError, KeyError, TypeError):
            continue
        break
    else:
        return None   # no record: the original behaviour was to allow it
    if pixal3d_four_views(source):
        if not (has_back and has_sides):
            return f"{shape.name} was built from four views: give --back, --right and --left"
        return None
    if has_sides:
        return f"{shape.name} was built without side pictures: drop --right and --left"
    built_with_back = views == "front + back"
    if built_with_back and not has_back:
        return f"{shape.name} was built from front + back pictures: give --back too"
    if has_back and not built_with_back:
        return f"{shape.name} was built from a front picture only: drop --back"
    return None


def with_dump(command: list[str], dump: Path) -> list[str]:
    """The command with `--dump-post` added; the output GLB stays the last argument."""
    return [*command[:-1], "--dump-post", str(dump), command[-1]]


def rocm_library_path(base: dict[str, str], root: Path | None = None) -> str | None:
    """ROCm's library directory, to put on the loader's path when it is not already there.

    A HIP `trellis-cli` links against ROCm's own `libamdhip64.so` and friends. CMake records
    that path in the binary at build time on most systems, so this is only the safety net for
    one where it did not — without it the process dies at load time with a message about a
    missing library rather than anything about the GPU.
    """
    found = root or _rocm_root()
    if found is None:
        return None
    directory = found / "lib"
    if not directory.is_dir():
        return None
    return None if str(directory) in base.get("LD_LIBRARY_PATH", "").split(":") else directory


def _rocm_root() -> Path | None:
    from image_to_3dlab import host

    return host.rocm_root()


def run_env(steps: int | None, base: dict[str, str] | None = None,
            dump: bool = False, save_shape: Path | None = None,
            load_shape: Path | None = None) -> dict[str, str]:
    """The CLI's environment. `PIXAL3D_STEPS` is set only when asked for, and a stray one
    in the caller's shell is dropped, so the manifest's step count is always the truth.
    `PIXAL3D_DUMP_CONTINUE` likewise: only when this run saves a dump, or `--dump-post`
    would stop before writing the model. The shape variables too: a stray load would
    quietly repaint some other model's shape."""
    env = {k: v for k, v in (os.environ if base is None else base).items()
           if k not in (STEPS_ENV, DUMP_ENV, SHAPE_SAVE_ENV, SHAPE_LOAD_ENV)}
    if steps is not None and steps != DEFAULT_STEPS:
        env[STEPS_ENV] = str(steps)
    if dump:
        env[DUMP_ENV] = "1"
    if load_shape is not None:
        env[SHAPE_LOAD_ENV] = str(load_shape)
    elif save_shape is not None:
        env[SHAPE_SAVE_ENV] = str(save_shape)
    rocm = rocm_library_path(env)
    if rocm is not None:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{rocm}:{existing}" if existing else str(rocm)
    return env


def steps_not_applied(line: str, steps: int | None, seen_override: bool) -> bool:
    """True when a flow has started sampling without announcing the override: the build
    ignored `PIXAL3D_STEPS`, and the run should stop now rather than 20 minutes later."""
    if steps is None or steps == DEFAULT_STEPS or seen_override:
        return False
    return "[flow] [" in line


def kernel_noise(line: str) -> bool:
    """True for ggml's own kernel chatter, on every backend it has.

    Metal names its pipelines `ggml_metal_*`, HIP its kernels `ggml_hip_*`, and CUDA says
    `ggml_cuda_init` and friends. A 6-minute run emits hundreds of these lines, and they
    bury the six `[n/6]` stage banners the progress panel reads, so they are dropped rather
    than printed. Anything else, including a line that merely mentions a kernel, is kept.
    """
    return line.startswith(("ggml_metal", "ggml_hip", "ggml_cuda")) or "loaded kernel" in line


def stage_from_banner(line: str) -> tuple[str, int] | None:
    """Turn a `[n/6] ...` banner into (stage_id, percent), or None.

    Percent is the banner index rather than anything measured: the stages are wildly
    uneven (shape is ~2 minutes, decode ~13 seconds), but a monotonic bar beats none.
    """
    if not line.startswith("[") or "]" not in line:
        return None
    marker = line[1:line.index("]")]
    if "/6" not in marker:
        return None
    try:
        index = int(marker.split("/")[0])
    except ValueError:
        return None
    stage = BANNER_STAGES.get(index)
    if stage is None:
        return None
    return stage, min(99, round(index / 6 * 100))


def readiness(cli: Path = CLI, models: Path = MODELS) -> dict[str, object]:
    """What is missing before a run can start, for the viewer's setup panel."""
    weights = sorted(models.glob("*.gguf")) if models.is_dir() else []
    return {
        "cli_built": cli.is_file(),
        "cli_path": str(cli),
        "models_dir": str(models),
        "weights_present": len(weights),
        "ready": cli.is_file() and len(weights) >= 9,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--res", type=int, choices=(1024,), default=1024)  # --sv-image is 1024-only
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fov", type=float, default=DEFAULT_FOV,
        help="gauge camera FOV in radians for the single-view rig; 0.349 is 20 degrees",
    )
    parser.add_argument(
        "--gss", type=float, default=DEFAULT_GSS,
        help="structure guidance strength; 10 recovers thin props the CLI default of 7.5 drops",
    )
    parser.add_argument(
        "--gsh", type=float, default=None,
        help="shape guidance strength; left to the runtime default when unset",
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help=f"sampling steps per flow. Default: {FAST_STEPS} when trellis-cli is patched "
             f"(scripts/patch_pixal3d_steps.py + rebuild), else {DEFAULT_STEPS}. An explicit "
             "value the build cannot honour is refused",
    )
    parser.add_argument(
        "--matte", dest="matte", action="store_true", default=None,
        help="force background removal even if the image looks cut out already",
    )
    parser.add_argument(
        "--no-matte", dest="matte", action="store_false",
        help="never matte; use the image exactly as given (u2net can eat thin structures)",
    )
    parser.add_argument(
        "--back", type=Path, default=None,
        help="a picture of the back (scripts/make_back_view.py draws one): builds from front "
             "and back with the multi-view weights, and Finish paints from both",
    )
    parser.add_argument("--right", type=Path, default=None,
                        help="a picture of the subject's right side; with --left and --back the model "
                             "is built from four views and Finish paints the sides too")
    parser.add_argument("--left", type=Path, default=None,
                        help="a picture of the subject's left side, with --right and --back")
    parser.add_argument("--sides-paint", choices=SIDES_PAINT, default="all",
                        help="how Finish paints from the side pictures: all (default; real side photos, a "
                             "vehicle's doors and lettering), safe (a figure's sides drawn by "
                             "make_side_views.py: only the ears, side hair, arms, hands and legs, never the "
                             "face or the body between the neck and the hands, where a drawn eye or hand "
                             "never sits exactly where the model has it) or none (they only shape the model)")
    parser.add_argument("--sides-shape-only", action="store_const", const="none", dest="sides_paint",
                        help="the same as --sides-paint none")
    parser.add_argument("--pixel-match", action="store_true",
                        help="let Finish paint a four-view build from its pictures (Pixel Match). Off by "
                             "default for four views, where the paint can drift around a face; front and "
                             "back always have it. retopo_repaint.py --pixel-match does the same later")
    parser.add_argument("--models", type=Path, default=None,
                        help="weights folder (default: single-view, or multi-view with --back)")
    parser.add_argument("--cli", type=Path, default=CLI)
    parser.add_argument(
        "--reuse-shape", type=Path, default=None,
        help="a saved <run>.shape.bin: skip building a shape and paint that one from these "
             "pictures (same pose, same front/back setup as the run that saved it). Same "
             "mesh and UVs, so the new paint is a skin for the old model",
    )
    parser.add_argument(
        "--shape-only", action="store_true",
        help="build the grey 3D geometry only (skips texture flow and baking) and save "
             "<output>.shape.bin so Paint can texture the exact same shape later",
    )
    return parser.parse_args(argv)


def read_dump_mesh(dump: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the clean remeshed surface from trellis-cli's post-process dump."""
    with dump.open("rb") as handle:
        header = handle.read(16)
        if len(header) < 16:
            raise ValueError(f"{dump.name} is too short for a clean-up dump")
        vertices, faces, _voxels, _res = np.frombuffer(header, "<i4")
        if vertices <= 0 or faces <= 0:
            raise ValueError(f"{dump.name} holds no mesh (V={vertices} F={faces})")
        points = np.fromfile(handle, "<f4", int(vertices) * 3)
        triangles = np.fromfile(handle, "<i4", int(faces) * 3)
    if points.size != vertices * 3 or triangles.size != faces * 3:
        raise ValueError(f"{dump.name} was not written completely")
    triangles = triangles.reshape(-1, 3)
    if triangles.min() < 0 or triangles.max() >= vertices:
        raise ValueError(f"{dump.name} has faces pointing past its vertices")
    return points.reshape(-1, 3), triangles


def _bounds(points: np.ndarray) -> np.ndarray:
    return np.array([points.min(0), points.max(0)])


def dump_frame(points: np.ndarray, raw_bounds: np.ndarray) -> np.ndarray | None:
    """Return the rotation aligning the dump mesh to the raw GLB bounds, or None."""
    from image_to_3dlab.pixal3d_native import frame_problem

    best, best_miss = None, None
    size = float(np.ptp(raw_bounds, axis=0).max()) or 1.0
    for turn in DUMP_TO_RAW.values():
        moved = _bounds(points @ turn.T)
        if frame_problem(raw_bounds, moved) is not None:
            continue
        miss = float(np.abs(raw_bounds - moved).max()) / size
        if best_miss is None or miss < best_miss:
            best, best_miss = turn, miss
    return best


def drop_specks(points: np.ndarray, triangles: np.ndarray,
                fraction: float = SPECK_FRACTION) -> tuple[np.ndarray, np.ndarray]:
    """Drop connected components smaller than `fraction` of the largest component."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    count = len(points)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])), shape=(count, count))
    _, label = connected_components(graph, directed=False)
    piece = label[triangles[:, 0]]
    sizes = np.bincount(piece)
    keep = sizes[piece] >= fraction * sizes.max()
    kept = triangles[keep]
    used, new_index = np.unique(kept, return_inverse=True)
    return points[used], new_index.reshape(-1, 3).astype(np.int32)


def cut_grey_glb(path: Path, faces: int = GREY_FACES) -> int:
    """Fallback decimation for an unpatched trellis-cli without `--dump-post`."""
    import fast_simplification
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    if len(mesh.faces) > faces:
        verts, tris = fast_simplification.simplify(
            np.asarray(mesh.vertices, np.float32),
            np.asarray(mesh.faces, np.int32),
            target_count=faces,
        )
        mesh = trimesh.Trimesh(verts, tris, process=False)
    partial = path.with_name(path.name + ".clean")
    mesh.export(partial, file_type="glb")
    partial.replace(path)
    return len(mesh.faces)


def clean_grey(dump: Path, raw: Path, faces: int = GREY_FACES) -> int | None:
    """Replace the raw grey GLB at `raw` with trellis-cli's remeshed surface cut to `faces`."""
    import fast_simplification
    import trimesh

    try:
        points, triangles = read_dump_mesh(dump)
    except (OSError, ValueError) as error:
        print(f"[pixal3d] note: clean grey model not made ({error})", flush=True)
        return None
    raw_mesh = trimesh.load(raw, force="mesh", process=False)
    turn = dump_frame(points, _bounds(np.asarray(raw_mesh.vertices)))
    if turn is None:
        print("[pixal3d] note: clean grey model not made (bounds did not match raw mesh)",
              flush=True)
        return None
    if len(triangles) > faces:
        points, triangles = fast_simplification.simplify(
            points.astype(np.float32), triangles.astype(np.int32), target_count=faces)
    points, triangles = drop_specks(np.asarray(points), np.asarray(triangles))
    mesh = trimesh.Trimesh(np.asarray(points, np.float64) @ turn.T, triangles, process=False)
    partial = raw.with_name(raw.name + ".clean")
    mesh.export(partial, file_type="glb")
    partial.replace(raw)
    return len(mesh.faces)


def main() -> int:
    args = parse_args()

    if args.shape_only and args.reuse_shape is not None:
        raise SystemExit("--shape-only and --reuse-shape cannot be used together")
    problem = views_problem(args.back, args.right, args.left)
    if problem:
        raise SystemExit(problem)
    for picture in (args.image, args.back, args.right, args.left, args.reuse_shape):
        if picture is not None and not picture.is_file():
            raise SystemExit(f"not found: {picture}")
    if args.reuse_shape is not None and not shape_supported(args.cli):
        raise SystemExit("this trellis-cli cannot repaint a saved shape. Re-apply "
                         "scripts/patch_pixal3d_shape_reuse.py and rebuild")
    if args.reuse_shape is not None:
        problem = reuse_problem(args.reuse_shape, args.back is not None, has_sides=args.right is not None)
        if problem:
            raise SystemExit(problem)
    if args.back is not None:
        args.models = args.models or MV_MODELS
        state = multiview_readiness(args.cli, args.models)
        if not state["ready"]:
            raise SystemExit(
                f"front + back needs the multi-view weights ({state['missing'] or 'trellis-cli'}"
                " missing). Run: python scripts/bootstrap_pixal3d.py --multiview  (5.9 GB)")
    else:
        args.models = args.models or MODELS
        state = readiness(args.cli, args.models)
        if not state["ready"]:
            raise SystemExit(
                f"pixal3d.cpp is not ready: {state}. Run scripts/bootstrap_pixal3d.py"
            )

    steps, steps_note = resolve_steps(args.steps, cli=args.cli)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # `trellis-cli` is launched from its own tree so it can find its Metal library, which
    # means a relative input or output path would resolve against *that* directory and the
    # run dies at once with "can't fopen". Absolute paths are the only safe thing to pass.
    # Resolved *before* matting, so the cutout is written beside the real source and the
    # path handed to the CLI is absolute whichever branch produced it.
    args.image = args.image.resolve()
    args.output = args.output.resolve()

    image = args.image
    matted = has_alpha(image)
    matted_here = False
    used_matte = None
    # `--matte` / `--no-matte` override the detection; by default it decides. Left to
    # itself, an image that is already cut out keeps its own matte, and anything else --
    # every picture the Generate Image tab makes included -- gets one.
    if args.matte is False:
        print("[pixal3d] --no-matte: using the image exactly as given", flush=True)
    elif args.matte or not matted:
        print(f"[pixal3d] matting with {matte_model()}", flush=True)
        image, used_matte = matte(image)
        if fallback_note(used_matte):
            print(f"[pixal3d] note: {fallback_note(used_matte)}", flush=True)
        matted = True
        matted_here = True
        print(f"[pixal3d] matted image: {image}", flush=True)

    started = time.time()
    if args.back is not None:
        from PIL import Image

        back = args.back.resolve()

        def cut_out(picture: Path, side: str):
            """The picture as RGBA: its own matte if it has one, else one made beside the output."""
            with Image.open(picture) as opened:
                if has_alpha(picture):
                    return opened.convert("RGBA")
            path, _ = matte(picture, args.output.with_name(f"{args.output.stem}__{side}_matted.png"))
            return Image.open(path).convert("RGBA")

        with Image.open(image) as opened:
            cuts = {"front": opened.convert("RGBA")}
        cuts["back"] = cut_out(back, "back")
        if args.right is not None:
            cuts["right"] = cut_out(args.right.resolve(), "right")
            cuts["left"] = cut_out(args.left.resolve(), "left")
        model_views = args.output.with_suffix(".mvinput")
        write_views(cuts, model_views, args.output.with_suffix(".svviews"), sides_paint=args.sides_paint,
                    pixel_match=True if args.pixel_match else None)
        if args.right is not None and not args.pixel_match:
            print("[pixal3d] four views: Finish leaves Pixel Match off for this model (the paint can "
                  "drift); --pixel-match here or in retopo_repaint.py turns it on", flush=True)
        command = build_multiview_command(model_views, args.output, args.res, args.seed,
                                          args.models, args.cli, args.gss, args.gsh,
                                          shape_only=args.shape_only)
        print(f"[pixal3d] {' + '.join(side for side in SIDE_ORDER if side in cuts)}: "
              f"{image.name} + {back.name}", flush=True)
    else:
        command = build_command(
            image, args.output, args.res, args.seed, args.fov,
            args.models, args.cli, matted, args.gss, args.gsh,
            shape_only=args.shape_only,
        )
    print(f"[pixal3d] res={args.res} seed={args.seed} gss={args.gss} matted={matted}"
          f"{' shape_only=True' if args.shape_only else ''}",
          flush=True)
    print(f"[pixal3d] {steps_note}", flush=True)

    dump = args.output.with_suffix(DUMP_SUFFIX) if (not args.shape_only and dump_supported(args.cli)) else None
    grey_dump = (args.output.with_name(args.output.stem + GREY_DUMP_SUFFIX)
                 if (args.shape_only and dump_supported(args.cli)) else None)
    active_dump = dump or grey_dump
    if active_dump is not None:
        command = with_dump(command, active_dump)
    load_shape = args.reuse_shape.resolve() if args.reuse_shape is not None else None
    save_shape = (args.output.with_suffix(SHAPE_SUFFIX)
                  if load_shape is None and shape_supported(args.cli) else None)
    if load_shape is not None:
        print(f"[pixal3d] repainting the saved shape {load_shape.name}", flush=True)
    process = subprocess.Popen(
        command, cwd=str(PIXAL3D_ROOT), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
        env=run_env(steps, dump=active_dump is not None, save_shape=save_shape, load_shape=load_shape),
    )
    assert process.stdout is not None
    seen_override = False
    for raw in process.stdout:
        line = raw.rstrip("\n")
        seen_override = seen_override or f"{STEPS_ENV}=" in line
        if steps_not_applied(line, steps, seen_override):
            process.kill()
            raise SystemExit(f"trellis-cli ignored {STEPS_ENV}; stopped before wasting "
                             "the run. Re-apply scripts/patch_pixal3d_steps.py and rebuild")
        if not kernel_noise(line):
            print(line, flush=True)
    code = process.wait()
    if code != 0:
        raise SystemExit(f"trellis-cli exited with code {code}")
    if not args.output.is_file():
        raise SystemExit(f"trellis-cli exited 0 without writing {args.output}")
    if args.shape_only:
        cleaned_faces = None
        if grey_dump is not None and grey_dump.is_file():
            try:
                cleaned_faces = clean_grey(grey_dump, args.output, faces=GREY_FACES)
            finally:
                grey_dump.unlink(missing_ok=True)
        if cleaned_faces is None:
            cleaned_faces = cut_grey_glb(args.output, faces=GREY_FACES)
        print(f"[pixal3d] grey shape GLB ready: {cleaned_faces:,} triangles", flush=True)
    set_glb_generator(args.output)   # the manifest below hashes the file that ships
    face_front(args.output)
    added = store_views(args.output)   # after the turn, so the stored cameras are the turned ones
    if added is not None:
        print(f"[pixal3d] cameras and pictures stored in the GLB (+{added:.1f} MB)", flush=True)

    seconds = time.time() - started
    record = manifest(args.image, args.output, res=args.res, seed=args.seed, fov=args.fov,
                      gss=args.gss, gsh=args.gsh, matted=matted, matted_here=matted_here,
                      matte_model=used_matte,
                      seconds=seconds, steps=steps, shape_only=args.shape_only)
    if args.back is not None:
        record["back_input"] = {"path": str(args.back), "sha256": sha256_file(args.back)}
        for side in ("right", "left"):
            picture = getattr(args, side)
            if picture is not None:
                record[f"{side}_input"] = {"path": str(picture), "sha256": sha256_file(picture)}
        record["parameters"]["views"] = "four views" if args.right is not None else "front + back"
    if save_shape is not None and save_shape.is_file():
        record["shape"] = save_shape.name
    if load_shape is not None:
        record["reused_shape"] = {"path": str(load_shape), "sha256": sha256_file(load_shape)}
    if dump is not None and dump.is_file():
        record["post_dump"] = dump.name
    elif dump is not None:
        print("[pixal3d] note: no clean-up dump was written; Finish will use its classic route",
              flush=True)
    record_path = write_provenance(args.output.with_name(f"{args.output.stem}.provenance.json"), record)

    size = args.output.stat().st_size / 1048576
    print(f"[pixal3d] done in {seconds:.0f}s -> {args.output} "
          f"({size:.1f} MB); manifest {record_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
