"""Run one backend's weight download, and report honestly on how it is going.

`AGENTS.md` forbids fetching weights before the user has confirmed which pipeline and
which route. The Setup & Status page is where they confirm; this is what runs afterwards.

**Progress is measured, not parsed.** `huggingface_hub` draws tqdm bars with carriage
returns and ANSI escapes, which pipe into a browser as garbage, and each backend's
bootstrap prints something different anyway. Instead the target directory is polled and
compared against the size the catalogue already knows, which gives one progress mechanism
for all three backends, survives a resumed download, and does not care what the tool
prints. The log is kept alongside, stripped of escape codes, for diagnosis.

**Three signals, because one is not enough.** Directory growth says whether bytes are
arriving; the process exit code says whether it worked; the log tail says why it did not.
A download that has grown by nothing for `STALL_SECONDS` is reported as stalled rather
than left to look like slow progress, which is the failure people actually hit.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "viewer"))
sys.path.insert(0, str(REPO))

from backend_catalog import (
    AMD,
    APPLE,
    BY_ID,
    HF_HUB_DIR,
    NVIDIA,
    Backend,
    human_bytes,
)

from image_to_3dlab import processes

POLL_SECONDS = 2.0
STALL_SECONDS = 90.0
ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\r")
TERMINAL = {"done", "error", "cancelled"}

# How each backend is installed. Kept here rather than in the catalogue because the
# catalogue describes *what* a backend needs and this describes *how* to get it; the
# viewer shows the first to everyone and only ever runs the second on request.
COMMANDS: dict[str, list[str]] = {
    "trellis": [sys.executable, str(REPO / "scripts" / "bootstrap_trellis_space_macos.py")],
    "pixal3d": [sys.executable, str(REPO / "scripts" / "bootstrap_pixal3d.py"), "--yes"],
    "sf3d": [sys.executable, str(REPO / "scripts" / "bootstrap_sf3d.py"), "--yes"],
    # Both venvs (uv sync, if missing) and then the default route's weights. Weights alone
    # left the paint venv unbuilt: "done", yet still "not installed" (issue #97).
    "hunyuan_xiong": [sys.executable, str(REPO / "scripts" / "bootstrap_hunyuan_xiong.py"),
                      "--yes"],
    # --yes because the browser already asked. The confirmation AGENTS.md requires is the
    # Setup & Status dialog; asking again on a stdin nobody is attached to would hang.
    "qwen-image": [sys.executable, str(REPO / "scripts" / "bootstrap_qwen_image.py"),
                   "--yes"],
    "flux-image": [sys.executable, str(REPO / "scripts" / "bootstrap_flux_image.py"), "--yes"],
    "flux-image-light": [sys.executable, str(REPO / "scripts" / "bootstrap_flux_image.py"),
                         "--light", "--yes"],
    "matte": [sys.executable, str(REPO / "scripts" / "bootstrap_matte.py"), "--yes"],
    "upscaler": [sys.executable, str(REPO / "scripts" / "bootstrap_upscaler.py"), "--yes"],
    "autorig": [sys.executable, str(REPO / "scripts" / "bootstrap_autorig.py"), "--yes"],
    "sampart3d": [sys.executable, str(REPO / "scripts" / "bootstrap_sampart3d.py"), "--yes"],
    "front-back": [sys.executable, str(REPO / "scripts" / "bootstrap_front_back.py"), "--yes"],
    "ultra-detail": [sys.executable, str(REPO / "scripts" / "bootstrap_ultra_detail.py"), "--yes"],
    "ultra-detail-fast": [sys.executable, str(REPO / "scripts" / "bootstrap_ultra_detail.py"),
                          "--mode", "fast", "--yes"],
    # NVIDIA-only: Tencent's own Hunyuan3D-2.1, built for CUDA. The catalogue marks it
    # unsupported everywhere else, so start() refuses before this runs on a Mac.
    "hunyuan-cuda": [sys.executable, str(REPO / "scripts" / "bootstrap_hunyuan_cuda.py"),
                     "--yes"],
    # AMD-only: the same upstream commit, compiled with hipcc instead of nvcc. It is a
    # separate route rather than a per-host override because the weights land in
    # vendor/hunyuan-rocm/ and a machine with both cards keeps both installs.
    "hunyuan-rocm": [sys.executable, str(REPO / "scripts" / "bootstrap_hunyuan_rocm.py"),
                     "--yes"],
}

# Where a route installs differently per machine, the machine's own command wins. TRELLIS.2
# on NVIDIA is Microsoft's code built for CUDA, not the Metal port; --yes because the
# Setup & Status dialog has already named the route and its ~15 GB.
HOST_COMMANDS: dict[tuple[str, str], list[str]] = {
    ("trellis", NVIDIA): [sys.executable, str(REPO / "scripts" / "bootstrap_trellis_cuda.py"),
                          "--yes"],
    # SF3D installs into this interpreter on a Mac and into a venv of its own on AMD,
    # because its pins break the shared environment. One id, two installers.
    ("sf3d", AMD): [sys.executable, str(REPO / "scripts" / "bootstrap_sf3d_rocm.py"),
                    "--yes"],
    # TRELLIS.2 on AMD is Microsoft's own checkout built with HIP, like the NVIDIA entry
    # above. Without this the Setup page falls back to COMMANDS["trellis"], which is the
    # Metal port -- and that script refuses a machine that is not a Mac, so the button
    # either failed minutes in or, before the check existed, built nothing usable.
    ("trellis", AMD): [sys.executable, str(REPO / "scripts" / "bootstrap_trellis_rocm.py"),
                       "--yes"],
}


def _this_host() -> str:
    # Through the module, so a test that pretends to be another machine reaches this too.
    import backend_catalog

    return backend_catalog.host_platform()


def command_for(backend_id: str, host: str | None = None,
                rebuild: bool = False) -> list[str] | None:
    """The command that sets this backend up (or rebuilds it) on this machine, or None.

    A finished Mac TRELLIS build is not run again: that bootstrap fetches nothing and
    dies on patches it already applied. The button downloads the weights instead, and
    passes ``--yes`` because the Setup page has already asked.
    """
    if rebuild:
        return REBUILDS.get(backend_id)
    here = host or _this_host()
    command = HOST_COMMANDS.get((backend_id, here), COMMANDS.get(backend_id))
    if command is None:
        return None
    command = list(command)
    if (backend_id == "trellis" and here == APPLE
            and BY_ID["trellis"].built_on(here)):
        command += ["--weights-only", "--yes"]
    return command


def building_label(backend_id: str, host: str | None = None) -> str:
    """What a setup with no bytes to measure is doing, for the progress line."""
    here = host or _this_host()
    if (backend_id, here) in HOST_COMMANDS or backend_id == "hunyuan-cuda":
        if here == AMD:
            return "building the ROCm version"
        return "building the CUDA version"
    return "building the Metal port"


# Recompiling an installed build so it picks up this repo's patches (Pixal3D's 8-step
# default needs scripts/patch_pixal3d_steps.py compiled in). Downloads nothing, so it
# needs no size confirmation; without it, picking up a patch meant opening Terminal.
REBUILDS: dict[str, list[str]] = {
    "pixal3d": [sys.executable, str(REPO / "scripts" / "bootstrap_pixal3d.py"),
                "--build-only", "--rebuild", "--yes"],
}
REBUILD_MINUTES = 5


# Our own NVIDIA download (scripts/bootstrap_pixal3d.py PREBUILTS), for the Rebuild question.
NEW_BUILD_SIZE = "about 900 MB"


def _pixal3d_paths(source: Path | None, cli: Path | None) -> tuple[Path, Path]:
    sys.path.insert(0, str(REPO / "scripts"))
    import pixal3d_generate

    return source or pixal3d_generate.FLOW_SOURCE, cli or pixal3d_generate.CLI


def rebuild_download(backend_id: str, source: Path | None = None,
                     cli: Path | None = None) -> str | None:
    """What a Rebuild downloads, or None when it only recompiles.

    A build with no source tree beside it is a prebuilt download. Rebuild swaps it for the
    pinned release when it is older than that release — upstream's (no post-replay), or ours
    from before r2, whose `post-replay` exits 1 on Windows (issue #192). The rule is
    bootstrap_pixal3d.build_stale, so Setup and Rebuild cannot disagree about it.
    """
    if backend_id not in REBUILDS:
        return None
    source, cli = _pixal3d_paths(source, cli)
    if not cli.is_file() or source.is_file():
        return None
    sys.path.insert(0, str(REPO / "scripts"))
    import bootstrap_pixal3d

    return NEW_BUILD_SIZE if bootstrap_pixal3d.build_stale(cli.parent) else None


def also_fetches(backend_id: str) -> list[dict[str, str]]:
    """What a backend's setup downloads beyond its listed weights, said before the yes
    (AGENTS.md: name it, its size, where from and its licence). Each: what, from, size, licence.

    The picture engines share one prebuilt stable-diffusion.cpp, fetched when it is missing
    or older than the pinned release. Front + back fetches Qwen's vision projector when Qwen
    is the only engine set up and nothing can draw a back yet."""
    sys.path.insert(0, str(REPO / "scripts"))
    extra: list[dict[str, str]] = []
    if backend_id in {"flux-image", "flux-image-light", "qwen-image"}:
        import bootstrap_qwen_image as sdcpp

        build = sdcpp.BUILDS.get(sdcpp.target())
        if build and (not sdcpp.binary_present() or sdcpp.binary_stale()):
            release = sdcpp.PINNED.get(sdcpp.target(), "latest")
            extra.append({"what": f"stable-diffusion.cpp picture engine, {build.route} ({release})",
                          "from": f"https://github.com/leejet/stable-diffusion.cpp/releases/tag/{release}",
                          "size": build.size, "licence": "MIT"})
    elif backend_id == "front-back":
        import bootstrap_front_back as front_back

        if front_back.needs_vision():
            repo, filename, size = front_back.qwen.VISION
            extra.append({"what": f"Qwen3-VL vision projector ({filename}), so Qwen-Image can draw backs",
                          "from": f"https://huggingface.co/{repo}", "size": f"{size:.2f} GB",
                          "licence": "Qwen Research License"})
    return extra


def rebuild_reason(backend_id: str, source: Path | None = None,
                   cli: Path | None = None) -> str | None:
    """Why this backend's build should be recompiled (or, for an older prebuilt, replaced),
    or None when it is fine as it is.

    No trellis-cli means nothing is installed yet (the Set up button covers that).
    """
    if backend_id not in REBUILDS:
        return None
    source, cli = _pixal3d_paths(source, cli)
    if rebuild_download(backend_id, source, cli):
        return ("An older download than the one this version pins: it swaps in the new "
                f"Finish, 8 sampling steps and the Windows clean-up fix ({NEW_BUILD_SIZE}).")
    if not cli.is_file() or not source.is_file():
        return None
    sys.path.insert(0, str(REPO / "scripts"))
    import pixal3d_generate

    problem = pixal3d_generate.steps_problem(pixal3d_generate.FAST_STEPS, source, cli)
    if problem is None and not pixal3d_generate.shape_supported(cli):
        # Built before skins: its models keep no shape, so none can take a new skin.
        return "this build cannot keep a model's shape for new skins: rebuild to add it"
    return problem


def strip_ansi(line: str) -> str:
    """Terminal output made readable in a browser.

    Progress bars redraw with carriage returns, so the last segment of a `\\r`-split line
    is the only current one; everything before it is a frame nobody needs to see again.
    """
    return ANSI.sub("\n", line).strip().split("\n")[-1].strip()


def rate_and_eta(
    samples: list[tuple[float, int]], remaining: int,
) -> tuple[float | None, float | None]:
    """Bytes per second over the sample window, and seconds left at that rate.

    Measured across the window rather than since the start, so pausing early does not
    depress the estimate for the rest of the run.
    """
    if len(samples) < 2:
        return None, None
    (t0, b0), (t1, b1) = samples[0], samples[-1]
    seconds = t1 - t0
    grown = b1 - b0
    if seconds <= 0 or grown <= 0:
        return 0.0, None
    rate = grown / seconds
    return rate, (remaining / rate if remaining > 0 else 0.0)


def is_stalled(present: int, idle_seconds: float) -> bool:
    """No growth for the stall window, once weights have started to arrive.

    Before the first byte, setup may be fetching or building something that is not a
    weight (Pixal3D pulls a 674 MB build first), and on a slow line that alone outlasts
    the window.
    """
    return present > 0 and idle_seconds > STALL_SECONDS


def describe_progress(
    backend: Backend, present: int, rate: float | None, eta: float | None, stalled: bool,
    step: str | None = None, fetched: int | None = None,
) -> dict[str, Any]:
    """The progress line. `step` is setup's latest log line, shown until this setup has
    fetched something, because "0 B of 8.4 GB" during a build download reads as stuck.
    `fetched` is what this run downloaded; files another route left (the shared background
    remover) are counted in `present` but say nothing about this setup's progress."""
    expected = backend.bytes_expected
    percent = 0 if expected <= 0 else max(0, min(99, round(present / expected * 100)))
    if (present if fetched is None else fetched) == 0 and step:
        detail = step
    elif stalled:
        detail = f"stalled — no new data for {int(STALL_SECONDS)}s ({human_bytes(present)} so far)"
    elif rate:
        eta_text = f" · ~{int(eta // 60)} min left" if eta and eta > 60 else (
            f" · ~{int(eta)}s left" if eta else "")
        detail = (f"{human_bytes(present)} of {human_bytes(expected)}"
                  f" · {human_bytes(int(rate))}/s{eta_text}")
    else:
        detail = f"{human_bytes(present)} of {human_bytes(expected)}"
    return {"phase": "downloading", "overall_pct": percent, "detail": detail,
            "bytes_present": present, "stalled": stalled}


class DownloadRun:
    """One bootstrap subprocess, with the SSE surface the other job types use."""

    def __init__(self, backend: Backend, rebuild: bool = False):
        self.backend = backend
        self.rebuild = rebuild
        self.downloads = rebuild_download(backend.id) if rebuild else None
        self.command = command_for(backend.id, rebuild=rebuild)
        self.status = "queued"
        self.started = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.condition = threading.Condition()
        self.process: subprocess.Popen[bytes] | None = None
        self.cancelled = False
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", backend.id) or "setup"
        self.directory = REPO / "output" / ".setup" / safe
        self.log: deque[str] = deque(maxlen=400)

    def emit(self, event: dict[str, Any]) -> None:
        payload = {"elapsed_seconds": round(time.monotonic() - self.started, 1), **event}
        with self.condition:
            self.events.append(payload)
            self.condition.notify_all()

    def bytes_present(self) -> int:
        return sum(w.state()[1] for w in self.backend.weights)


DOWNLOADS: dict[str, DownloadRun] = {}
LOCK = threading.Lock()


def active() -> DownloadRun | None:
    # A copy of the list: every start asks this, each on its own thread, and a dict that
    # another request adds a download to must not be the one being read.
    return next((r for r in list(DOWNLOADS.values()) if r.status not in TERMINAL), None)


def running_payload() -> dict[str, Any] | None:
    """The setup in progress, so a Setup page loaded mid-run can reattach to it."""
    run = active()
    if run is None:
        return None
    return {"backend": run.backend.id, "rebuild": run.rebuild,
            "events_url": f"/api/setup/{run.backend.id}/events"}


def start(backend_id: str, rebuild: bool = False) -> DownloadRun:  # Come get some.
    backend = BY_ID.get(backend_id)
    if backend is None:
        raise KeyError(f"unknown backend: {backend_id}")
    if command_for(backend_id, rebuild=rebuild) is None:
        raise RuntimeError(f"{backend.label} has no automated "
                           f"{'rebuild' if rebuild else 'setup'} yet")
    # Checked here rather than only in the browser, because the API is the thing that
    # spends someone's bandwidth and an unsupported machine cannot finish the job.
    if not backend.runs_here():
        # The catalogue's own note: it also covers a Mac that is the right kind but too old.
        raise RuntimeError(f"{backend._platform_note()} Nothing has been downloaded.")
    with LOCK:
        if active() is not None:
            raise RuntimeError("a download is already running")
        run = DownloadRun(backend, rebuild)
        DOWNLOADS[backend_id] = run
    try:
        threading.Thread(target=_run, args=(run,), daemon=True,
                         name=f"download-{backend_id}").start()
    except RuntimeError as exc:   # no thread could start: end the run so it stops holding the slot
        run.status = "error"
        run.emit({"phase": "error", "overall_pct": 0, "detail": f"cannot start: {exc}"})
        raise
    return run


def cancel(backend_id: str) -> None:
    run = DOWNLOADS.get(backend_id)
    if run is None or run.status in TERMINAL:
        raise RuntimeError("no download is running for that backend")
    run.cancelled = True
    if run.process is not None and run.process.poll() is None:
        processes.terminate_group(run.process.pid)


def remove(backend_id: str) -> dict[str, Any]:
    """Delete one backend's weights from disk.

    Deliberately separate from cancelling. A cancelled download leaves partial files that
    Hugging Face resumes from, so throwing them away automatically would turn a pause into
    a restart; someone who wants the space back, or who has a corrupt download to clear,
    asks for that explicitly.

    Only paths the catalogue declares are touched, and only inside the repository or the
    Hugging Face cache, so a bad entry cannot make this delete something else.
    """
    backend = BY_ID.get(backend_id)
    if backend is None:
        raise KeyError(f"unknown backend: {backend_id}")
    run = DOWNLOADS.get(backend_id)
    if run is not None and run.status not in TERMINAL:
        raise RuntimeError("that backend is downloading right now; cancel it first")

    from backend_catalog import is_shared

    freed, removed = 0, []
    for weight in backend.weights:
        if is_shared(backend, weight):
            continue  # another route uses it too (the background remover)
        path = weight.path.resolve()
        if not _inside_known_roots(path):
            raise RuntimeError(f"refusing to delete outside the repo, cache or configured models folder: {path}")
        if weight.pattern is not None:
            # One file in a folder another download owns: its snapshot link and the blob
            # behind it go, the folder and everything else in it stay.
            for item in weight.files():
                target = item.resolve()
                if not _inside_known_roots(target):
                    raise RuntimeError(f"refusing to delete outside the repo, cache or configured models folder: {target}")
                if target.is_file():
                    freed += target.stat().st_size
                    target.unlink()
                item.unlink(missing_ok=True)
                removed.append(str(item))
            continue
        if path.is_file():
            # A single-file model (BiRefNet-lite) shares its folder with u2net: remove the
            # file, never the folder.
            freed += path.stat().st_size
            path.unlink()
            removed.append(str(path))
            continue
        if not path.is_dir():
            continue
        from backend_catalog import _dir_state
        freed += _dir_state(path)[1]
        shutil.rmtree(path)
        removed.append(str(path))
    return {"backend": backend_id, "freed_bytes": freed,
            "freed": human_bytes(freed), "removed": removed}


def _inside_known_roots(path: Path) -> bool:
    from image_to_3dlab import models_home
    from image_to_3dlab.matte import model_home

    # rembg's model folder too, for the background remover's single file.
    roots = [REPO.resolve(), HF_HUB_DIR.resolve(), model_home().resolve()]
    chosen = models_home.chosen(repo=REPO)
    if chosen is not None:
        roots.append(chosen.resolve())
    path = path.resolve()
    return any(root == path or root in path.parents for root in roots)


def status_payload(run: DownloadRun) -> dict[str, Any]:
    return {
        "backend": run.backend.id,
        "status": run.status,
        "last_event": run.events[-1] if run.events else None,
        "log_tail": "\n".join(run.log)[-4000:],
    }


def _missing_executable(program: str) -> str | None:
    """Why a command cannot start, said in words, before the OS says it in error codes.

    `Popen` on a path that is not there raises `FileNotFoundError`, whose message reaches
    the browser as "[Errno 2] No such file or directory" -- or, reported for real from a
    Windows machine, "[WinError 2] The system cannot find the file specified". Neither says
    which file or what to do about it. Checked first, it can.
    """
    if shutil.which(program) or Path(program).exists():
        return None
    path = Path(program)
    venv = next((parent for parent in path.parents if parent.name == ".venv"), None)
    if venv is not None:
        return (f"the Python environment at {venv} has not been created yet. "
                f"Run `uv sync` in {venv.parent}, then try again.")
    return f"`{program}` is not installed, or not on this machine's PATH."


def _run(run: DownloadRun) -> None:
    run.status = "running"
    missing = _missing_executable(run.command[0])
    if missing is not None:
        run.status = "error"
        run.emit({"phase": "error", "overall_pct": 0, "detail": f"cannot start: {missing}"})
        return
    run.emit({"phase": "queued", "overall_pct": 0,
              "detail": f"starting · downloading the new build, {run.downloads}" if run.downloads else
                        "starting the rebuild · nothing to download" if run.rebuild else
                        f"starting · {human_bytes(run.backend.bytes_expected)} expected"})
    stop = threading.Event()
    if measures_bytes(run):
        threading.Thread(target=_watch_size, args=(run, stop), daemon=True).start()
    else:
        threading.Thread(target=_watch_elapsed, args=(run, stop), daemon=True).start()
    try:
        run.process = subprocess.Popen(
            run.command, cwd=str(REPO),
            # The bars are unreadable in a browser and the size watcher is the real
            # progress signal, so ask the downloader not to draw them at all.
            env=processes.child_env(HF_HUB_DISABLE_PROGRESS_BARS="1"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
            # Its own process group, so cancelling kills the downloader's children too.
            **processes.group_popen_kwargs(),
        )
        run.directory.mkdir(parents=True, exist_ok=True)
        run.directory.joinpath("pid").write_text(
            processes.pid_record(run.process.pid), encoding="utf-8")
        assert run.process.stdout is not None
        for raw in run.process.stdout:
            line = strip_ansi(raw.decode("utf-8", errors="replace"))
            if line:
                run.log.append(line)
                run.emit({"phase": "log", "log": line})
        code = run.process.wait()
    except Exception as exc:
        stop.set()
        proc = run.process     # stop and reap the downloader before the status turns terminal
        if proc is not None and proc.poll() is None:
            warning = processes.stop_and_reap(proc, grace=5)
            if warning:
                run.log.append(f"cleanup warning: {warning}")
        run.status = "error"
        run.emit({"phase": "error", "detail": str(exc)})
        return
    finally:
        stop.set()
        # A run that failed after the downloader launched must not leave it running: stop it,
        # and reap it, before the run's state is set and the slot freed.
        proc = run.process
        if proc is not None and proc.poll() is None:
            warning = processes.stop_and_reap(proc, grace=5)
            if warning:
                run.log.append(f"cleanup warning: {warning}")
        try:
            run.directory.joinpath("pid").unlink(missing_ok=True)
        except Exception as cleanup_exc:
            run.log.append(f"cleanup warning: {cleanup_exc}")

    present = run.bytes_present()
    if run.cancelled:
        run.status = "cancelled"
        run.emit({"phase": "cancelled",
                  "detail": f"cancelled · {human_bytes(present)} kept, "
                            f"resuming will continue from here"})
    elif code != 0:
        run.status = "error"
        run.emit({"phase": "error", "overall_pct": 0,
                  "detail": _explain(code, list(run.log))})
    else:
        run.status = "done"
        fetched = "--weights-only" in (run.command or []) or run.backend.setup_fetches_on(
            _this_host())
        run.emit({"phase": "done", "overall_pct": 100,
                  "detail": "rebuilt · the next run uses this repo's patches" if run.rebuild
                  else done_detail(run.backend, present, fetched=fetched)})


def measures_bytes(run: DownloadRun, host: str | None = None) -> bool:
    """Whether this run's progress is bytes arriving (vs. minutes of compiling).

    The Mac code build fetches nothing, so it is a clock. A weight download, including
    the Mac one that runs after that build, is bytes. NVIDIA and AMD fetch during setup.
    """
    if run.rebuild:
        return False
    if run.command and "--weights-only" in run.command:
        return True
    return run.backend.setup_fetches_on(host or _this_host())


def done_detail(backend: Backend, present: int, *, fetched: bool | None = None) -> str:
    """The last line of a finished setup, true for this machine's route."""
    if fetched is None:
        fetched = backend.setup_fetches_on(_this_host())
    if fetched:
        return f"done · {human_bytes(present)} on disk"
    return "built · download the weights from this card before a run"


def _watch_size(run: DownloadRun, stop: threading.Event) -> None:
    """Poll the target directories and report growth, rate and stalls."""
    samples: list[tuple[float, int]] = []
    last_growth = time.monotonic()
    last_bytes = started = run.bytes_present()
    while not stop.wait(POLL_SECONDS):
        now = time.monotonic()
        present = run.bytes_present()
        samples.append((now, present))
        del samples[:-15]
        if present > last_bytes:
            last_growth = now
            last_bytes = present
        remaining = max(0, run.backend.bytes_expected - present)
        rate, eta = rate_and_eta(samples, remaining)
        fetched = max(0, present - started)
        run.emit(describe_progress(
            run.backend, present, rate, eta, stalled=is_stalled(fetched, now - last_growth),
            step=run.log[-1] if run.log else None, fetched=fetched,
        ))


def _watch_elapsed(run: DownloadRun, stop: threading.Event) -> None:
    """Progress for a step that builds rather than downloads.

    There is nothing to measure -- no directory grows -- so this reports elapsed time
    against the catalogue's estimate and never claims a stall. Saying "stalled" during a
    healthy hour-long compile is worse than saying nothing.
    """
    estimate = (REBUILD_MINUTES if run.rebuild else run.backend.setup_minutes or 0) * 60
    what = "rebuilding" if run.rebuild else building_label(run.backend.id)
    while not stop.wait(POLL_SECONDS * 2):
        elapsed = time.monotonic() - run.started
        percent = 0 if estimate <= 0 else max(0, min(95, round(elapsed / estimate * 100)))
        run.emit({
            "phase": "building", "overall_pct": percent,
            "detail": f"{what} · {int(elapsed // 60)} min elapsed"
                      + (f" of roughly {estimate // 60:.0f}" if estimate else ""),
        })


# A sign-in problem, and not just the word "token": every failed C++ compile says
# "expected ';' before '}' token", and the HIP builds on AMD compile for half an hour.
# Nor the word "gated": the SF3D and TRELLIS.2 setups announce that their model "is gated"
# before they start, so any early failure (no libomp, no Xcode) read as a sign-in problem.
# A real refusal is Hugging Face's own "cannot access gated repo", or our "refused <repo>: it is gated".
AUTH_FAILURE = re.compile(
    r"\b401\b|cannot access gated repo|refused \S+: it is gated|authenticat|unauthori[sz]ed"
    r"|(?:invalid|expired|missing|no|bad) (?:\w+ )?token|token (?:is )?(?:invalid|expired|required)")


def _explain(code: int, log: list[str]) -> str:
    """Turn an exit code into something a person can act on.

    A bare "exited with code 1" sends someone to the log to work out whether they are
    offline, unauthorised or out of disk. These three cover what actually happens.
    """
    # Wide enough to see past a Python traceback to the error that caused it.
    tail = "\n".join(log[-60:]).lower()
    if AUTH_FAILURE.search(tail):
        return ("refused: this model needs a Hugging Face login and its terms accepted. "
                "Sign in under Hugging Face sign-in at the top of this page, accept the "
                "terms on the model page, and retry.")
    if "no space left" in tail or "enospc" in tail:
        return "ran out of disk space. Free some room and retry; what downloaded is kept."
    if ("temporary failure in name resolution" in tail or "connection" in tail
            or "timed out" in tail or "failed to download" in tail):
        return ("network error: a download failed or timed out. Check the connection and "
                "press Set up again; it picks up where it left off.")
    last = next((line for line in reversed(log) if line.strip()), "")
    return f"setup exited with code {code}. Last line: {last}"
