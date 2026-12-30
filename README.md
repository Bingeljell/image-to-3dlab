<h1 align="center">AssetFurnace</h1>

<p align="center"><sub>by Bingeljell</sub></p>

<p align="center"><b>You can just make stuff. For free. Locally.</b><br>
One sentence in, a rigged, animated game character out. On your own Apple Silicon Mac or
NVIDIA PC, with the licence of every asset written down.</p>

<p align="center">
  <a href="https://github.com/Bingeljell/image-to-3dlab/releases/latest"><img src="https://img.shields.io/github/v/release/Bingeljell/image-to-3dlab?label=release&color=ff6a13" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Apache-2.0"></a>
  <a href="https://github.com/Bingeljell/image-to-3dlab/stargazers"><img src="https://img.shields.io/github/stars/Bingeljell/image-to-3dlab?style=flat" alt="GitHub stars"></a>
  <a href="https://discord.gg/EuY9cQTRUt"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Join the Discord"></a>
  <img src="https://img.shields.io/badge/runs%20on-Mac%20%C2%B7%20NVIDIA%20%C2%B7%20AMD-444" alt="Runs on Mac, NVIDIA and AMD">
</p>

<p align="center">
  <a href="https://assetfurnace.com"><b>assetfurnace.com</b></a> ·
  <a href="https://assetfurnace.com/blog/how-to-use-assetfurnace"><b>Step-by-step guide</b></a> ·
  <a href="https://discord.gg/EuY9cQTRUt"><b>Join the Discord</b></a> ·
  <a href="https://x.com/bingeljell">X @bingeljell</a> ·
  <a href="https://github.com/Bingeljell/image-to-3dlab/discussions">Discussions</a>
</p>

<p align="center">
  <img src="docs/images/hero-sentence-to-moving-character.webp" width="432"
       alt="A sentence is typed, then AssetFurnace makes the picture, the 3D model, the skeleton and the moves: an anime martial artist kicking and dancing">
</p>

## Try it

```bash
curl -fsSL https://assetfurnace.com/install.sh | bash
```

1. Run that (Mac or Linux; [Windows below](#install)). The studio opens in your browser.
2. In **Setup & Status**, pick a 3D engine. It says the size and licence, and asks before downloading.
3. Press **+ Create**, type a sentence, press **Make it**.

<p align="center"><b>No big GPU?</b> Make your own 3D characters in the cloud, 20¢ a pop:
<a href="https://assetfurnace.com/cloud"><b>AssetFurnace Cloud</b></a>. <b>Founder price</b> for the first 100 sign-ups:
$1 to reserve, locked for 6 months. The app stays free and open source.</p>

## News

- **2026-12-30 · 0.10.0** **Split parts (SAMPart3D):** split any 3D model into selectable, textured parts (helmet, boots, armour, sleeves) right inside Studio — powered by our open-source [sampart3d-mac](https://github.com/AssetFurnace/sampart3d-mac) port on Apple Silicon (MLX) and NVIDIA (CUDA, no compiling), with **Fine / Balanced / Coarse** presets and fast (~25 s) re-splitting without retraining. Also fixes Windows auto-rig teardown and unsupported-GPU setup messages.
- **2026-12-26 · 0.9.0** All-new Studio UI: full-page Library with 3D Quick Preview, step-by-step workspace (`Picture → 3D shape → Paint → Finish → Rig → Animate → Skins`), separate local **3D shape** and **Paint** steps for Pixal3D and TRELLIS.2 (~1M-triangle rebuilt grey sculpts), live split-screen 3D **Compare** + see-through picture overlay, unified **Export** modal (`GLB`, `Roblox Studio`, `3D Print`), and collapsible **Model stats** HUD.
- **2026-12-26 · 0.8.1** Fixes Ultra detail on fresh Mac installs. Installed it with 0.8.0? Update, then run its setup again in Setup & Status; your downloaded weights are kept.
- **2026-12-23 · 0.8.0** Ultra detail (up to ~8M triangles locally on Apple Silicon MLX and NVIDIA CUDA), **Export for 3D print** (`.3MF` / `.STL`), **Bake & Paint** to game-ready `40k` GLBs with `2K` normals + Pixel Match, and full-res vertex painting.
- **2026-12-03 · 0.7.0** Build from four pictures, models that carry the pictures they were made from, and a steadier studio: one big job at a time, and Cancel really stops.
- **2026-11-18 · 0.6.0** Add-ons: install tools other people built, from the studio, the command line or your agent. Make your own and submit it.
- **2026-11-17 · 0.5.11** Export for Roblox: one click to a Roblox Studio-ready model. Plus Unity bone names on the Rig step.
- **2026-11-13 · 0.5.10** Game-ready out of the box: real-world height, props that stand up straight, phone-sized textures, and Fast / Rebuild clean-up.
- **2026-11-10 · 0.5.9** New moves (Sprint, Crouch sneak, Zombie walk, Robot dance and more), feet that stay planted, and smoother loops.
- **2026-11-08 · 0.5.8** Switch between an asset's models in the viewer, every 3D file says it was made with AssetFurnace, and the one-line installer works again.
- **2026-11-03 · 0.5.7** 3D engines work again on installs from before 0.5.5, the lighter background remover replaces the old one, and long steps no longer show as stalled.
- **2026-11-02 · 0.5.6** FLUX.2 klein Light: the same pictures in about 5 GB of memory instead of 9, suggested on machines with 16 GB or less.
- **2026-11-02 · 0.5.5** Cutting a picture out now takes less than half the memory, and nothing downloads model weights without asking.
- **2026-10-31 · 0.5.4** FLUX.2 draws your pictures (faster, yours for any use), bring your own back picture, and a brush to fix the picture before it goes 3D.
- **2026-10-26 · 0.5.3** A News button in the studio, and a safer studio when it is reachable from a network.
- **2026-10-25 · 0.5.2** `.\lab` on Windows; anonymous usage counts (turn off in About).
- **2026-10-22 · 0.5.0** Fix a spot (a brush for holes and bumps), Hero face, and Skins: new paint on the same model.
- **2026-10-18 · 0.4.6** Cleaner game models from Pixal3D, and Report a bug.
- **2026-10-08 · 0.4.0** Rigged, animated characters: one sentence to a moving GLB.

[Everything that changed](CHANGELOG.md)

<p align="center"><sub>Formerly <i>Image to 3D Lab</i>. Same repo, new name.</sub></p>

## What it does

![Three source images above the textured 3D models generated from them: a photoreal warrior bust, a stylised garden gnome, and a multi-object shoe-house diorama](docs/images/one-image-in-textured-model-out.jpg)

Type a sentence, drop a picture, or bring your own model. AssetFurnace makes the picture,
builds the 3D model, cleans it up for games, adds a skeleton and animates it. Nothing is
uploaded anywhere, there are no credits, and you can try as many times as you like.

Apple Silicon deserves more love in the 3D and Image generation community. So this is an attempt at that.

**What you get**

- **Rigged, moving characters.** Describe a humanoid or drop its picture; get back a
  textured model with a skeleton and moves picked from 21 presets (walk, run, jump, dance, kicks and more), as a GLB
  for Godot, Unity, Unreal, Blender or three.js.
- **The studio.** Your Library, one 3D viewer and a Steps panel. **Create** runs every
  step for you, and you can stop after any of them. Close the tab and the run carries on.
- **Low poly, high quality.** Pixel Match puts your picture's real pixels back on the
  model, so text, logos and faces stay sharp even after it is cut to ~5k faces.
  [More](#finishing-an-asset)
- **One prompt, nine game-ready props.** Prop sheets turn one picture into a set of
  separate props with LODs, ready to drop into your game.
  [More](#prop-sheets-many-props-from-one-image)
- **Your pick of models, all local.** Pixal3D, TRELLIS.2 and Hunyuan3D behind one studio
  and one CLI.
- **Game-size files.** Finish turns a heavy, 30 MB generated model into a light, compressed
  one. [More](#finishing-an-asset)
- **Your agent can drive it.** Claude Code, Codex and other MCP clients make, check and
  tweak assets for you. [More](#use-it-from-your-agent)
- **Know what you can ship.** Every file carries a record of the licences behind it.
  [More](#licensing--provenance-non-negotiable)

**Rig and animate, on your machine.** Press **Rig** and SkinTokens fits a skeleton and
skin weights to your humanoid. Then pick a move: 21 presets, each fitted to your character
so arms stay out of the body and feet stay on the floor. Download the animated GLB for
your engine. Runs on Apple Silicon, NVIDIA and AMD (ROCm) alike — SkinTokens is pure
PyTorch, so on an AMD card it needs no NVIDIA-only build. For Unity, set **Bone names** to
**Unity Humanoid** before rigging: the body bones get Unity's names, so the avatar maps itself.

<p align="center">
  <img src="docs/images/auto-rig-then-dance.gif" width="720"
       alt="Left: a generated anime martial artist, see-through, with the orange skeleton auto-rig gave him. Right: the same character dancing">
</p>

**Pixel Match: your picture's real pixels, on the model.** Image-to-3D models redraw your
picture, so text, logos and faces come back as garbled lookalikes. Pixel Match, in the
**Finish** step, copies the real pixels from your source image back onto every surface the
image can see. "VANGUARD 07" on a chest stays "VANGUARD 07", even at ~5k faces. On by
default for Pixal3D models; other backends are next.

**Front + back.** Create can now draw the back of your picture too: Pixal3D builds the shape
from both, and Pixel Match paints from both, so the back is your character rather than a
guess. On by default once its two downloads are in (Setup & Status, Front + back, 6.6 GB).

<p align="center">
  <img src="docs/images/front-back-pixel-match.jpg" width="720"
       alt="A friar in a wine-red habit from the front, side and back. Top, the generator's own paint: flat, darker, and the hood on his back is gone. Bottom, front + back Pixel Match: the habit's real colour and folds, with the hood on his back">
</p>
[How Pixel Match works](docs/pixel-match.md) · [How Finish works](#finishing-an-asset).

<p align="center">
  <img src="docs/images/pixel-match-lettering-before-after.jpg" width="480"
       alt="Close-up of a robot's chest: the generated model's lettering is garbled, the Pixel Match model reads VANGUARD 07 exactly like the source picture">
</p>

**Prop sheets: one prompt, nine game-ready props.** Making props one at a time means a
picture, a 3D run and a clean-up for every barrel. Instead, generate one picture holding a
grid of props and turn the whole sheet into 3D in a single run. In the studio, **Create → Nine props** splits it
into separate, upright, named props, each with three levels of detail (LODs) and compressed
textures, ready for a game engine. [How it works](#prop-sheets-many-props-from-one-image).

Prop sheets were built and contributed by [@AdrielSantana](https://github.com/AdrielSantana). Thank you!

<p align="center">
  <img src="docs/images/prop-sheet-one-image-nine-props.jpg" width="480"
       alt="A generated 3x3 sheet of medieval props, and the nine separate game-ready props made from it">
</p>

## Install

**Mac (Apple Silicon) or Linux:**
```bash
curl -fsSL https://assetfurnace.com/install.sh | bash
```

**Windows** (limited testing, more testers wanted: tell us how it goes):
```powershell
irm https://assetfurnace.com/install.ps1 | iex
```

The installer is short, so [read it](install.sh) before you run it
([Windows version](install.ps1)). It checks your machine, installs the code and
Python 3.11, then starts the studio and opens it in your browser (on Windows it prints the
start command instead). On a RunPod pod it prints the pod's link; over plain SSH it prints
the tunnel command. It downloads **no model weights**: you choose those in
**Setup & Status**, which states each size and licence and asks first.

The studio runs in its terminal window. **Ctrl+C** stops it; `./lab` in the install folder
(`.\lab` on Windows) starts it again. To update, stop it, run the install line again, then
start it.

For scripts and agents: `curl -fsSL …/install.sh | bash -s -- --yes --dir ~/lab`
(`--dry-run` shows what it would do).

New here? The [step-by-step guide](https://assetfurnace.com/blog/how-to-use-assetfurnace) takes you
from one picture to a finished, animated game character.

**No picture to start from?** Press **+ Create** in the studio and type a sentence: it makes
the picture first, then carries on to 3D. It runs FLUX.2 klein 4B on your own machine
(Apache-2.0), or Qwen-Image 2.1 if you pick it.

![Three creatures generated from text prompts on a laptop, about four and a half minutes each](docs/images/prompt-to-source-image.jpg)

What you ask for decides most of the result: see [picking a picture](docs/prompt-guide.md)
(soft 3D-render look, A-pose, open hands).

The pictures you make are yours, either way: FLUX.2 klein is Apache-2.0, and for Qwen-Image
see [Qwen's statement](https://x.com/QwenDevs/status/2101917379785838660) (Built with Qwen).

Six backends, one studio. Sadly life is full of trade-offs, so pick the tradeoff you want (lol):

| Backend | Best for | Runs on | Setup | License |
|---|---|---|---|---|
| **Pixal3D (C++/GGML)** ⭐ | Best results we have; one pass, no repaint needed | Mac, NVIDIA, AMD (Linux + ROCm) | Setup & Status, or `scripts/bootstrap_pixal3d.py` (8.4 GB weights) | MIT (code + flow weights); DINOv3 License (bundled encoder) |
| **Hunyuan3D-MLX (Xiong, full pipeline)** | Fast, clean results | Mac (NVIDIA: the row below) | Code is in this repo; weights download separately | MIT (code); Tencent Community License (weights) |
| **Hunyuan3D-MLX (dgrauet shape + Xiong paint)** | The cleanest shapes, at the cost of manual setup | Mac (NVIDIA: the row below) | Cloned separately, manual | Tencent Community License (code + weights) |
| **Hunyuan3D-2.1 (NVIDIA)** | Tencent's own shape + PBR paint, one run | NVIDIA (Linux; not Windows yet), 24 GB+ | Setup & Status, or `scripts/bootstrap_hunyuan_cuda.py` (~19.5 GB weights) | Tencent Community License (code + weights) |
| **TRELLIS.2** | Highest fidelity, closest to the official demo | Mac, NVIDIA (Linux; not Windows yet) | Setup & Status (~1h), or `scripts/bootstrap_trellis_cuda.py` on NVIDIA (~15 GB weights) | MIT + DINOv3 License |
| **Stable Fast 3D** | Fastest, lower fidelity | Mac | Setup & Status, or `scripts/bootstrap_sf3d.py` (gated weights) | Stability AI Community License |

⭐ Start with **Pixal3D**. It keeps flat, saturated colours in a single pass, where
TRELLIS.2 often needs a separate repaint.

TRELLIS.2 and Hunyuan3D are built for NVIDIA upstream. On a Mac this lab runs their Apple
Silicon ports; on Linux + NVIDIA it runs Microsoft's and Tencent's own code.

<details>
<summary><b>AMD cards (Linux + ROCm)</b></summary>

On Linux with an **AMD** card, Pixal3D is the 3D route. It is C++/GGML, and ggml builds for
HIP, so there is no NVIDIA-only extension anywhere in it. There is no prebuilt, so the
first setup compiles it (10-20 minutes) — that is all it needs ROCm for
(`sudo apt install rocm-hip-sdk`). TRELLIS.2 and Hunyuan3D-2.1 are not offered there: both
need NVIDIA-only compiled extensions (flash-attn, nvdiffrast, CuMesh, FlexGEMM, spconv) and
upstream ships no ROCm build of them. Qwen-Image, the background remover and auto-rig all
work.

Proved on two machines: an **RX 7900 XTX** (gfx1100, discrete, ROCm 7.2.4, 24 GB) and a
**Ryzen AI Max+ 395** (Radeon 8060S, gfx1151, an APU with no discrete card, ROCm 10.2.0,
124 GB shared RAM). RDNA3 and newer is the safe assumption; older cards may work but are
untested, and setup reads your card's gfx target and refuses rather than guessing if it
cannot find one.

</details>

<p align="center">
  <img src="docs/images/turntable-pixal3d-warrior.webp" width="360"
       alt="A full 360-degree turn of the generated warrior bust, showing textured geometry from every side">
  <br>
  <sub>The warrior above, turned through 360°. Pixal3D, one pass, no repaint stage.<br>
  Every model on this page came from a single image.</sub>
</p>

Hunyuan3D-MLX (Xiong, full pipeline) is the quickest to get running from a fresh clone.
Reach for TRELLIS.2 when fidelity matters more than speed. Its material model can produce
severe colour drift on flat/vector-style illustrations; prefer photographs or softly lit
3D-style references. See [picking a picture for TRELLIS.2](docs/trellis2-flat-illustration-colour-drift.md).

---

## Use it from your agent

Claude Code, Codex, Kimi and other agents can drive AssetFurnace through **MCP** (the
standard way agents plug in tools): make pictures, 3D models and animated characters, check
on a run, look at the result, try another setting, and open it in the studio for you.
Everything still runs on your machine.

1. Install AssetFurnace (above). Or ask your agent: *"Install AssetFurnace from
   assetfurnace.com and connect it to yourself."* It shows you what it will do first.
2. Connect it. For Claude Code:
   ```bash
   claude mcp add assetfurnace -- ~/image-to-3dlab/lab mcp
   ```
   Codex: `codex mcp add assetfurnace -- ~/image-to-3dlab/lab mcp`. Kimi, Claude Desktop,
   Cursor and others: [docs/agents.md](docs/agents.md). Use your own folder if you
   installed elsewhere.
3. Start a new agent session and ask: *"Make me a Pixar-style gator warrior and show me."*

It can also run add-ons and the repo's [Blender helpers](#blender-helpers-for-your-agent)
for you. Your agent never downloads model weights without your yes, and can't delete or
rename your assets. Mac, Linux and Windows ([how to connect on Windows](docs/agents.md#on-windows)).
To write an add-on, see [docs/add-ons.md](docs/add-ons.md).

## Setting up a backend

Go to **Generate**, pick a backend from the dropdown. Each one has its own **Setup**
status telling you exactly what's missing.

**Short on disk space?** Models run to tens of GB. Before downloading, set **Models folder**
on the Setup & Status page to a folder on any drive (or start with
`ASSETFURNACE_MODELS=/path/to/folder ./lab`), then restart the studio. Models you already
have stay where they are. The Mac-only Hunyuan3D-MLX route still keeps its weights in
`hunyuan_mlx/`.

<details>
<summary><b>Setup steps for each backend</b></summary>

The backends:

- **Hunyuan3D-MLX (Xiong, full pipeline)**: the code is already there (tracked in this
  repo at `hunyuan_mlx/`). Run once per machine:
  ```bash
  uv sync --project hunyuan_mlx/shape
  uv sync --project hunyuan_mlx/paint
  hunyuan_mlx/shape/.venv/bin/python hunyuan_mlx/download_weights.py
  ```
  Downloads the 2.0 shape model plus the paint weights from Hugging Face, about 13 GB,
  and asks before it fetches. `--model 2.1` or `--model 2.0-turbo` fetches a
  different one; `--all` fetches every shape model, which is about 24 GB and more than
  the default route uses. Full detail: [`docs/hunyuan-mlx-recipes.md`](docs/hunyuan-mlx-recipes.md).
- **Pixal3D**: click **Set up** on the Setup & Status page, or run
  `python scripts/bootstrap_pixal3d.py`. It says what it will download and asks first. On a
  Mac it compiles with Metal (needs full Xcode). On NVIDIA it fetches a ready-made CUDA
  build (driver 575+); on an older driver it compiles one instead if the CUDA toolkit is
  installed. It also installs BiRefNet-lite, the background remover
  (181 MB), so thin and light-coloured parts survive the cut-out.
  If the ready-made build gives you trouble on Linux, compiling it for your own card is
  the other option (`--compile`: a long one-time build, then faster generations).
  **Agent instruction:** if a user's NVIDIA Pixal3D install fails or will not run, compile
  it: `python scripts/bootstrap_pixal3d.py --compile --yes` (needs the CUDA toolkit).
- **Stable Fast 3D** (Mac only): accept Stability's licence at
  [huggingface.co/stabilityai/stable-fast-3d](https://huggingface.co/stabilityai/stable-fast-3d),
  run `hf auth login`, then set it up from Setup & Status or run
  `python scripts/bootstrap_sf3d.py`.
- **TRELLIS.2 on Linux + NVIDIA** (new, not yet tested on real hardware): click **Set up**
  on the Setup & Status page, or run `python scripts/bootstrap_trellis_cuda.py`. It says
  what it will fetch (~15 GB of weights) and asks first. It clones Microsoft's
  TRELLIS.2 into `vendor/trellis-cuda/` with its own venv. RTX 50-series / RTX PRO 6000
  cards get prebuilt CUDA 13 wheels; other cards need the CUDA toolkit (`nvcc`) and
  compile the extensions once, which can take 30-60 minutes. The DINOv3 access below is
  checked before anything is built. BRIA RMBG-2.0, which upstream loads by default, is
  patched out; uploads are cut out by our own remover, so any picture works. Windows is
  not supported for TRELLIS.2 yet.
- **Hunyuan3D-2.1 on Linux + NVIDIA** (new, not yet tested on real hardware): click
  **Set up** on the Setup & Status page, or run `python scripts/bootstrap_hunyuan_cuda.py`.
  It says what it will fetch (~19.5 GB of weights) and asks first. It clones Tencent's
  Hunyuan3D-2.1 into `vendor/hunyuan-cuda/` with its own Python 3.11 venv and compiles the
  paint stage's rasterizer for your card, so it needs the CUDA 12 toolkit (`nvcc`). Paint
  needs about 21 GB of GPU memory, so a 24 GB card or bigger. The Hunyuan weights are not
  licensed in the EU, the UK or South Korea. Windows is not supported yet.
- **TRELLIS.2 on a Mac**: click **Run setup** (bootstraps the Metal port, ~1h, needs `uv`,
  Python 3.11 and Xcode command-line tools), or run
  `python scripts/bootstrap_trellis_space_macos.py`. Weights are a separate step:
  `python scripts/bootstrap_trellis_space_macos.py --weights-only`. It names the route
  and the size (about 16.5 GB) and asks before it fetches. Its DINOv3 image encoder is
  gated. Request access at
  [huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
  (Meta approves by hand, so do it first) and run `hf auth login`, or that part is
  refused. Selecting an image can run an optional local TinyCLIP check. The check uses
  the checkpoint already on disk, does not fetch one, and never blocks generation.
- **Hunyuan3D-MLX (dgrauet shape + Xiong paint)**: no automated setup yet; expect to read
  `scripts/hunyuan_mlx_generate.py` to set it up by hand.

</details>

Then drop a **pre-masked PNG** (transparent background), pick your settings, hit
**Generate**. Progress streams live; the GLB lands in `output/`. You can also **Compare**
two models side by side in the same viewer.

## CLI

<details>
<summary><b>Command-line examples for each engine</b></summary>

Same engines without the browser.

**Pixal3D:**
```bash
python scripts/pixal3d_generate.py input.png output.glb --seed 42
```
A pre-matted RGBA image skips background removal entirely and keeps the cutout identical to
whatever else you ran on it. Pixal3D runs at 1024, the only resolution its single-image
mode supports. It takes 8 sampling steps by default, 15-30% faster than 12 with the same
shape; pass `--steps 12` for a hero asset. The 8-step default needs a Pixal3D built from
source (every Mac, or `--compile` on Linux); the ready-made NVIDIA build runs 12.

**Hunyuan3D-MLX (Xiong, full pipeline):**
```bash
hunyuan_mlx/shape/.venv/bin/python scripts/hunyuan_mlx_xiong_generate.py \
    input.png output.glb --model 2.0
```

**TRELLIS.2** (after the bootstrap):
```bash
vendor/trellis-space-mac/.venv/bin/python scripts/trellis_space_generate.py input.png output/out.glb
```
- `--check` verifies the environment first (seconds, no model load).
- Resume modes skip the expensive parts:
  - `--from-latents out_latents.pt`: skip sampling (stages 1–3), re-decode + bake
  - `--from-decode out_decode.pt`: skip sampling, decode **and** model load (bake only)
- Every run writes `<out>.glb`, `<out>_latents.pt`, `<out>_decode.pt`, and a `.json` manifest
  with exact params and per-stage timings.
- On Linux + NVIDIA, use the CUDA checkout instead:
  `vendor/trellis-cuda/.venv/bin/python scripts/trellis_cuda_generate.py input.png output/out.glb`
  (same settings; `--check` and `--from-latents` work the same way). It also writes
  `<out>.provenance.json`.

</details>

### Reproducible runs

For a run you can audit or repeat later, use a manifest; it records the input, the
backend, every parameter and the licensing intent the run was gated on:

```bash
cp manifests/example-trellis2.json manifests/my-run.json
# point "input.path" at your own image, then:
python pipeline.py --run-manifest manifests/my-run.json
```

Paths inside a manifest resolve relative to the manifest file, not your working
directory. Manifests you write land in `manifests/` and stay local; only the template is
tracked. See [`manifests/README.md`](manifests/README.md).

## Finishing an asset

Generated assets arrive dense and heavy, often ~900k faces and 30+ MB, nearly all of it
uncompressed texture. The **Finish** page in the viewer, and the same chain on the CLI,
brings that down without a visible quality cost:

```bash
python scripts/retopo_repaint.py generated.glb source.png finished.glb \
    --faces 40000 --skip-paint
```

Up to four stages; Finish in the viewer runs retopologise, Pixel Match and compress by
default:

1. **Retopologise**: rebuilds the mesh with far fewer faces, keeping thin parts intact.
   For Pixal3D models made in the lab, Finish uses Pixal3D's own clean-up instead: cleaner
   models, in seconds. Below 10,000 faces it keeps the classic route, which holds thin parts
   together at small budgets. Finish's Advanced panel can force either one (Clean-up: Fast or Rebuild).
2. **Repaint** (optional, Apple Silicon): hands the clean mesh to Hunyuan 2.1 PBR and
   paints from the source art. Pixal3D output rarely needs it, so it is off by default
   (`--skip-paint` on the CLI) and a finish takes seconds instead of ~6 minutes.
3. **Pixel Match**: every surface the source picture can see takes its real pixel, so
   text, logos, numbers and faces stay exact instead of redrawn lookalikes. Automatic for
   Pixal3D models made in the lab (their camera is found for you); on the CLI pass
   `--views <run>.svviews`, or use `scripts/photo_paint.py` on its own. Surfaces the
   picture cannot see keep the generator's paint.
4. **Compress**: re-encodes the textures, taking a typical asset from 32 MB to under 5
   with no visible difference.

Every run writes a JSON record of the settings used, so a batch of finished assets is
comparable rather than each one being tuned by hand.

## Prop sheets: many props from one image

Generate one picture holding a grid of props (barrels, crates, a chest), turn the whole
sheet into 3D in a single Pixal3D run, and the studio (**Create → Nine props**) splits it into
separate, upright, named props, each with three levels of detail (LODs) baked from the
original. Install the optional gltfpack from Setup & Status and each LOD also comes as a
much smaller web-ready file. The prompt that works and what was measured are in
[`docs/prop-sheets.md`](docs/prop-sheets.md). Built and contributed by
[@AdrielSantana](https://github.com/AdrielSantana).

## Requirements

| Thing | Why |
|---|---|
| Apple Silicon Mac (M-series), 32 GB recommended | Every route |
| **or** Linux with an NVIDIA card (24 GB VRAM tested; Pixal3D's authors run it on 16 GB) | Pixal3D, Generate Image, TRELLIS.2, Hunyuan3D-2.1 |
| **or** Linux with an AMD card and ROCm (RX 7900 XTX and Ryzen AI Max+ 395 tested) | Pixal3D, Generate Image, Auto-rig. 3D needs the HIP compile, which takes 10-20 minutes once |
| Linux + NVIDIA: CUDA toolkit matching PyTorch's CUDA | compiles TRELLIS.2's CUDA extensions (not needed on RTX 50-series) and Hunyuan3D-2.1's rasterizer (CUDA 12) |
| macOS: full Xcode | compiles the Metal kernels for Pixal3D and TRELLIS |
| Blender 4.2+ | Finish (low-poly clean-up, Pixel Match) and rigging. Install it yourself from [blender.org](https://www.blender.org/download/); Setup & Status shows whether it was found |
| gltfpack (optional) | smaller web-ready files for split props; one click in Setup & Status, under 2 MB |
| `uv` | builds the reproducible Python environments |
| Python 3.11 (TRELLIS) / 3.12 (Hunyuan3D-MLX) | pinned by each backend's own setup |
| ~13 GB disk | Hunyuan3D-MLX 2.0 shape + paint weights. The tool asks before it fetches. |
| about 16.5 GB disk | TRELLIS.2 weights. Setup asks before it fetches. |
| ~94 MB on disk | TinyCLIP flat-input advisor. Optional, and a check does not fetch it. |
| ~181 MB download | BiRefNet-lite background remover (comes with Pixal3D; otherwise Setup & Status or `scripts/bootstrap_matte.py`) |

## How long a run takes

Rough times for one run on a base M5 MacBook (32 GB); the RTX 4090 column is from a rented
cloud GPU. Yours will differ with the machine and the picture.

| Step | M5 MacBook, 32 GB | RTX 4090 |
|---|---|---|
| Text to image (Qwen-Image) | ~4.5 min | ~20 s |
| Image to 3D (Pixal3D) | ~6 min | ~3 min |
| Image to 3D (Hunyuan3D) | ~9 min | not measured yet |
| Image to 3D (TRELLIS.2) | 15–35 min | not measured yet |

On a Mac, TRELLIS.2 runs about twice as fast with **Attention backend** set to `mlx`.

## Licensing & provenance (non-negotiable)

- **Pixal3D** code and flow weights: MIT. The Q8_0 bundle also carries the **DINOv3** image
  encoder under its own licence (see below). Background
  removal uses BiRefNet-lite (MIT) once installed, `rembg`'s u2net otherwise, and never
  BRIA RMBG-2.0.
- **TRELLIS.2** code and weights: MIT. **DINOv3** image encoder: separate DINOv3 License.
  It allows commercial use with no revenue limit, so Pixal3D and TRELLIS output is classified
  `commercial-clear`. It bans military, nuclear, espionage, gun and illegal-weapon uses, and
  each record lists those bans.
- **TinyCLIP ViT-8M/16** input advisor: MIT. It only warns about risky input style and is
  not part of the generated artifact.
- **Hunyuan3D-2 / 2.1 model weights** (used by both Hunyuan3D-MLX backends): Tencent
  Hunyuan Community License; **not licensed for use in the EU, UK, or South Korea**;
  verify exact terms per model before any redistribution-sensitive use.
- **Hunyuan3D-MLX (Xiong, full pipeline) code**: MIT, tracked in this repo at
  `hunyuan_mlx/`, safe to clone and modify freely (weights are the license-restricted
  part, downloaded separately).
- **Hunyuan3D-MLX (dgrauet shape) code**: Tencent Hunyuan Community License, not MIT;
  the code itself, not just the weights, carries the same restriction. Stays vendor-cloned
  rather than tracked in this repo for that reason.
- **BRIA RMBG-2.0 stays unloaded** in the TRELLIS pipeline. A run refuses a tree that
  would still load it. Pictures are cut out by this repo's own remover.
- Every run emits a `.provenance.json` sidecar (hashes, settings, license classification,
  component licenses).

Full credits and per-backend detail: [`docs/info_and_credits.md`](docs/info_and_credits.md).

## Usage counts

**We collect anonymous data to make AssetFurnace better:** which steps you run, whether they
work, and what computer you use. Never your pictures, prompts, files or anything private.
Turn it off any time on the About page.
[See exactly what's sent](https://assetfurnace.com/privacy#usage-counts).

Once a day, one small message carries a random id made on your copy, and nothing that points
back to you or to the files you make. The About page shows the exact message. An agent using
AssetFurnace asks you once and can pass on your yes, but only you can turn sharing on or off.

## The studio's News button

The studio's **News** button shows short notes from us: a new version, AssetFurnace Cloud, a known
problem and its fix. It looks at [assetfurnace.com/notices.json](https://assetfurnace.com/notices.json)
at most once a day, sending nothing about you, and never pops up over your work. Turn it off with
`I3D_NO_NOTICES=1`. Agents see unread news in the MCP's `status`.

## Blender helpers for your agent

About 40 Blender scripts come with the repo: stage and render a model, fix normals, bake,
remesh, split props, rig and animate, and your agent can run them. Connect the MCP
([Use it from your agent](#use-it-from-your-agent)) and your agent finds them with its
`blender_helpers` tool. Each says whether it works in your open Blender (needs the
[BlenderMCP](https://github.com/ahujasid/blender-mcp) add-on) or in a background Blender
of its own. Full list: [`scripts/README.md`](scripts/README.md). Rigging a four-legged
creature step by step: [quadruped pipeline](docs/quadruped-pipeline.md).

## License

This repo's own code is [Apache-2.0](LICENSE): use it, fork it, sell things built on it.
If you do, keep the [`NOTICE`](NOTICE) file and credit image-to-3dlab with a link back
here. Model weights keep their own licences, listed above.

## Development

```bash
uv sync
uv tool install pre-commit --with pre-commit-uv && pre-commit install
uv run pytest -q        # backends that load real models stay manual
uv run pytest -q --cov-config=pyproject.toml --cov --cov-report=term-missing --cov-report=html  # package and viewer; writes htmlcov/
ruff check .
```

Conventions: Conventional Commits, Keep a Changelog (`CHANGELOG.md`), test-first.

## Credits

This repo trains nothing and invents nothing; it builds upon other people's models and
work. What it *does* add is filling the gaps that exist to make some of these models work
on Apple Silicon, and improving the overall experience. Grateful to everyone who built
before me; they are named and credited in
[`docs/info_and_credits.md`](docs/info_and_credits.md). Also a special thanks to Claude
and Codex for being my partners through this! Not just helping me build, but teaching me
so much along the way. Yes, I just credited AI.
