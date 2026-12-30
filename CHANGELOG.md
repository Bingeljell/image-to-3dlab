# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.10.0] - 2026-12-30

### Added
- **Studio UI: optional Split parts step before Rig & Animate** (`viewer/studio/parts.js`, `viewer/studio/views.js`, `viewer/studio/library.js`, `viewer/studio/model-switch.js`, `viewer/studio/app.js`, `tests/test_studio_parts.py`): places `Split parts` right between `Finish` and `Rig`, adds `Parts` and `Parts (coloured)` chips to the model switcher & Export dialog, and supports fast (~20 s) detail-level re-splitting using the saved MLP checkpoint. (#341)
- **Assets API: expose split parts metadata** (`viewer/assets_api.py`, `tests/test_parts_assets_api.py`): discovers `<model>_parts/results/parts_<scale>.glb`, `mesh_<scale>.glb`, part counts, and cached `model/mlp.pth` beside finished or raw models so Studio can display, re-split, and export parts. (#341)
- **Split parts API & HTTP routes** (`viewer/parts_api.py`, `viewer/generate_api.py`, `tests/test_parts_api.py`): adds `/api/parts/status`, `/api/parts/start`, `/api/parts/recluster`, `/api/parts/<id>/status`, and `/api/parts/<id>/cancel` to run SAMPart3D and fast `--recluster` jobs safely inside `output/` with live progress parsing and clean process-group cancellation. (#341)
- **Setup catalog & downloader: Split parts (SAMPart3D) card** (`viewer/backend_catalog.py`, `viewer/download_api.py`, `tests/test_sampart3d_catalog.py`): registers `sampart3d` as an installable tool for Apple Silicon (MLX + Metal) and NVIDIA (PyTorch CUDA, no compiling) with explicit weight sizes (`ptv3-object.pth` + `facebook/sam-vit-huge`). (#341)
- **SAMPart3D bootstrap script for Mac and NVIDIA** (`scripts/bootstrap_sampart3d.py`, `tests/test_bootstrap_sampart3d.py`): clones `AssetFurnace/sampart3d-mac` and upstream `Pointcept/SAMPart3D` at pinned commits, applies the portable patch (no CUDA compiling, no Blender), creates a Python 3.11 venv with Apple MLX on macOS or CUDA PyTorch on NVIDIA, and fetches `ptv3-object.pth` (MIT) + `facebook/sam-vit-huge` (Apache-2.0) after explicit confirmation. (#341)

### Changed
- **Studio UI: 3-level Part detail picker (Fine / Balanced / Coarse) for Split parts** (`viewer/studio/parts.js`, `viewer/studio/app.js`, `tests/test_studio_parts.py`): lets users pick one detail level upfront (`Fine ~12–20 parts`, `Balanced ~8–12 parts`, or `Coarse ~4–8 parts`) to save ~50s on the first run, and offers one-click ~25s buttons to generate the other levels afterwards without retraining. (#341)
- **Studio UI: make completed-step redo controls unmistakable** (`viewer/studio/studio.css`): styles `.adv.redo` summaries (`Redo Finish`, `Re-rig`, `Make another 3D model`, `Repaint this shape`, `Split again`) as clear bordered button-cards instead of dim 12px text. (#341)

### Fixed
- **Auto-rig on Windows: prevent `bpy` DLL teardown crash (`3221225477`) after skin-weight cleanup finishes** (`scripts/clean_skin_weights.py`): terminates the process via `kernel32.TerminateProcess` on Windows after flushing output and exporting the GLB, skipping `DllMain(DLL_PROCESS_DETACH)` where `bpy` 5.0 could access-violate and mark a finished rig as failed. (#340)
- **Setup & Status: show the unsupported-machine message instead of pointing at a nonexistent tab** (`viewer/studio/setup.js`, `viewer/backend_catalog.py`): checks `any_backend_runs_here` before the read-only tab banner so machines without a supported GPU are told what hardware is supported instead of `"Its own tab has the Set up buttons"`, renames the NVIDIA tab to `NVIDIA (Windows / Linux)`, and clarifies that AMD support requires ROCm on Linux. (#339)
- **Host detection: look for `nvidia-smi.exe` in standard Windows driver folders and allow 10s** (`image_to_3dlab/host.py`): falls back to `System32` and `Program Files\NVIDIA Corporation\NVSMI` when `nvidia-smi` is not on `PATH` on Windows, and increases the probe timeout from 5s to 10s so waking a sleeping laptop GPU does not misclassify the machine as unsupported. (#339)

## [0.9.0] - 2026-12-26

### Added
- **Studio: collapsible bottom-right Model stats HUD** (`viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): displays triangles, vertices, textures, bones, moves, and file size right in the bottom-right corner of the 3D viewport with a `Hide` / `Model stats` toggle, lifting cleanly above the animation playback bar.
- **Studio: split 3D shape and Paint steps for Pixal3D and TRELLIS.2** (`viewer/studio/views.js`, `viewer/studio/steps.js`, `viewer/studio/jobs.js`, `viewer/studio/app.js`): adds a dedicated `Paint` step in the journey rail between `3D shape` and `Finish`, offers `Build grey shape (faster)` alongside `Build shape + paint` for Pixal3D and TRELLIS.2, clearly labels combined engines (`Hunyuan3D-MLX`, `SF3D`), and auto-switches to Clay view on `3D shape`.
- **Studio generate API: `shape_only` and `paint_from` support for Pixal3D and TRELLIS.2** (`viewer/generate_api.py`): validates `shape_only` / `paint_from` safely inside `output/`, passes `--shape-only` / `--reuse-shape` / `--paint-from` to Pixal3D and TRELLIS.2 (Mac/CUDA/ROCm), and preserves `*_shape.pt` caches across cleanup.
- **Studio API: expose `shape_only`, `shape_cache`, and per-engine `supports_split`** (`viewer/assets_api.py`, `viewer/backend_catalog.py`): lets Studio distinguish grey shape-only models from painted ones, locate `.shape.bin` / `_shape.pt` caches for Paint, and mark Pixal3D and TRELLIS.2 as split-capable engines.
- **TRELLIS.2 `--shape-only` and `--paint-from` modes** (`scripts/trellis_space_generate.py`, `scripts/trellis_cuda_generate.py`): skips texture flow for fast grey clay geometry (`<out>_shape.pt` + grey GLB) and supports running only the texture + bake pass later from a saved shape bundle on Mac, CUDA, and ROCm.
- **Pixal3D `--shape-only` mode** (`scripts/pixal3d_generate.py`): passes `--no-texture` to `trellis-cli` to skip texture flow and baking, writing a fast grey clay GLB alongside its `.shape.bin` cache so Paint can texture that exact shape later via `--reuse-shape`.
- **Studio: filename readout and animation/3D-print tips in Export modal** (`viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): displays the exact output filename, clarifies rest-pose vs animation clip export, adds a high-detail tip on the 3D Print tab, and tones down the bottom-right `Export…` trigger so bottom-left `Export` is the single primary CTA.
- **Studio: Pick from Library picture selector inside Create** (`viewer/studio/create.js`, `viewer/studio/app.js`, `viewer/studio/studio.css`): lets you reuse any existing Library picture directly from `Create → A picture` via a collapsible thumbnail grid.
- **Studio: sibling version switcher strip inside the Asset Workspace** (`viewer/studio/views.js`, `viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): adds a `Versions` pill bar (`v1`, `v2 ★`, …) in the left journey rail whenever an asset has multiple versions, switching between them while keeping the current camera orbit and active step.
- **Studio: live 3D split-screen drag-wipe Compare mode** (`viewer/studio/compare.js`, `viewer/studio/viewer.js`, `viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): adds a `⇄ Compare` toggle whenever an asset has two or more models or versions, with camera-synced dual 3D viewports, Left/Right pickers, and a draggable divider.
- **Studio: Original picture inset and Front/Back see-through overlay** (`viewer/studio/compare.js`, `viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): lets you pin the original picture in a draggable corner inset or lay the front/back picture over the 3D model with a see-through opacity slider.
- **Studio: Quick Preview modal on Library cards** (`viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): adds a `Preview` button on Library cards to spin 3D models, inspect moves, or view pictures in a modal without leaving the Library.

### Changed
- **Studio: sync How to use guide and empty-state hints with v0.9.0 flow** (`viewer/studio/pages.js`, `viewer/studio/app.js`): updates the built-in walkthrough to cover the split `3D shape` and `Paint` steps, Ultra detail sculpt vs paint placement, Library picture picker in Create, collapsible Model stats HUD, and Hero face button wording.
- **Studio: split Ultra detail into sculpt on `3D shape` and paint/bake on `Paint`** (`viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): `3D shape` now shows only the Ultra detail sculpt controls (`Best`/`Fast` + `Run Ultra detail`), while `Paint` shows only `Vertex paint` and `Bake & Paint` once a sculpt exists.
- **Studio: fold Ultra detail into 3D shape and Paint steps and clarify split vs combined engines in Create** (`viewer/studio/app.js`, `viewer/studio/create.js`): shows Ultra detail on `3D shape` (sculpt) and `Paint` (Vertex paint / Bake & Paint once sculpted) so `Finish` stays uncluttered, and notes in Create whether the chosen engine supports split Shape/Paint or runs in one pass.
- **Studio: align Finish detail presets and simplify Ultra detail copy** (`viewer/studio/steps.js`, `viewer/studio.html`, `viewer/studio/app.js`): matches Finish card names (`Light`, `Game-ready`, `More detail`, `Full detail`) to the preset list, removes shader jargon from Ultra detail hints, and shows Ultra detail on `Finish` only once an Ultra sculpt exists.
- **Studio: surface 3D engine choice and Setup link in Create and 3D model step** (`viewer/studio/create.js`, `viewer/studio/steps.js`): shows the active 3D engine right in the Create footer and promotes the engine picker out of a nested disclosure in the `3D model` step with a link to install more local engines in Setup.
- **Studio: updated How to use guide copy** (`viewer/studio/pages.js`): updates the built-in walkthrough to describe the full-page Library, Quick Preview, step-by-step journey rail, Compare tools, and Export modal.
- **Studio: unified Export modal** (`viewer/studio.html`, `viewer/studio/app.js`, `viewer/studio/studio.css`): replaces the dense bottom export card with a focused Export dialog offering model-version selection, live stats, segmented `GLB` / `Roblox Studio` / `3D Print` format tabs, and local `Show in folder` / `Copy path` actions.
- **Studio: move Ultra detail into 3D model / Finish steps and auto-show skeleton on Rig** (`viewer/studio.html`, `viewer/studio/viewer.js`, `viewer/studio/app.js`, `viewer/studio/studio.css`): places the Ultra detail controls inside the 3D model and Finish steps instead of the bottom export card, and automatically toggles the skeleton overlay when inspecting the Rig step.
- **Studio: scannable Finish detail cards and compact Animate move picker** (`viewer/studio/steps.js`, `viewer/studio/studio.css`): adds 4 quick detail preset cards (`Light`, `Game`, `High`, `Full detail`) synced with the Finish preset menu, and replaces the wall of 27 move chips with a clean move dropdown and compact list of added moves.
- **Studio: 3-column step-by-step Asset Workspace with journey rail** (`viewer/studio.html`, `viewer/studio/views.js`, `viewer/studio/app.js`, `viewer/studio/studio.css`): adds a left step-journey rail (`Picture → 3D model → Finish → Rig → Animate → Skins`), a centered step banner over the 3D stage, and a right panel focused on only the selected step with a `Next` action.
- **Studio: full-page Library card grid and hash navigation** (`viewer/studio.html`, `viewer/studio/views.js`, `viewer/studio/app.js`, `viewer/studio/studio.css`): moves the Library out of the narrow sidebar into a full-page responsive card grid with `Library` / `Create` top navigation and `#library` / `#create` / `#asset=<id>` routing.

### Fixed
- **Auto-rig: vectorize `clean_skin_weights.py` distance pass for high-poly / grey shapes** (`scripts/clean_skin_weights.py`): replaces the per-vertex Python distance loop with chunked NumPy segment distances so post-rig weight cleanup finishes in seconds even on ~1M-triangle grey or raw meshes.
- **Studio: do not mark Paint as done on a rigged grey shape and note re-rigging** (`viewer/studio/views.js`, `viewer/studio/steps.js`): keeps `Paint` as ready (not done) when a `shape_only` model is rigged, and informs the user that painting later creates a new version that will need rigging again.
- **Studio: require Paint before Finish on grey shapes** (`viewer/studio/library.js`, `viewer/studio/views.js`, `viewer/studio/steps.js`): marks `Finish` as waiting (`later`) and points to `Paint` first on untextured `shape_only` models instead of offering Finish on a grey mesh with no textures.
- **TRELLIS.2 `--shape-only`: rebuild and cut grey shape GLB to ~1M triangles** (`scripts/trellis_space_generate.py`, `scripts/trellis_cuda_generate.py`): runs `cumesh` hole-fill + narrow-band dual-contouring rebuild + 1M-triangle simplify and consistent face orientation on the exported grey GLB while leaving `*_shape.pt` untouched.
- **Pixal3D `--shape-only`: rebuild and cut grey shape GLB to ~1M triangles** (`scripts/pixal3d_generate.py`): uses `trellis-cli`'s narrow-band remeshed surface dump, simplifies it to ~1,000,000 triangles, and drops loose specks while leaving `.shape.bin` untouched for Paint.
- **Studio: fix `activeView` reference when reopening the last-viewed asset from the Library** (`viewer/studio/app.js`, `viewer/studio/views.js`): uses `activeView` (replacing undefined `viewMode`) via `shouldOpenFromLibrary` so clicking the card you just returned from reopens cleanly without a `ReferenceError`.
- **Studio: allow reopening the last-viewed asset from the Library** (`viewer/studio/app.js`): clicking the card for the asset you just returned from now reopens its workspace instead of being ignored while `viewMode !== 'workspace'`.
- **Studio: align Library card step count and pips with 6-step workspace** (`viewer/studio/views.js`, `viewer/studio/app.js`): derives Library card step counts and progress pips from `journeySteps` so Library cards (`X of 6 steps`) match the workspace journey rail (`Step X of 6`).
- **TRELLIS.2 Mac split mode: enforce cut-out check and write provenance sidecar** (`scripts/trellis_space_generate.py`): validates transparent cut-out input and writes `<out>.provenance.json` via `_write_records` in both `--shape-only` and `--paint-from` modes.
- **TRELLIS.2 split mode: load shape caches with `weights_only=True` and decode under `torch.no_grad()`** (`scripts/trellis_space_generate.py`, `scripts/trellis_cuda_generate.py`): avoids arbitrary pickle deserialization when loading `*_shape.pt` bundles and prevents autograd graph retention during grey-shape mesh decode.
- **Studio: flow `.stage-banner` inside `.hud.tl` to prevent title overlap** (`viewer/studio.html`, `viewer/studio/studio.css`): moves the step badge (`PAINT · STEP 3 OF 6`) into the top-left HUD flow above the asset title so it never collides with long titles at 1440px, 1024px, or narrow viewports.
- **Studio: reset Clay view when leaving `3D shape` or reopening an asset** (`viewer/studio/app.js`): clears Clay mode on `Animate`, `Skins`, model-pill switches, asset reopening, and `Open GLB` so painted models never stay stuck in grey clay.
- **Studio: fix Library status-dot CSS collision with `.progress` overlay** (`viewer/studio/views.js`, `viewer/studio/studio.css`, `viewer/studio/app.js`): renames the in-progress dot tone from `.progress` to `.in-progress` so in-progress Library cards no longer render a large orange circle over the `Preview` button.
- **Studio: send back picture for Pixal3D shape-only and repaint runs** (`viewer/studio/steps.js`): appends `asset.back` to `/api/generate` form uploads when using Pixal3D so front+back shapes keep their back view during both grey shape generation and `Repaint this shape`.
- **TRELLIS.2 Paint: use 1024 picture conditioning for 1024+ shapes** (`scripts/trellis_space_generate.py`, `scripts/trellis_cuda_generate.py`): matches upstream TRELLIS.2 by passing `1024` conditioning resolution to `get_cond` whenever `pipeline_type != "512"`.
- **Backend catalog: include `trellis` id in `SPLIT_SHAPE_PAINT_IDS`** (`viewer/backend_catalog.py`): `/api/catalog` now reports `supports_split: true` for TRELLIS.2 so the Studio UI surfaces its shape-only option.
- **Studio: remove platform-specific time estimates and tighten UI copy** (`viewer/studio.html`, `viewer/studio/create.js`, `viewer/studio/pages.js`, `viewer/studio/app.js`): removes Mac-only minute estimates from Ultra detail and Front+back hints so copy applies cleanly across Mac, NVIDIA, and AMD, updates "Runs on your Mac" to "Runs on your machine", and spells out "triangles" in the export summary.
- **Studio: fix Compare restore, source-picture pill overlap, left-edge tooltips, and Library filter dropdown width** (`viewer/studio.html`, `viewer/studio/studio.css`, `viewer/studio/app.js`): ensures exiting Compare always reloads the active model (even from Skins), flows `Front`/`Back`/`Original` cleanly below the model switcher so pills never occlude, anchors left-edge tooltips with `.tip-right`, and prevents Library filter selects from stretching to 100% width.
- **Studio: fix source-button tooltip stacking, remove duplicate step headings, and polish spacing** (`viewer/studio/studio.css`, `viewer/studio/create.js`, `viewer/studio/setup.js`): fixes tooltip z-index stacking on `Front`/`Back`/`Original`, hides redundant step titles inside the focused step panel, adds breathing room above the Skins CTA, collapses the Library picture picker after choosing a picture in Create, and updates stale "Props tab" copy in Setup.
- **Studio: restore active model when exiting Compare mode** (`viewer/studio/app.js`): clicking `Done` (or pressing `Escape`) in split-screen Compare now restores the active step's model and face count instead of leaving the Left compare model loaded.
- **Studio: always show Skins in the journey rail with clear status** (`viewer/studio/views.js`, `viewer/studio/app.js`): keeps Skins visible as an optional step on every character/prop workspace (with the full Skins panel for finished Pixal3D models and a plain-English reason when not yet eligible).
- **Studio: clear stale workspace state on Open GLB and Library return** (`viewer/studio/app.js`): resets split-screen compare, picture overlay, Original inset, step banner, and journey steps when opening a standalone local GLB or returning to the Library.
- **Studio: return to Library when closing sheets and give Create full width** (`viewer/studio/app.js`, `viewer/studio/studio.css`): closing `Create`, `News`, `Activity`, `Add-ons`, `How to use`, `About`, or `Report a bug` opened from the Library now returns cleanly to the Library instead of an empty workspace, and `Create` hides both side rails.
- **Studio: polish Library filter bar, compare badges, and source-picture placement** (`viewer/studio.html`, `viewer/studio/studio.css`): removes stale sidebar filter rules so Library filters lay out inline, pins source picture thumbnails to the upper-left so they never overlap animation playback or overlay controls, centers split-screen compare labels clear of the top gizmo, and aligns wide rows in the Export stats grid.

## [0.8.1] - 2026-12-26

### Fixed
- **Ultra detail (MLX) failed on a fresh install with `No module named 'skimage'`**: setup now installs everything the MLX code asks for. If you installed Ultra detail on a Mac with 0.8.0, open Setup & Status and run its setup again; the weights are kept. (#335, thanks @ducnt3; reported by @pcampbell83 in #334)

## [0.8.0] - 2026-12-23

### Added
- **Studio Fast/Best Ultra detail pills and Vertex paint / Bake & Paint API routes** (`viewer/assets_api.py`, `viewer/ultra_detail_api.py`, `viewer/generate_api.py`, `viewer/studio/model-switch.js`, `viewer/studio/library.js`): adds separate **Ultra Fast**, **Ultra Fast Painted**, **Ultra Fast Baked**, **Ultra Best**, **Ultra Best Painted**, and **Ultra Best Baked** switcher pills, `POST /api/ultra-detail/vertex-paint` and `POST /api/ultra-detail/bake` (marked `STUDIO_ONLY`), and real error forwarding instead of generic footer lines. (#332)
- **Full-resolution vertex paint with Pixel Match and `float32` linear GLB export** (`image_to_3dlab/vertex_paint.py`, `scripts/paint_vertex_colors.py`): transfers starter mesh colours (plus optional vertex-level Pixel Match from `.svviews`) onto multi-million-triangle Ultra detail sculpts without UVs, exporting `float32` linear `VEC3` `COLOR_0` with an explicit matte dielectric PBR material (`metallicFactor: 0.0`, `roughnessFactor: 0.85`). (#332)
- **Studio UI and API for Ultra detail and 3D print export** (`viewer/ultra_detail_api.py`, `viewer/studio/ultra_detail.js`, `viewer/generate_api.py`, `viewer/studio.html`, `viewer/studio/app.js`): adds **Export for 3D print** (`.3MF` / `.STL`, height in mm) and the **Ultra detail** panel (**Fast** / **Best** toggle, progress readout, Cancel) right inside the Studio model card. (#332)
- **`afultradetail_torch` PyTorch bf16 SDPA backend for NVIDIA** (`image_to_3dlab/afultradetail_torch.py`, `scripts/afultradetail_torch_worker.py`): zero-compile pure-PyTorch runner reusing the exact same safetensors weights as Apple Silicon MLX, wired into `scripts/ultra_detail_generate.py --engine auto|mlx|torch`, `scripts/bootstrap_ultra_detail.py`, and Setup & Status on NVIDIA. (#331)
- **Ultra detail Apple Silicon MLX backend and CLI** (`image_to_3dlab/ultradetail_mlx.py`, `scripts/ultra_detail_generate.py`, `scripts/ultra_detail_mlx_worker.py`): supports **Best** (`1024`, `w32`, 15 steps) and **Fast** (`512`, 15 steps) modes with lossless inference optimizations, optional visibility culling (`--cull`), `ASSETFURNACE_MODELS` support, and provenance sidecar writing. (#329)
- **Ultra detail in Setup & Status and provenance** (`image_to_3dlab/provenance.py`, `scripts/bootstrap_ultra_detail.py`, `viewer/backend_catalog.py`, `viewer/download_api.py`): adds the `ultra-detail` licence profile (MIT refine-only route + DINOv3 License) and Setup & Status cards for **Ultra detail** (Best 1024 + image encoder, ~5.9 GB) and **Ultra detail — Fast** (optional 512 weights, ~2.8 GB), storing weights under `ASSETFURNACE_MODELS/ultra-detail/` (or `vendor/ultra-detail/models/`) with opt-in download and clean uninstall. (#328)
- **3D print export helper and CLI** (`image_to_3dlab/print_export.py`, `scripts/export_3dprint.py`): drops tiny floating specks, turns closed parts outward, rotates Y-up models to Z-up, scales to a chosen height in millimetres on Z = 0, writes indexed `.3MF` (default, standard library only) or binary `.STL`, and reports open and non-manifold edge counts. (#327)
- **High-detail bake helper and CLI** (`image_to_3dlab/highdetail_bake.py`, `scripts/bake_highdetail.py`): aligns a raw high-detail sculpt to a starter mesh, decimates (using `pyfqmr` when available, else `fast_simplification`), unwraps UVs with `xatlas`, and bakes colour, roughness/metal, and tangent normal maps via headless Blender, with optional Pixel Match finishing. (#327)
- **A contributing guide and a short pull request form** (`CONTRIBUTING.md`): what we merge, what works better as an add-on, and how to get help. (#324)
- **Studio: a model built from four pictures shows all four** (front, right, back, left) under "View pictures";
  it showed only front and back. The sides are the pictures the build was made from (its record's `right_input` and
  `left_input`, when they are under `output/`), else the ones it read, kept in its `.svviews` folder. (#316, thanks @matthewschwarze)

### Fixed
- **Windows CI stores `uv` cache and temp files on `RUNNER_TEMP` (`D:\`)** (`.github/workflows/pre-commit.yml`): writes `UV_CACHE_DIR`, `TEMP`, and `TMP` to `GITHUB_ENV` (fixing workflow-level `runner.temp` parse failure) so GitHub's `windows-latest` runners stop filling `C:\`. (#332)
- **Listed `paint_vertex_colors.py` in `scripts/README.md`** (`scripts/README.md`): satisfies the scripts registry check. (#332)
- **Studio Ultra detail UX, matte clay preview, and camera preservation** (`viewer/studio.html`, `viewer/studio/studio.css`, `viewer/studio/ultra_detail.js`, `viewer/studio/viewer.js`, `viewer/studio/app.js`): collapses the **Ultra detail** card by default (auto-opening while running) with visible 1-line helper labels for **Vertex paint** and **Bake & Paint**, previews unstyled default-material GLBs as neutral matte clay instead of pure white metal, always sends the raw starter mesh to Ultra detail, auto-loads finished outputs, and preserves camera orbit when switching pills on the same asset. (#332)
- **`afultradetail_torch` works with `transformers` 5.x DINOv3 and loads 3.7× faster on CUDA** (`scripts/afultradetail_torch_worker.py`): falls back from `rope_embeddings` to `rotary_emb`, wraps `build_bonfire_cache` in `@torch.inference_mode()` to accept inference-mode DINOv3 tensors, and casts checkpoint tensors to `bf16` on the target device with `assign=True`. (#332)
- **Ultra detail handles `--target-faces 0`, RGB front pictures, and rigged helper spheres** (`scripts/ultra_detail_mlx_worker.py`, `scripts/ultra_detail_generate.py`, `scripts/blender_visibility_cull.py`): avoids simplifying meshes to zero faces when no target is set, auto-reuses `.svviews/view_000.png` (or cuts out the front image) when given an RGB picture, and excludes Blender's `glTF_not_exported` helper sphere during visibility culling. (#332)
- **Walks no longer raise the arms on short, wide characters** (`scripts/arm_clearance.py`): a body that measured thicker than the gap its arms leave at rest (a caped frog, a robed mushroom) pushed every walk's arms out like wings, 60-105 degrees. The body outline is now trimmed to that rest-pose gap, so arms swing at about the angle the character was built with. (#321)
- **Characters with big boots or long feet no longer hop when they walk** (`scripts/kimodo_retarget.py`): pointing toes-down at push-off, as the motion does, a long boot went through the floor and the whole body was lifted clear on every step (a gnome's hips bobbed 13% of his height). The foot now tips up at the ankle instead, never past the angle it was built with, and the body is lifted only for what is left: his walk bobs 4%, a jog 3%. (#322)
- **The installer's tests no longer send install counts** (`tests/test_install_script.py`): where `curl` was found, a test run posted its pretend installs to the live anonymous counter. Tests now turn the counts off unless they use a counter of their own. (#323)
- **Preview renders of a rigged model no longer show Blender's helper sphere.** Blender's glTF importer adds a 1 m
  bone-shape sphere at the origin to every rigged model (collection `glTF_not_exported`, not in the file);
  `scripts/blender_render_asset.py` took it into its render scene, drew it and framed the figure with it (a 0.9 m
  figure beside a 2 m sphere). It now imports without it, and keeps that collection out on an older Blender. (#315, thanks @Ahnyth)

## [0.7.0] - 2026-12-03

### Added
- **Cameras inside the GLB** (`image_to_3dlab/glb_views.py`): a model can carry the cameras and pictures it was built from, so Pixel Match works from the file alone. The pictures are stored as lossless WebP (every pixel as saved, about a third smaller than PNG), adding about 0.5 MB for front + back and 1.5-3 MB for four views; other glTF readers ignore them. `python -m image_to_3dlab.glb_views embed|extract model.glb` adds them to an older model or takes them out as a `.svviews` folder.
- **Pixal3D builds keep their cameras inside the GLB**: a model built from pictures now carries them (the `.svviews` folder stays beside it too), so it can be painted from them anywhere it goes.
- **Outline check** (`scripts/outline_check.py`): lays a model over the pictures it was made from, with the generator's own cameras, and says which parts stick out past the figure's outline, how far, which way and where on the model; it can mark them in red over the pictures. Such a part is the generator's guess: a tail built longer than the picture, a second sole glued under a boot. It only reports. Works on a Finish run folder, on a Pixal3D model with its saved pictures, or on any model with `--views`.
- **Pixel Match: `--keep-top-paint`** leaves surfaces that face up and that no picture sees (a hat's brim, shoulders,
  the top of the hair) in the generator's own paint. The pictures' cameras stand level with the subject, so they never
  see those tops, and the local colour match shifted them like whatever the pictures see nearby: a wizard's dark violet
  brim beside a light hat band turned teal. Faces turned sideways still take the shift, so the head's sides under the
  brim keep their correction. Off by default.
- **Build from four pictures** (`scripts/pixal3d_generate.py --right --left`): front, right side, back and left side
  instead of front and back, every view at one shared scale. Front and back say nothing about how deep a subject is,
  so animals came out too short or with a second pair of ears or legs, and figures with boots got made-up shoe plates;
  from four views they come out right. **Pixel Match is off by default for a four-view build**: its paint can drift
  around a face. `--pixel-match` (on `pixal3d_generate.py`, or later on `retopo_repaint.py`) turns it on to try it,
  and so does the Finish setting `four_view_pixel_match`. Front-and-back builds keep Pixel Match as before.
  Skins currently support one- and two-view builds.
- **`scripts/make_side_views.py` draws those side pictures** with the studio's own picture engine: the right side from
  the front picture, the left one its mirror (or drawn too with `--draw-left`, for a tail curled to one side), so both
  agree on the length. `--four-legged` draws a side again until the legs stand apart (`image_to_3dlab/leg_check.py`):
  legs that touch in a picture build as one lump.
- **`pixal3d_generate.py --sides-paint safe`** for a figure's drawn sides: they paint only the ears, the side hair, the
  arms, the hands and the legs, never the face and never the body between the neck and a little below the hands, where
  a drawn hand or a drawn profile eye never sits exactly where the model has it (a drawn hand was painted onto a coat
  beside the holsters, a profile eye onto the brow as a second eye). The neck, the arms and the fingertips are read off
  the front picture's cut-out, so no rig is needed (`image_to_3dlab/side_paint.py`); `photo_paint.py --sides` sets it
  for a model painted again. `--sides-paint none` (or `--sides-shape-only`) lets the sides shape the model only;
  `all`, the default, is right for real side photos and a vehicle's doors and lettering.
- **`scripts/strand_score.py`** counts the hair strands a Pixal3D figure has in front of its face (a sheet floating a few millimetres before the skin where the front picture shows the face, painted unlike the picture), so the cleanest of a few tries of one character can be kept; `image_to_3dlab/strands.py` holds the rule. Reports only.
- **`scripts/normal_map_facets.py`** says whether a finished model's shading breaks at its triangle edges, the facets a normal map baked against flat shading (or hard normals) leave: it reads the shading normal on both sides of each edge and compares the jump with the edge's angle. Models whose facets show keep 33-47 % of it, smooth ones 14-22 %, so 30 % is the line. Reports only.

### Fixed
- **Rig and move steps no longer fail after finishing on Linux**: Blender's Python module could crash while Python shut down, after the model was saved, and the step was read as failed. The skin-weight clean-up and the move retargeter now exit straight after saving, as the CUDA generator already does.
- **Rig and move records name their file**: the licence record beside a rigged or animated model now carries the model's file name and hash, as every other step's record does, so tools that check a file against its record accept it.
- **Rig: a skeleton that misses a leg is rigged once more.** The auto-rig is not deterministic: now and then it hangs
  one leg off the spine and leaves the bones unnamed, and the same model rigs right the next time (two of seven first
  rigs of a batch of bosses). When the rig has no humanoid shape but the model is meant as one (Create's "character",
  a `humanoid=yes` field, or a model standing on two separate feet, measured from its mesh by `scripts/rig_check.py`),
  Rig runs once more and keeps the humanoid try, or the first when the second is no better. Pets, birds, slimes and
  props are rigged once, as before.
- **The background remover no longer cuts a glowing eye out of a face.** On a close crop of a face (as the Hero route
  makes) BiRefNet-lite cut a bright cyan eye away as if it were background, and the 3D build got a hole there. A hole
  closed in by the subject on every side whose pixels are not the picture's backdrop colour is now given back; a real
  see-through gap (a trigger guard, a cup's handle) shows the backdrop and stays cut, and so does any hole larger than
  2 % of the subject.
- `scripts/blender_reunwrap_bake.py` bakes again on Blender 5.2: it picked its bake target with
  `is`, which never matches a Blender node there, so nothing was baked and the re-unwrapped
  model came out all black. It compares with `==` now.
- The installers' fallback when the locked PyTorch is not on PyTorch's CUDA index works again: dropping torch from the lock left its `--hash` lines behind, and the install stopped with `Unexpected '-'` (#276).
- **Add-ons on Windows: installing a new version over an old one works**, and an install leaves no temporary clone
  behind in `addons/`. Git keeps a clone's objects read-only on Windows, so replacing an installed add-on stopped with
  "Access is denied", and each planned or failed install kept its `.<id>-install-*` folder; every removal of a cloned
  folder now clears the read-only flag first, as `addon remove` already did.
- The shared Blender bake supports 500 triangles for distant props, including Game-ready's 1,200 / 500 preset.
- Finish accepts custom triangle counts from 500 for any model, including characters.
- **"Turn off" on the first-start usage card turns the counts off.** It only marked the card as seen, which is what
  lets the daily count go, and left the counts on until you unticked the box on About. "See exactly what's sent" no
  longer counts as a yes either: it opens About, and the card is back at the next start until you choose.
  If "Turn off" cannot be saved, the card stays and says so.
- **A generation no longer hangs when its progress cannot be read or its log cannot be written.** One output line the
  progress reader did not expect, or a full disk under `run.log`, stopped the studio reading the generator's output;
  the generator then waited at its next print and the job showed "Working…" for good. The reader now carries on, and a
  debug run's log says once what it could not read.
- **TRELLIS.2 models made on a Mac carry their licence record.** That route wrote only its run file, so the model had
  no `.provenance.json`, and what Finish or Fix a spot made from it was marked "Unverified — source licence
  unavailable". It now writes the same record as the NVIDIA and AMD routes (the TRELLIS.2 and DINOv3 licences, our
  background remover, BRIA not loaded), also when a run is resumed from saved latents or a decode bundle. A
  resumed run's record says it was resumed and still names the remover (for an older bundle, only when the first
  run's own file names that bundle; otherwise it says the remover is not known, rather than leaving it out as if
  none was used), and it takes the picture as its input only when its hash proves it is the one the model was made
  from; otherwise the bundle is the input on record.
- **Add-on tools take their turn, and Cancel stops all of them.** A tool run from the studio could start beside a
  generation, a picture or Finish and fight it for memory; it now waits like every other big job ("a generation is
  running; wait for it to finish"), and they wait for it. Cancel stopped the tool but not what the tool had started
  (Blender's helpers), so the run stayed "cancelling" until those ended by themselves; the whole group is stopped
  now, and stopping the studio stops a running tool too. A tool that ignores Cancel is stopped for certain after
  ten seconds, and one left running by a studio that was killed is stopped when the studio next starts (when the
  note that makes this possible cannot be written, the run's log says so and names the process). A run that
  could not start at all no longer blocks every later one with "already in progress" until the studio restarts,
  and one that fails on the way (a log line that cannot be written, output that is not text) stops its tool, and
  still reports its error after ten seconds even when the tool cannot be stopped.
- **Starting the studio no longer stops a program that only shares a finished job's number.** At start the studio
  stops any job a killed studio left running, found by the process number it noted. When that job had ended long
  ago and the number had gone to another program since (a terminal's shell, say), that program and everything it
  had started were stopped instead. Each job now also notes when it started, and only a process that started then
  is stopped. The same goes for the studio that started the job: when that studio was gone and its number had gone
  to another program, the job counted as still looked after and was left running for good. A rig rebind's note
  also names the studio running it, as every other job's does, so a second studio starting up leaves it alone.
  On Windows, a job that had ended but that another program still held open counted as running; it now counts
  as ended. A left job that ignored the stop was logged as stopped and its note removed while it ran on; it is
  now forced after ten seconds, and a job that still runs keeps its note so the next start tries again.
  Notes written before this change are handled as before. A note naming no possible process (0, say, in a
  damaged file) is set aside: it made the studio stop its own process group as it started.
- **A job that cannot start no longer blocks every later one.** When the studio could not start the worker for a job
  (the system had no threads left), the job stayed on the books as running and every later one was refused until the
  studio restarted; for a setup the installer also ran on with nothing reading it. It now ends as an error, says why
  (always as a 409, with the reason), and frees its place. This covers generations, Finish runs and resumes, prop bakes, rig rebinds, auto-rigs and moves,
  setups and the Blender and gltfpack installs, pictures (a back view, a brush, a skin try), engine downloads, skin
  builds and plans. A setup whose installer cannot be launched at all (a missing program) is answered with the
  reason and no longer leaves every later setup refused.
- **Resuming a Finish run answers on Windows.** A resume that sent a body (as agent tools can) got a dropped
  connection on Windows instead of its answer, a refusal's reason most of all. The studio now reads the request
  before it answers.
- **A job that fails partway no longer leaves its worker running.** A generation, a picture, a skin build or an engine
  download that failed after its worker started (the generator, sd-cli, the repaint, the downloader) ended as an error
  but left that worker running, with nothing reading it and nothing to find it later. It is now stopped first. A
  worker that ignores being asked to stop is forced: Finish runs, prop bakes, rig rebinds, auto-rigs and moves used to
  free their place while it ran on beside the next job. A failed job also no longer reads as finished while its
  worker is still being stopped, so the next big job no longer starts beside it during those seconds. A generator
  that cannot be stopped now says so in its log, as every other job's worker does.
- **A pid note that cannot be removed no longer holds a job's place.** Each running job leaves a pid note so a later
  studio start can find it. The note is now removed only once the worker has stopped, and a note that cannot be
  removed no longer leaves the worker running, the job's place taken, or a finished download looking unfinished.
- **Cancel on a skin build stops a repaint that ignores it.** Cancel asked once; a repaint that ignored it kept the
  build running and holding its place. It is now forced after ten seconds, also when Cancel lands just as a step
  starts, and when the repaint itself quits but a program it started carries on.
- **A skin that has just finished no longer reads as interrupted.** For a moment after a skin build ended, done,
  cancelled or failed, the skin could still read as building and show "The build was interrupted". The build now
  saves the skin before it reads as ended. A skin that cannot be saved ends the build as an error and frees its place.
- **Finish waits for every other big job.** A new Finish run only waited for a generation, setup, a prop bake or
  a rig run, so it started beside a picture being made, a rig rebind, a skin or an add-on tool and fought it for
  memory. It now follows the same rule as every other job, as resuming a Finish run already did.
- **Setup waits for every other big job.** Installing Blender or gltfpack, and the Mac TRELLIS.2 setup, only waited
  for a generation, so they could start beside a picture, Finish, a prop bake, a rig run, a skin or an add-on tool,
  though all of those wait for a setup. They follow the same rule now.
- **An engine is not set up, rebuilt or removed under a running job, and nothing starts while one is being set up.**
  Setup & Status only refused a second download: an engine could be rebuilt, or its weights deleted, while a
  generation was using it, and a generation could start on an engine that was still downloading or building.
  Download, Rebuild and Remove now wait for every big job, and every big job waits for a download or a build
  ("setup is running; wait for it to finish"). **This means nothing else can be made during a download**, however
  long it takes; Cancel still works at any time.
- **An engine is not removed during another setup or another engine's download.** Engines share some weights, so
  removing one could delete files another's download was writing. Remove now waits for both.
- **Two big jobs can no longer start at the same moment.** A start asked whether it had to wait, and only seconds
  later (once its upload was read, or its picture cut out) was the job on the books. A different job that asked in
  between saw nothing running and started too. Asking now takes the slot in the same step and keeps it until the
  job is on the books, for every kind of job.
- **Two add-on tools can no longer start at the same moment.** Two requests arriving together both started a tool,
  and stopping the studio then stopped only the later one. The check and the start are one step now.
- **A new skin that cannot start leaves nothing behind.** Asking for a skin while something else was running, or
  before the picture engine was set up, answered "wait" or "not installed" but still kept an empty skin on the
  model; asking twice kept two. The skin is now kept only once its first picture has started. And a new try
  on an existing skin whose picture does not start (it lost the start to another picture, or anything else stopped
  it) leaves the skin as it was, approvals included,
  also when the try that won was on the same skin. An approval made while a try of the same skin is starting no
  longer writes over that try or gets written over by it, and a skin deleted at that moment stays deleted.
- **A request that is not a JSON object gets an answer.** Sent a list or a number, the studio closed the connection
  without a word, so a script or an agent could not tell what was wrong. Making a picture or a back view, renaming,
  hiding, deleting or picking a main version in the Library, using or deleting a kept back, the bug report, the
  usage choice and Show in folder now all answer "expected a JSON object".
- **Stable Fast 3D's licence is described one way.** The Setup card said "non-commercial under $1M revenue", the
  setup script "free under $1M annual revenue", and the record written beside each model "Commercial registration
  required". The card now names the licence and links to it, like every other card, and agents are told the same.
  The setup script keeps its $1M line and adds the record's two conditions word for word. The record is unchanged.
- **Create says what is missing before it starts.** A plan was only checked for Blender. A missing picture engine,
  3D engine or auto-rig showed when the run reached that step: the auto-rig only after the picture, the model and
  Finish had been made. The studio now names everything the chosen steps still need in one answer ("Before this
  can start, set up: a picture engine (for Picture); the auto-rig (for Rig and Animate)…") and starts nothing
  until they are set up. Agents get the same answer.

### Security
- **Add-ons page: links from the add-on list are checked.** The author, Source and Site links were put on the page as
  written. They are now shown only when they are plain `https://` addresses, and the list reader drops anything else.

## [0.6.0] - 2026-11-18

### Added
- **Add-ons: "Partly run-checked"**: when only some of an add-on's tools could be test-run (the others need a picture or
  model file), the studio, command line, install plan and agent tools say so and name the tools that were not run.
- **Add-ons: "Not run-checked"**: a Listed add-on we could not test-run on a clean machine now says so in the studio, the
  command line, the install plan and the agent tools; one that passed the test run says "and a test run".
- **Add-ons (core + CLI)**: install and run someone else's repo with an `addon.json` via
  `./lab addon list|add|remove|run`. Listed add-ons are pinned to an exact commit, verified
  on clone, and run with `HF_HUB_OFFLINE=1`. The core writes the `.provenance.json` sidecar.
- **Add-ons studio UI**: a dedicated Add-ons page linked from Setup lists reviewed add-ons
  (installed first) with author, summary, links, star rating, Install/Remove and inline tool
  cards. The Library labels models "made with <add-on>" from their provenance sidecar.
- **Add-ons for agents**: `list_addons`, `install_addon` and `run_addon` MCP tools call the
  same studio API as the UI; `install_addon` asks before installing, and `run_addon` returns
  a run id to poll with `run_status`.
- **Add-on pictures**: an add-on's card in the studio shows a picture of what it makes, and `list_addons` gives agents the link.
- **`--unlisted`**: the way to install an add-on that is not on the list (it is marked Unknown). `--unreviewed` still works.
- **Verified, Listed or Unknown**: every add-on now carries one of three labels, the same words in the studio, the command line, the agent tools and the install plan, and in the licence record of what it makes. The old yes/no "reviewed" flag is gone.
- **Cloud or on this machine**: every add-on says whether it runs on your machine or uses the cloud. The studio shows a badge, and the install plan says plainly when your models would be sent off this machine.
- **Add-ons author guide** at `docs/add-ons.md`: how to write an `addon.json`, what v1
  add-ons can do, how to test locally, and the rules for being listed.

### Fixed
- **Add-ons on Linux**: an add-on whose run command names its script by a bare file name (`-P crate.py`) now finds it, so the list's test run can run it.
- **Add-ons docs**: "Getting listed" now describes the submit page, not a pull request on the list repo (those are closed).
- Installing an unreviewed add-on no longer fails when its repo name differs from its id.
- An add-on you installed without review is no longer shown as reviewed just because a listed add-on has the same name.
- A model made by an add-on now keeps the licence of the model that went into it, including restrictions such as "not licensed in the EU, UK or South Korea". A model with no licence record counts as unverified. The record also holds a fingerprint of the result file.
- Prop finishing writes file paths with forward slashes on every system, so its manifest reads the same on Windows.

### Changed

- **Finish spends its faces on what is seen.** Pixal3D builds a second wall a few millimetres inside the first, and Finish's remesh kept both: on a knight figure 56 % of a 60,000-face Finish could not be seen from anywhere. The classic route now drops every face no ray from outside reaches, right after the remesh, so the same budget lands on the surface (7 % left, mostly deep creases) and the bake gets about twice the faces where it shows. It adds about 40 s to a 60,000-face Finish; `--keep-inner` (`scripts/retopo_repaint.py`) or `keep` as `blender_retopo_bake.py`'s tenth argument turns it off. Pixal3D's own clean-up route is unchanged.

## [0.5.11] - 2026-11-17

### Added
- **Export for Roblox**: a button under a model's stats (and `export_roblox` for agents, and
  `scripts/export_roblox.py`) makes a copy Roblox Studio imports at the right size, with PNG
  pictures and the four surface pictures loose for a SurfaceAppearance. It checks the model
  against Roblox's limits (20,000 triangles per mesh, 4,000 for a wearable item) and says
  plainly what won't fit. Rigged characters keep their skeleton but stand still: Studio
  plays our moves wrongly, so they are left out for now.
- Rig: a **Bone names** choice. **Unity Humanoid** gives the body bones Unity's names (Hips,
  Spine, ... LeftToes) and keeps at most four weights a vertex, so Unity maps the avatar on its
  own; hair, capes and gear keep their names under the nearest body bone. Also for agents
  (`advanced={"bone_names": "unity"}`), and `scripts/name_bones.py` does it for a model rigged
  before. The names live in `image_to_3dlab/bone_names.py`, one table per engine (#237).

### Fixed
- The Windows installer's anonymous started / stopped / finished count reaches the site.
  Its message was split apart on the way to curl, so the site turned every one away.
- Stable Fast 3D's setup says its real size (about 5.5 GB with the CLIP model), and on AMD a
  Hugging Face refusal says to sign in and accept the terms, not just that setup stopped.
- Stable Fast 3D models are marked as facing front, so a prop sheet made with it splits in
  the right order.
- Choosing Unity bone names can no longer turn a finished rig into a failed one.
- A rig asked for Unity bone names whose skeleton is not a humanoid keeps its numbered names,
  and its record now says so (and why) instead of claiming Unity names.
- Rig runs on RTX 40 cards again. The new card check refused them, because the torch we
  install carries code for sm_86 and sm_90 but not sm_89; code for an earlier card of the
  same family runs on a later one, so it now counts.
- Picking an option in Create no longer leaves an error in the browser console, and the panel
  puts its scroll position back itself instead of relying on the browser to keep it.
- Dropping the surface maps for a phone now makes the file smaller, as promised. The colour
  picture came out with an unused see-through layer, which kept it as a large PNG: a light
  chest was 1.7 MB with them dropped against 1.5 MB with them kept.
- Setting up Stable Fast 3D or TRELLIS.2 says what actually stopped it. A Mac without libomp
  was told to sign in to Hugging Face, because those setups mention that their model is gated
  before they begin; it now shows the line that says to install libomp.
- Hunyuan3D-MLX (Xiong) builds models again from Create. The run stopped at once and showed
  "Working…" for good, with Cancel unable to stop it. A run that cannot start now says why.
- Wave, Jog, Jab, Sit down, Fighting stance, Punch combo, Strafe left and the "take B" moves
  show in the Library again. They were made and saved, then hidden as spare takes of
  another move, so a character looked as if the move had never been added.
- Stable Fast 3D models face the front, like every other engine's. They came out turned the
  other way round: a prop showed its back as its front in the studio, and in a game engine
  each SF3D file faced away from the ones Pixal3D and Hunyuan made.
- Stable Fast 3D makes models on a Mac again. Setup now also fetches the CLIP model SF3D uses
  to guess materials (605 MB, MIT), which it showed as ready without and then failed on its
  first run; and its texture baker no longer crashes under current PyTorch
  (`scripts/patch_sf3d_mps_queue.py`, applied by setup, which rebuilds an older install).

## [0.5.10] - 2026-11-13

### Added
- The installer counts one anonymous **started / stopped / finished** event (no id, no
  address) so a machine it turns away, like an old graphics card, is not invisible.
- Usage counts now also say which graphics card was used (a product name, never an
  identifier), which of a short list of choices were picked (Hero, 512 px, surface maps off,
  skins, cleanup mode...), and why jobs failed, as one of a fixed list of kinds (card too old,
  missing package, out of memory, download, crash, other). The error text itself never leaves
  the machine.
- The usage statement is one sentence, in the same words, in the first-start notice, on the
  About page, in the README and in both installers: "We collect anonymous data to make
  AssetFurnace better: which steps you run, whether they work, and what computer you use.
  Never your pictures, prompts, files or anything private. Turn it off any time on the About
  page. See exactly what's sent."
- Finish offers Height (m), with 1.8 m for characters and optional sizing for props.
  Models are centred on the floor before rigging.
- Finish's Advanced panel (and the agent tools) can pick how a Pixal3D model is cut down to
  its face count: Fast, Rebuild (keeps thin parts from tearing), or Auto.
- A single prop can stand upright at Finish: it straightens a prop that leans because the
  picture was taken from above. On by default for props; turn it off if it is meant to lean.
- Finish has a **game budget**: pick 512, 1024, 2048 or 4096 px and the model's colour and
  normal maps are that size instead of 2048, with metal-roughness capped at 1024 so the default
  file does not grow. **Surface maps: Keep / Drop** drops the normal and metal-roughness maps
  for a flat, matte model and smaller files, which is what a phone budget wants. Agents get both
  as `texture_size` and `surface_maps`, and a skin finishes with its model's own choice.

### Changed
- The agent guide covers Windows: connect Claude Code and other agents with `lab.cmd`
  (tested on Windows 11), where it said Windows was not tested yet.
- The prompt guide now suggests eye-level pictures or prop sheets for upright props.

### Fixed
- Rig works again on new installs. A library it uses (diffusers 0.43, out 12 Nov) broke
  it at start-up; setup now holds it at the last good version, and an install that already
  has the broken one is fixed the next time you rig.
- Rig says what is wrong when the graphics card is older than it supports, instead of dying on
  a CUDA `no kernel image` traceback: "Your graphics card (NVIDIA Quadro P5000) is older than
  Rig supports: it needs an NVIDIA RTX 20-series or newer." The sentence reaches the studio and
  Report a bug, and Setup refuses such a card before downloading anything.
- Finish below 10,000 faces keeps thin parts whole again: it now uses the classic clean-up
  there, since Pixal3D's own tore lattices, dropped small parts and left holes at small game
  budgets.
- Report a bug names an NVIDIA graphics card on Windows too, not just "Windows · AMD64".
- The Pixal3D **Finish** works on Windows from the NVIDIA download again. Its clean-up tool
  read the saved dump's header in an order Visual Studio gets backwards, then exited without
  a word, so every Windows Finish quietly fell back to the classic route. The new download
  fixes it, and Setup & Status swaps an older one for you. (Diagnosed by Ahnyth in #192.)
- Walks, jogs, sneaks and strafes loop smoothly again: 0.5.9 could drop a frame where they
  repeat, which left a small hitch.
- Crouch sneak no longer floats above the floor. A move whose feet never reach the floor is
  lowered until they do; jumps keep their height.

## [0.5.9] - 2026-11-10

### Added
- Pull requests run the file checks, then the test suite; a failed run leaves one note listing
  the failed checks, removed again by a green run. Commit checks are available locally with pre-commit.
- A line-coverage report for the package and the viewer: `uv run pytest -q --cov-config=pyproject.toml --cov --cov-report=html`. It writes `htmlcov/` and leaves `scripts/` out.
- An **In place** switch on the Animate tab, one answer per move: loops (walk, jog, sneak, strafe,
  idle) play on the spot by default, one-offs (jump, roll, kicks) keep their travel, and either can
  be flipped for the move you are making. Agents get the same choice.
- New moves: **Sprint**, **Crouch sneak**, **Zombie walk**, **Robot dance**, a **One-two** punch combo,
  a second death, **Death 2** (knocked to the knees, then down), and **Strafe right** (the mirror of
  Strafe left).
- Two new idles replace the old ones: **Idle (subtle)** breathes and looks left and right, **Idle
  (restless)** does the same with more life. Both play their whole clip instead of a cut-down loop.

### Changed
- The development commands in the README use `uv run pytest`.
- `uv run pytest` finds the package without `PYTHONPATH=.`. `pytest.ini` sets `pythonpath = .`.
- Move names read like what they do: Jog (was Run take B), Sneaky walk, Hook and Jab for the two
  punches, and Walk (female) for the female walk. Old names still work for saved plans and agents.
- Hook and Jab play at 1.3x speed by default, so they land with some snap.

### Removed
- Moves that did not read well: Roundhouse kick, Flying kick, Kata, Sword swing (it comes back once
  characters can hold a sword), the second takes of Walk, Jump, Roll, Hit react, Cheer, Wave, Sit down,
  Dance and Kick, and the first takes of Run, Strafe left, Fighting stance and Punch combo.

### Fixed
- A failed check on a pull request from a fork still leaves a note. GitHub leaves the pull request list empty on those runs, so the note is found from the branch instead.
- Animated characters keep their feet on the floor, and repeating moves (walk, run, idle, sneak,
  strafe) no longer jump when they restart.
- A move that keeps its whole clip has its seam blended, so the restless idle no longer jumps
  when it repeats.
- A planted foot keeps the sole angle it was built with instead of copying the preset
  skeleton's: the toe is levelled at the ball, so no toe tips up while the foot is down.
- A Hero-finished head no longer grows a second set of ears. The body's old head, kept as a
  liner under the new hair, carried more volume than the new head and poked out beside it; the
  liner is now tucked inside the new head, above the neck only, and faces with no new head
  behind them are dropped.

## [0.5.8] - 2026-11-08

### Added
- Every 3D file now says it was made with AssetFurnace, with the app version, in its own metadata.
  The licence record that travels with each file says the same, separately from the model's licence.
- Pixal3D runs leave their licence record as `<run>.provenance.json`, the name every other route
  uses. Runs made before this keep working, and their old `.json` record is still read.
- The viewer has a switcher for every model an asset has (3D model, Finished, Rigged), so
  looking at the raw model is no longer a one-way trip back through the Library.
- Library rows for a model with no picture show a thumbnail rendered from the model itself,
  once and in the background, and kept for next time.

### Changed
- The lab is a uv project on Python 3.11. `pyproject.toml` and `uv.lock` replace the root
  `requirements.txt`, `requirements-dev.txt` and `requirements.lock`. Installers still
  use uv; they do not require mise.

### Fixed
- The one-line installers work again on 0.5.7 and older releases. They had moved to `uv.lock`
  before any release shipped one, so installs and updates stopped with "No `pyproject.toml` found".
- Pixal3D and TRELLIS.2 models are now marked `commercial-clear`, because the DINOv3 License has
  no commercial limit. Its use bans are still listed in every record. A commercial run manifest
  is no longer refused for these engines, and command-line runs now file them under `commercial`.
- Long bug reports produce bounded GitHub links without hanging; copied text and website drafts retain the full report.
- Setup can remove weights from the active custom models folder while retaining path and shared-weight protections.
- CLI runs keep the primary image ahead of additional views, preserving output naming and provenance.
- Agent-created Finish jobs accept uploaded models without requiring a reference picture.
- Cancellation during job startup reaches the child job and remains cancelled even if that job finishes at the same time.
- Damaged background-remover weights fail with repair instructions instead of downloading replacements without consent.
- Setup readiness lists every model component, including weights sharing one download repository.
- Finished models and kept spot fixes retain source and paint licences through later rigging and export.
- SF3D uses the installed background remover correctly for opaque and noisy-alpha pictures.
- Finish says why Pixal3D's clean-up could not run: it checks the saved dump against the
  size its own header asks for, so a dump that was not fully written names itself instead
  of failing with a bare exit code. A clean-up that exits without printing anything now
  says that too (#192).
- On an AMD card, a missing Python environment stops the install with a message instead of
  installing about 6 GB of NVIDIA wheels the card cannot use.
- Updating no longer removes packages it did not install. The installer adds and updates
  the lock's packages and leaves the rest of the lab's Python environment alone, so a
  backend installed there keeps working.
- Setup scripts say `uv sync` instead of pointing at the requirements files this release
  removed.
- A run that dies before its first step says Stopped. It used to say "Stopped at undefined". When the step is known, the library names it.
- Clicking a Library picture while Create starts from a picture now fills the picture source instead of closing Create.
- Library filter dropdowns now wrap when the sidebar is narrow, so their selected labels and arrows stay readable.
- The Library shows a compact loading state before its search and filters appear, and offers a retry if loading fails.
- Tooltips at the edge of the studio now flip or clamp into the browser window instead of being clipped.
- Picture headings now have their own space above the image, and the picture keeps its caption and zoom controls inside the viewer.
- Clicking a picture at its zoom-in cursor now zooms to 200% toward that spot; dragging still pans without an accidental zoom.
- Picture and empty views no longer show the 3D toolbar or orientation gizmo.
- Drawing a Library picture again keeps its original goal (or its asset category
  for older records), picture size, steps and seed settings; new pictures start
  at 1024×1024 unless you choose another available size.
- Create expands a long description instead of hiding part of it in the text box.
- Changing a Create control keeps the form's scroll position and open advanced sections.
- Create turns pasted prompt line breaks into spaces and keeps ending
  punctuation when it redraws a picture.
- A stale Library refresh can no longer replace newer results after a retry.
- Finish at a low triangle count (5k and below) no longer stops at the detail bake on slim characters.

## [0.5.7] - 2026-11-03

### Changed
- Installing the lighter background remover now removes the older, heavier copy it replaces (224 MB), once
  the new one loads. Runs still on the older copy say where to get the lighter one, and so do agents.

### Fixed
- 3D engines no longer show as "partly downloaded", or get refused when an agent asks for them, on installs
  from before 0.5.5. The background remover you already have counts again.
- Long steps, such as Hero's head build, no longer show as stalled while they are still working.

## [0.5.6] - 2026-11-02

### Added
- **FLUX.2 klein Light**, the same picture model in smaller files: about 5 GB of memory while drawing instead of
  about 9, for machines with 16 GB or less. Setup & Status suggests the one that suits your machine, and you can
  install and pick either; the standard files stay the default where memory allows.

## [0.5.5] - 2026-11-02

### Changed
- Cutting the subject out of a picture uses less than half the memory (about 4 GB instead of 9.5 GB) and is
  faster, with the same result. Same background remover, a leaner file (181 MB). Existing installs keep
  working; Setup & Status offers the new file.
- Setup cards show one clear size per download, and two files from the same place no longer look like one.
- The progress card can be moved and resized, and its log stays on the latest line unless you scroll up.

### Fixed
- Nothing downloads model weights on its own any more. Generate, the command line and the setup scripts say
  which backend, route and size they need, and wait for you to install it. Older Mac TRELLIS installs keep
  working.
- Stopping the studio also stops a picture, an animation, a skin build or a download that was still running.
- Live Blender helpers (turntable, light orbit, normal fix and the bakes) work in their own scene and leave
  the rest of your open file alone.
- Mesh repair no longer treats a texture seam as a hole, and textures with transparency are saved as PNG.
- Every Hunyuan export carries its licence record.
- Every version in the Library has its own id. Finishing a second 3D model again could give two versions the
  same one, so the studio or an agent could pick up the wrong version.

## [0.5.4] - 2026-10-31

### Added
- Fix part of the back: paint over a spot on the back picture, right in the big view, say what goes there, and only that
  spot is drawn again; the rest stays exactly as it was. Agents: `brush_back`.
- Fix part of the picture: the same brush on the front picture, before a 3D model is made from it. The
  fixed picture replaces the old one. Agents: `brush_back(which="front")`.
- Back versions: every back you redraw or brush is kept. See them all under the Picture step, use an
  older one again, or delete the ones you don't want. Agents: `back_versions`.
- Draw the back again: under the Picture step, a new try at the back picture, with an optional
  "what to change". The old back is kept. Agents: `continue_asset(up_to="back", again=True, back_change=...)`.
- Bring your own back view: in Create, drop a back picture next to the front and Pixal3D builds
  from both, with nothing drawn. Agents pass `back_image_path` to `create`.
- FLUX.2 klein 4B as a picture engine, and the default when installed: Apache-2.0, so the pictures
  are yours for any use, and much faster than Qwen-Image. It also draws the back for front + back
  builds, with nothing extra to download. Qwen-Image stays as a choice in Create and for agents.
- Agents can find and run the repo's Blender helpers: a new `blender_helpers` MCP tool lists each one, what it does and how to run it.
- Models folder: on Setup & Status, pick a folder on any drive for downloaded models, handy when the
  system drive is small. Restart the studio to use it; models you already have stay where they are.
- Finish says whether Pixel Match ran: "on (front)", "on (front + back)", "off" or "skipped" with the reason,
  when the step finishes and in the Library.

### Changed
- Front + back no longer needs Qwen-Image: any installed picture engine can draw the back.
  Qwen-Image's own setup now includes the small vision projector its skins and back views need.
- A setup card names each download. The header and each file show the measured size when the bytes are here, and the advertised size when they are not. Two files from the same Qwen repo no longer look like one.
- A setup card names each download. The header and each file show the measured size when the bytes are here, and the advertised size when they are not. Two files from the same Qwen repo no longer look like one.
- The Hunyuan setup card links `docs/hunyuan-mlx-recipes.md` so the recipes open from the card.
- Finish's "Full detail" now says what it is: Pixel Match on the raw model, its own mesh untouched.
- The usage-counts notice is now a small card in the corner instead of a big block of text.
- Runs with a non-default model (e.g. a custom `--sf3d-repo` or a ComfyUI workflow loading a foreign
  checkpoint) must now declare it in a run manifest with `license_policy.allow_unverified: true`; the
  provenance sidecar records such models as unverified instead of labelling them with the backend's
  default licence.

### Fixed
- The progress card can be dragged and resized. Its log stays on the latest line, and a scroll up the log is kept.
- Measuring a flat mesh no longer warns, and a colour pushed past the display range keeps its lightness without a conversion warning.
- The setup docs match the tools. Weight downloads are asked for, BRIA stays unloaded, and a prop sheet's pictures are yours while the meshes carry the Pixal3D and DINOv3 licence.
- The agent starts the studio the same way `./lab` does. On a RunPod pod that listens for the pod's web link and uses a key.
- Stopping the studio also stops a picture, an animation, a skin build, and a weight download. Each of those leaves a process id so the next start can clear one the stop missed.
- Growing a feature mask no longer wraps onto the opposite edge of the texture. Repair no longer treats a texture seam as a hole or drops the texture coordinates. A closed mesh split only along those seams is reported watertight.
- Paint refuses a checkpoint that leaves a tensor out. A 15-step DDIM run steps back by 66. The small paint script is no longer a setup command.
- The old Mac setup scripts hand off to the installers that ask first, and the Hunyuan setup stops when there is nobody to ask.
- Importing a TRELLIS patch no longer edits a tree, and a missing remesh-checkpoint patch fails its check.
- A pod install ref is checked and quoted, and the traffic history is replaced only after the new file is finished.
- Headless Blender savers refuse to overwrite the blend file they were opened with. An action name with a quote stays inside the snippet.
- The Windows updater keeps learned timings and no longer stops because it rewrote its own baseline file.
- The agent refuses to open a skin picture that is not inside the output folder.
- The ComfyUI download writes into the working folder under a new name, so it does not replace a mesh that is already there.
- Hunyuan exports write a licence sidecar beside the mesh. A shape-only file does not claim paint, and two paint runs no longer share one output file.
- `--model 2.1` refuses before downloading when the converter cannot import torch. The default 2.0 download does not need it.
- The Hunyuan shape downloaders ask before they fetch, and a file that came up short is not treated as finished.
- The AMD Hunyuan weight check looks in the models folder you chose. Turning the attention chunk off clears a leftover chunk setting.
- Walk (woman) shows in the move list with the other primary moves.
- Baking stiffness onto a textured mesh keeps its picture and its UVs, and adds the stiffness colours.
- Compressing a texture that still has transparency labels it `image/png`. JPEG cannot store that transparency, so the file was PNG bytes with a JPEG label.
- `audit_model_weights.py --apply` keeps a checkpoint when the matching safetensors file does not hold the tensor bytes. A header that only describes them is not a finished conversion.
- A quality workflow with no reviewed checkpoint is refused, or recorded as unverified when the manifest allows it. It no longer inherits the Tencent licence. Manifests honour `commercial_intent` and `allow_research_only`, can name a `workflow`, and a bad TRELLIS material mode is rejected before generation.
- The Mac TRELLIS patch no longer builds the BRIA background remover. An unpatched tree is refused before the model loads.
- Generate no longer downloads model weights on its own. A route stays not ready until its weights are on disk, and the run cannot reach the hub. On a Mac, TRELLIS.2's Setup button downloads the weights after the port is built (it names the size and waits for yes) instead of fetching them on the first generate.
- The generate commands (`pipeline.py --fast`, TRELLIS, Hunyuan, the input advisor) refuse when the weights are not already on disk. They name the backend, the route and the size, and they do not fetch.
- Live Blender helpers (turntable, wind demo, normal fix, solidify bake, source comparison, staging, normal bake, light orbit, and region split) no longer delete every object in the open file. Comparison renders in its own background Blender. Marker spawn refuses to replace markers unless you pass `--yes`, and then it replaces only the markers. The agent import clears meshes, not rigs.
- Every 3D engine that cuts out pictures now installs the background remover with it, and lists it on
  Setup & Status. If it is ever missing, the run says where to install it.
- Rig picks free network ports for the auto-rigger on every run, so it starts on machines where
  its usual ports are taken or reserved (Windows with Hyper-V or WSL, for one).
- Front + back: the back picture now keeps to what the front shows, the same parts and the same outline,
  whatever the subject: a full character, a bust, a head or an object.
- Fix a spot works on rigged characters: click View on the Finished step and brush away. Before, the brush
  only said "open the finished model", with no way to do it.
- Hero face no longer stops when its head clean-up fails (seen on Windows): the head takes the classic
  clean-up instead and the run carries on.
- Hero face shows why it cannot run on a model (no saved picture, or not made with Pixal3D) instead of
  vanishing, and choosing a Detail level no longer hides the "Finish as a Hero" button.
- Direct Xiong generation (`scripts/hunyuan_mlx_xiong_generate.py`) now writes a `.provenance.json`
  licence sidecar beside the GLB, recording the MIT in-repo port and the Tencent weights licence with
  its EU/UK/Korea territory restriction.
- Weight downloads now require an explicit choice: `hunyuan_mlx/download_weights.py` needs `--yes` or an
  interactive `y`/`yes`; `image_to_3dlab/matte.new_session` and `matte.cut_out` default to
  `allow_download=False` and raise fetch instructions instead of silently downloading rembg weights;
  `hunyuan_mlx/paint/scripts/convert_realesrgan.py` needs `--fetch` to download its default `.pth`.
- The Library keeps the picture you uploaded, on front-only runs too, so "Redo from picture" works. Pictures
  uploaded before this fix, and their back views, now show up as well, named after the file instead of a run code.
- Model-load errors in the studio are shown as plain text, not as HTML markup.
- Provenance records the actual model identity for every generated file and refuses to write a record when
  the model's licence cannot be verified.
- The direct Space stage-3 route never loads the BRIA background-removal model.
- `scripts/audit_model_weights.py` proves a safetensors conversion is readable before it deletes the source
  checkpoint during cleanup.
- The Hunyuan v2-1 converter honours its input and output paths and stops instead of silently retrying an
  unsafe pickle load.
- Finish, Rig, Auto-rig and Props workers are terminated and reaped if their job errors after the worker
  process has started, so the active slot is not released while expensive work keeps running.

### Security
- The studio refuses an upload with an empty or broken size up front, and lets go of uploaded pictures
  once a run ends. A picture too big for the brush is refused before the browser tries to open it.
- The picture engine download is checked against a fingerprint of the file we tested before it is
  unpacked, and the FLUX.2 and Qwen-Image files come from the exact versions we tested and are
  checked the same way.
- Setup names everything it downloads before you say yes: the picture engine with FLUX.2 or
  Qwen-Image, and Qwen's vision projector with Front + back, each with its size and licence.

## [0.5.3] - 2026-10-26

### Added
- **News in the studio.** A News button shows short notes from us: new versions, AssetFurnace Cloud,
  known problems and fixes. It never pops up, and agents hear about unread news too.

### Security
- A studio reachable from a network (a RunPod pod, `--host`, or a tunnel set up with `I3D_ALLOWED_HOSTS`)
  now needs its key: it prints a private link, and only that link gets in. On your own machine nothing
  changes. Tools on the same machine read the key from `output/.studio-token`. Hidden files such as `.env`
  are never served.
- **Re-rigging does not run the uploaded .blend's startup scripts, drivers or Rigify
  finalize script,** whatever Blender's Auto Run preference says, and your add-ons are left
  out.
- **A web page can no longer drive the studio behind your back.** Every write (setup and
  weight removal, the Hugging Face sign-in, jobs, Library changes) now needs the studio's own
  origin and a request header, which a form on another site cannot send. The studio's pages,
  the plan runner, the MCP server and `scripts/pod_smoke_test.py` send one; any other script
  that POSTs to the studio must send `X-AssetFurnace-Request` (any value). A studio on
  127.0.0.1 answers only loopback names, so DNS rebinding cannot read the repository. Behind
  tailscale serve, cloudflared, ngrok or VS Code port forwarding, list the name you open it
  under in `I3D_ALLOWED_HOSTS` (comma-separated host names). A studio bound to another
  address (`--host`, a pod) needs its key instead (above).

### Fixed
- **The Discord link works again for good.** The old invite was set to expire; the README, the studio
  and bug reports now use a permanent one.
- **Setup finds uv right after install.** In a shell that has not picked up `~/.local/bin`
  yet (a fresh WSL one, say), setups stopped with "uv is required" although install.sh had
  just put uv there (#168).
- **A plan no longer skips the move after rigging.** Rig and Finish said "done" a moment before
  recording their file, so a plan could carry on without it (seen on a robot).
- **The studio reads and writes its text files as UTF-8 on every computer.** On Windows
  Python defaults to cp1252, so non-ASCII text such as an em dash or a middle dot read from
  `prompt_recipes.json` and similar files came out garbled.
- **The studio's jobs talk UTF-8 on Windows.** A Chinese prompt or a name outside cp1252 no
  longer breaks a job or the studio reading its progress.
- **On Windows the studio's helpers stop when the studio does,** even when it is ended
  from Task Manager: sd-cli and the other workers no longer keep running and holding GPU
  memory. Background jobs the studio tracks still outlive it, as before.
- **The Windows installer installs the tested package versions** from `requirements.lock`,
  as `install.sh` does, with CUDA PyTorch at the lock's versions. It used
  `requirements.txt`, so each install got whatever PyPI had that day. If that PyTorch build
  cannot be installed, it warns and installs as before: the newest CUDA PyTorch and
  `requirements.txt`.
- **Finish no longer paints texels twice.** Its wide-angle UV projection folded islands onto
  themselves (about 10% of the UV area on two real models); the retopology is now unwrapped
  so almost nothing overlaps (under 0.1%). Islands are now packed 0.002 apart instead of
  0.0002: there are about twice as many, and a gap near zero lets neighbours share texels at
  their edges. On Blender 5.2.0, whose overlap check crashes (fixed in 5.2.1), Finish keeps the
  old projection.

## [0.5.2] - 2026-10-25

### Added
- **`lab` on Windows.** Start the studio with `.\lab`, the same as `./lab` on Mac and Linux.
- **Anonymous usage counts.** Once a day the studio tells us it is in use and how many jobs
  were made, from the studio or an agent. No pictures, prompts or file names. Nothing is sent
  until you have seen the notice (or told your agent yes). Turn it off on the About page, or
  with `I3D_NO_USAGE=1` or `DO_NOT_TRACK=1`.

### Fixed
- **Auto-rig setup works on Windows.** It looked for Python in the wrong folder and stopped
  before installing anything.
- **A failed Finish clean-up shows its real error** in the bug report, not just an exit code.
- **Finish still finishes when Pixal3D's own clean-up crashes** (seen on Windows): it
  switches to the classic clean-up instead of stopping.
- **A failed Hero step shows its real error** in the bug report too, and in the error headline.
- **Hero checks Pixal3D can save its clean-up data before it starts**, and says to Rebuild,
  instead of failing after building the body.
- **Hero and Finish on Windows cope with any folder name**, and with odd characters in a log.
- **Installing TRELLIS.2 on an older Mac through an agent** says macOS is too old, not that
  the Mac is the wrong kind.
- **Cancel on a skin build** works even if clicked just as a step starts.
- **The README says how to stop and restart the studio**, and no longer claims the Windows
  installer starts it.
- **TRELLIS.2 on a Mac older than macOS 26 says so in Setup**, and points to Pixal3D, instead of
  building and then crashing on the first run.

### Security
- **Bug reports hide your user name everywhere.** Errors pasted into the message, and Windows
  paths written as `C:/...` or `C:\\...`, used to keep it.
- **Copy details hides your user name too**, like the bug report does. A user name that
  starts another one (`ada` and `adam`) is no longer cut in half.

## [0.5.1] - 2026-10-22

### Fixed
- **Cancelling a skin build really stops it.** The 3D engine and Blender used to keep running after
  Cancel, so the next job could run out of memory.
- **Hero face runs on Windows**, and tells you at the start, in plain words, when a model can't be
  its body, instead of failing late or keeping a full-size body.
- **Skins on a version changed by Fix a spot** now say to start from the version before the fix,
  instead of quietly bringing the fixed spots back.

## [0.5.0] - 2026-10-22

### Added
- **Fix a spot.** A brush in the 3D view for a finished model. Mark as many spots as you like
  (Fill hole for dark pockets in pupils, brows or beards; Repaint for paint-only scuffs), press
  Patch to preview, flip Before / After with the camera held still, then Keep one new version or
  Discard. Filled holes get an even, curved patch repainted from your picture; size the brush with
  the slider or [ and ].
- **High detail Finish for cleaner faces.** Pick "High" under Finish > Detail (or `finish_detail="high"`
  for agents). Keeps more of the
  model (50,000 faces) and smooths away small bumps where your picture paints, so faces stay clean
  when turned to the side instead of showing scratches, flat planes and ridged eyes.
- **Hero face: a sharper face on the full body.** Choose Face > Hero face when you create a
  character, or press "Finish as a Hero" (or "Make a Hero version") on a character you already
  have; agents use `finish_detail="hero"`. The body is finished as usual, then the head is built
  again from a close, upscaled crop of your picture and joined on: real eyelids instead of goggle
  eyes, and long hair stays solid. It takes longer than a normal Finish and needs a model made
  from a picture with Pixal3D, plus the Hero face upscaler (67 MB, in Setup). The body and head
  keep separate textures, so a new skin can later replace the body's without touching the face.
  Also on the command line: `scripts/hero_route.py picture.png [--back back.png]`.
- **Hero face can keep the body's own collar** (command line, for now). With
  `scripts/hero_route.py ... --cut-at neck`, a character whose collar sits round the neck (armour,
  high coats) keeps its clean collar from the body instead of the new head's scuffed one, and the
  new face stays whole down to the chin. `--cut-at` also takes a height. Off by default.
- **A step-by-step guide.** How to use, Create's Tips for best results and About now link the full
  guide on assetfurnace.com: one picture to a finished, animated character, with what to do when
  something looks off. Agents are pointed to it too.
- **The new Pixal3D Finish on NVIDIA**, plus the faster 8-step generation Mac already had.
  Pixal3D on NVIDIA now installs our own build, made for every card from the 20 series to
  the 50 series. Already set up? The Setup page offers a Rebuild that fetches it (about
  900 MB, a minute or two; your models stay).
- **Runs from the Steps panel survive a reload.** Making a 3D model, Finish, Rig or a move from the
  Steps panel now shows its progress in the middle like a Create run, and a reloaded or reopened
  studio picks it back up instead of losing sight of it.
- **Skins: new paint on the same model.** On any finished Pixal3D model, say what to change
  ("make the skirt gold"). You see the new front picture next to the original and approve it or
  ask again with a correction, then the same for the back. Only then is the model repainted and
  finished, in a few minutes, with the same mesh, so its rig and moves still fit. Pick a skin
  under the model to view or download it. Agents can do the same through the MCP. Models made
  before this update can't take skins; make them again from the same picture.
- **Paste a picture into Create.** With "A picture" chosen, press Ctrl+V to use an image from
  your clipboard (a screenshot, or "Copy image" from a browser) instead of saving it to a file
  first. Text pastes are left alone. Create now shows the picture you chose, pasted, dropped or
  picked, above its name, and gives small files in KB instead of "0.0 MB".

### Changed
- **Pictures are about twice as fast on a Mac** (about 2 minutes instead of 4), back views too.
  The picture engine moves to a newer stable-diffusion.cpp whose last step takes 10 seconds
  instead of over 2 minutes. Same model, same quality. Every machine now gets this tested
  engine release; existing installs update it with
  `python scripts/bootstrap_qwen_image.py --build-only` (the engine only; the weights stay).

### Fixed
- Pictures on NVIDIA Linux servers and containers now use the GPU without a hand fix.
- **Hunyuan3D-MLX (Xiong) makes 3D models again.** Picking it answered "unknown backend
  'hunyuan_xiong'" even when it was installed. Thanks to @dennich for the report and the fix idea.
- **Agents no longer finish the wrong version by accident.** After making a new 3D model of a
  character, asking an agent to Finish it by the character's first id finished the old model.
  `continue_asset` now says which version and file it starts from, and warns when a newer
  version exists.
- **Faces no longer look carved under a side light.** Finished realistic faces could show ridged
  "goggle" eyes and a lumpy mouth in Blender or a game engine (the studio's soft light hid it).
  Finish now keeps the face as painted where it was matched to your picture, and still keeps the
  surface detail on armour, cloth and everything else.
- **Mac installs get the tested Pixal3D.** New Mac installs used to build upstream's newest code,
  which nothing here had been tested on. They now build the exact version every feature was tested on.
- **No Blender? You're told at the start, in plain words.** Without Blender, Finish used to fail
  after the picture and 3D model had run, saying "Blender stopped with an error" and pointing at a
  log that didn't exist. Create and Finish now check first, say how to install Blender, and offer
  to stop after the 3D model instead. The Finish step says Blender is missing before you click,
  and Setup lists a missing Blender first instead of below every engine.
- **The new Pixal3D Finish no longer stops on some models.** Its safety check mistook Pixal3D's
  normal smoothing of spiky tips (a gnoll's mane) for a model turned the wrong way round, and the
  Finish failed. The check now asks which way round fits best, and if it still objects, Finish
  carries on with the classic route instead of failing.
- **One big job at a time, whoever starts it.** Making a picture, a 3D model, a Finish, a prop
  sheet, a rig or a move now waits for any other of these to end, whether it came from the
  studio, an agent or a second tab. Two at once could run the machine out of memory.

## [0.4.6] - 2026-10-18

### Added
- **Cleaner game models from Pixal3D.** Finish gives Pixal3D models far cleaner game-ready
  versions, with no holes or blotches, in about 30 seconds. Applies to models made from this
  version on. Macs first: existing Mac installs run `python scripts/bootstrap_pixal3d.py --rebuild`
  once. NVIDIA installs keep the previous Finish for now; the new one follows in the next release.
- **Report a bug**, in the studio's top bar and on any failed run. It fills in the version,
  your machine and the error (your home folder shown as `~`, your prompt only if you tick
  the box), and you read all of it before sending. Send it through assetfurnace.com (sign in
  with your email), as a GitHub issue, or copy it to paste in #bugs on our Discord. Nothing
  leaves your computer until you send it. Agents can draft one with the `report_bug` tool.
- **Model stats in the studio:** triangles, vertices, texture sizes, bones, moves and file
  size, under the Steps panel for whichever version you are viewing. GLB files store
  triangles only, so there is no quad count.
- **Show in folder** and **Copy path** buttons beside Download GLB. Show in folder only
  appears when the studio is open on the computer running it.
- Agents get the same through two new MCP tools, `model_info` and `show_in_folder`.
- **TRELLIS.2, Hunyuan3D-2.1 and Stable Fast 3D on AMD** (Linux, ROCm), building on the AMD
  support [@dlm21](https://github.com/dlm21) brought in 0.4.1 (#92). That release ran Pixal3D,
  Generate Image and Auto-rig on an AMD card and said these three needed NVIDIA-only parts;
  they now build for the card with HIP and are set up from the AMD tab like the rest. Each
  has its own folder and venv, so a machine with both kinds of card keeps both installs.
  Setup names every download and its size before it starts.
  - **TRELLIS.2 (AMD):** Microsoft's own checkout and the same weights as NVIDIA. Attention
    runs on AuleAttention, because flash-attn has no ROCm build. Setup tests torch on the
    card before compiling anything, and on a ROCm newer than PyTorch's index (10.x, such as
    Strix Halo) it tries AMD's index and PyTorch's newest ROCm build and keeps the one that
    runs. Tested on an RX 7900 XTX (a model in about 4 minutes) and a Strix Halo (about 22).
  - **Hunyuan3D-2.1 (AMD):** Tencent's own shape and PBR paint. Paint settings are fitted
    to free GPU memory, read through torch so a shared-memory chip (an APU) is measured
    right. Textures are capped at 256 px: at 512 px this card returns an all-black texture
    with no error, and the cause is not pinned down yet. A run that bakes a black texture
    stops rather than saving it. A run with weights missing stops and says how to fetch
    them, instead of letting upstream download 8-15 GB. Tested on an RX 7900 XTX.
  - **Stable Fast 3D (AMD):** in a venv of its own, so its old pins cannot reach the viewer,
    with the texture baker's GPU kernels compiled for the card (under ROCm, upstream quietly
    built a CPU-only one). It cuts pictures out with BiRefNet-lite like the other routes, and
    Generate waits until its weights are downloaded. Tested on an RX 7900 XTX.
- `I2L_TRELLIS_MODEL_PATH` points TRELLIS.2 at a local folder of weights instead of
  downloading them. A tree under `vendor/trellis-cuda/models` or `vendor/trellis-rocm/models`
  is found too, by both routes, and Setup counts it instead of offering to download it again.

### Fixed
- **Auto-rig setup no longer fails on Windows without admin rights.** Where a symlink is
  refused, the model files are hard-linked to the download cache instead (no extra disk),
  or copied if the cache is on another drive. Thanks to the Windows user who reported it.
- **TRELLIS.2 on NVIDIA keeps your own `PYTORCH_CUDA_ALLOC_CONF`** if you set one. The AMD
  merge had started overriding it.
- **TRELLIS.2 on AMD installs AuleAttention 0.5.0**, the version it was tested with, instead
  of whatever is newest on PyPI.
- **Pixal3D installs on Macs still pointed at the Command Line Tools.** The Mac build could
  not see the Metal compiler inside Xcode and stopped, even with the Metal toolchain
  installed. It now finds your Xcode on its own. If Metal really is missing, the message
  gives the exact Terminal commands, or tells you to install Xcode if you don't have it.
- **An AMD install gets the ROCm build of PyTorch.** The installer handed every AMD card
  PyPI's CUDA torch, plus about 6 GB of NVIDIA wheels it cannot load. A ROCm too old for
  any ROCm build gets the CPU build until it is updated, rather than no PyTorch at all.
- **Generate Image on AMD uses the card.** Its ROCm build needs ROCm's own libraries, which
  are now put on its path; a run that still falls back to the CPU is caught and explained,
  pointing at `rocminfo` rather than `nvidia-smi`.
- **Pixal3D on AMD** can fetch its weights (`--weights-only`, `--multiview`) without hipcc
  installed. Only compiling needs it.
- **Auto-rig on AMD** names its route and where torch comes from before asking, and tests
  torch on the card before installing the rest.
- **Setup & Status:**
  - The Rebuild button is back. It vanished when the page grew one tab per machine.
  - A finished setup says *Installed*, *Setup failed* or *Setup cancelled*, in green, amber
    or grey, instead of "Downloading" beside a full bar.
  - TRELLIS.2's download on NVIDIA shows bytes arriving, not only minutes elapsed.
  - A failed compile is no longer blamed on Hugging Face sign-in.
  - A route that lost its venv or build marker names the missing file instead of only
    offering Set up again.
- The macOS TRELLIS.2 bootstrap refuses a machine that is not a Mac before fetching anything,
  and names the right bootstrap.
- The background-remover setup, run without `--yes` and without a terminal, says so instead
  of crashing.

### Changed
- Setup & Status no longer says AMD support is coming, and the How-to page says the lab runs
  on NVIDIA and AMD as well as Apple Silicon.

## [0.4.5] - 2026-10-17

### Added
- **Use AssetFurnace from your agent.** `./lab mcp` is an MCP server for Claude Code, Codex,
  Kimi and others: make pictures, models and animated characters, check on a run, give a
  character another move, and install engines (only after you say yes). Setup for each agent:
  `docs/agents.md`, including how to let your agent install AssetFurnace itself. `./lab mcp
  --http` serves the same tools at a local web address.
- **Previews your agent can see:** any asset as one picture from the front, three-quarter,
  side and back, or four moments of one of its moves, so the agent can check its work and
  show you.
- **Full detail Finish.** A new Detail choice keeps every triangle of the 3D model (often near a
  million) and paints it with Pixel Match: the sharpest look we make, in under a minute. For
  renders and stills; it is too heavy for games, so rig a lighter version. Agents get it too
  (`finish_detail="full"`), along with every other Finish detail level and Pixel Match on or off.
- **Edge fade switch** for Pixel Match (Finish > Advanced, on by default). Pixel Match fades
  the picture out where one part sits in front of another; on detailed models that can leave
  coloured specks in hair and dark smudges over small eyes. Untick it and Finish again. Agents
  pass `advanced={"edge_fade": false}`.
- **Nudge switch** for Pixel Match (Finish > Advanced, on by default). Pixel Match first fits
  your picture onto the model; on some models, often with a turned head, that slides a face off
  its features and paints an eye twice. Untick it and Finish again. Agents pass `advanced={"nudge": false}`.
- **View the raw 3D model** after Finish, Rig and Animate: the 3D model and Finish steps get a
  **View** button beside Download, and **Show latest** goes back.
- **Every studio knob reaches agents.** `options` lists them all, with what each does, its
  default and when to try it; `create` and `continue_asset` take the Advanced ones as
  `advanced` (Pixel Match edge fade and nudge, texture size, rig the raw model, move speed,
  arms away from the body, keep everything). A test fails if a studio control has no twin.
- Agents can list **every version** of a character with `list_versions`: its 3D models,
  Finishes and rigs, each with its files. Library rows say which family and version they are.
- Agents can make a finished step **again as a new version** (another 3D model, another Finish,
  a re-rig) with `continue_asset(..., again=True)`.
- **Open in the studio from a link:** `studio.html#asset=<id>` opens that asset, which is how
  an agent hands you something to spin round and play.

## [0.4.4] - 2026-10-14

### Added
- **Delete** a version from the studio. It says what goes ("its rig and moves") and how much space
  it frees, and asks first. Only what belongs to that version alone is removed; the picture and
  model it shares with other versions stay, and the original stays while later versions exist.
- The Library can be **filtered** by step, engine and Main, and **sorted** by newest or name.
- **Versions** in the studio. Run any finished step again from the Steps panel and the result is
  a new version of the same character, never a replacement: **Draw another picture** (opens
  Create with the same description), **Make another 3D model**, **Redo Finish**, and **Re-rig**
  (with a choice of the finished or the raw model, which is also how to skip Finish). The Library
  shows one row per character with a "3 versions" line that opens to v1, v2, v3, and the studio
  opens the version you just made. A **Main** button marks the version to use.
- Merged pull requests post to **Discord** as cards, like releases: title, author and the start
  of the description (`scripts/discord_pr_card.py`). Opening, reopening and closing without
  merging stay quiet.
- **Front + back** in Create: for a character or a prop, Qwen draws the back of your picture,
  Pixal3D builds the shape from both, and Pixel Match paints from both, so the sides and back
  match your picture instead of being guessed. On by default when its downloads are present
  (Pixal3D's multi-view weights, 5.9 GB, and Qwen's vision projector, 0.75 GB); Advanced has
  the switch, and says what to fetch when they are missing. Scripts: `make_back_view.py`,
  `pixal3d_generate.py --back`, `bootstrap_pixal3d.py --multiview`,
  `bootstrap_qwen_image.py --vision`.
- **Pixel Match** nudges each picture onto the model before painting: first the cut-out onto
  the model's outline (a pixel or two, about 1% in size), then detailed spots such as brows,
  eyes and ink lines onto where the model built them. It only moves what it is sure of, a
  few pixels at most. `scripts/photo_paint.py` reports what moved; `--no-align` turns it off.
- The studio's **Steps** panel shows how long each finished step took, while a run is going
  and on any asset opened later (older assets too, from the run history).
- **View pictures** on the Picture step: once a model is made, one click shows the pictures
  it came from (front and back side by side), and another brings the model back.
- A guide to **picking a picture** for 3D: soft 3D-render style over flat anime art, A-pose
  over T-pose, open hands, positive wording, and a prompt to start from
  ([docs/prompt-guide.md](docs/prompt-guide.md)).
- **Walk (woman)** in the Animate presets: a walk made with Kimodo from "A woman walks
  forward.", with a narrower step than the plain walk.

### Changed
- Characters made in the studio now ask for slightly larger, clearly defined eyes, and the picture
  guide explains why: realistic faces no longer come out with a dark-rimmed shelf for eyes.
- **Finish** offers three tested detail levels: 10,000 (light), **20,000 (game-ready, the new
  default)** and 40,000 (more detail), plus a Custom count marked "unexpected results". Tested on
  five very different models: 10k and 20k stay clean, 40k adds rough patches on some, and 5k
  breaks shapes, so 5,000, 100,000 and 200,000 are no longer listed.
- Finish keeps the **normal map at 2048 px** instead of 1024 (about 1 MB more per model), so
  light models keep crisp edges on blocks and bevels. The other data maps stay at 1024.
- The **picture guide** opens inside the studio: the "picture guide" link in Create's tips
  shows it over Create, so nothing typed there is lost.
- The studio's **Activity** list is one line per step ("✓ Rig · knight · 17:19 · 42 s");
  click a line for the prompt, the file it made and the full log. New runs record their prompt.
- The studio's **Steps** panel unlocks a step once the file it needs exists, not strictly in
  order: rig a raw model without finishing it, or finish a model that has no picture (it is
  cleaned up and re-baked, with Pixel Match skipped and a note saying so). A finished model
  gets **Redo Finish**, with Detail from 5,000 to 200,000 triangles or a custom count.
- **Create** now asks for characters in an **A-pose** (arms angled down, a gap from the body,
  hands open) instead of a T-pose, without mentioning fingers or listing things to leave
  out, both of which tended to add the very thing. New tips, linked to the picture guide.
- **Pixel Match** matches colour spot by spot instead of with one shift for the whole model,
  so the sides no picture sees meet each picture's colours instead of showing darker bands.
  Slower on very dense meshes (about 12 s to 37 s on a million triangles).

### Fixed
- The **Engine** picker in Create showed only Pixal3D when TRELLIS.2 or Hunyuan3D was installed
  but still had optional or first-run downloads to come. It now lists every engine Setup calls ready.
- **Pixel Match** no longer crashes on models whose texture is stored as WebP (Pixal3D's raw
  output). The painted model is written with a plain PNG texture.
- **Finish** no longer paints patches from brows and lips onto the face behind them (grey
  smears on a muzzle, blotches round the eyes). It copies colour from a much shorter distance.
- A rig whose legs have **no toe bone** (three bones: thigh, knee, ankle) is no longer
  read as facing backward. The studio turned such a character away from the camera and its
  moves played in reverse. Facing is now read from which way the knee bends when there is no
  toe. Rigs with a toe are unchanged; re-run Rig on an affected character to pick it up.
- The two **Mac Hunyuan3D routes** now get your picture cut out first. Their shape stage trusts
  the picture's transparency, and a picture from Create has none that means anything, so the
  backdrop was built as a wall behind the model. A test now checks that every route gets a
  real cut-out.
- Hands that hang close to the thighs no longer stick to them when a character walks: the
  skin-weight clean-up was handing those hand points to the leg bones.
- Animated characters no longer bend their wrists inward on every move: the hand now turns
  with its forearm when an A-pose rest is lined up with the motion's T-pose.
- The studio shows the **front and back pictures side by side** while a Front + back run builds
  its 3D model and when you open the asset, and no longer tells you to make a picture 3D while
  it is already being made.
- The studio's **Props** tab now shows single props made with Create's prop route, not only
  prop sheets.
- **Pixel Match** no longer paints the far side of thin parts (cloaks, capes, ponytails) with
  the near side's colours, which left dark slits and holes down a cloak's back.
- **Pixel Match** no longer draws thin dark lines on heads, ears and cheeks: it now fades out
  near the edge of your picture's cut-out, where pixels are half background.
- **Pixel Match** no longer spills colour across inner edges, such as an outline drawn round
  an ear or robe colour on a neck above a collar: it fades out where one part sits in front
  of another.

## [0.4.3] - 2026-10-10

### Added
- **Keep everything** in Create (Advanced: 3D model): the 3D step keeps its textures,
  in-between meshes and resume files instead of tidying them away, for digging into a bad
  result. Off by default; it takes a lot more disk.
- A docs page for **Pixel Match**: how it works, when it runs, and what to check when a
  result looks wrong ([docs/pixel-match.md](docs/pixel-match.md)). Written by @MylesLandais (#101).
- Two new views in the studio: **Clay** (plain grey, to judge the shape without the paint) and
  **Normals** (surface direction as colour, so dents, lumps and flipped faces stand out).
  The face count now shows bottom left of the viewer.

### Changed
- Pictures take 8 steps instead of 10 by default: about a fifth faster, with no visible
  difference in side-by-side tests. You can still raise it in Create.

### Fixed
- Clicking a model in the Library now really shows it. The studio opens on Create, whose
  sheet covers the whole viewer, and picking an asset loaded the model behind that sheet:
  nothing appeared to happen. Create, Activity, How to use and About are now put away as
  soon as something else wants the viewer. Opening a GLB already did this, which is why
  it looked like the only way in. Fixed by @dlm21 (#98).

## [0.4.2] - 2026-10-10

### Added
- Every finished step in the Steps panel has its own **Download GLB** link, so the raw
  3D model from before Finish and Pixel Match is one click away. Asked for by MeAndVR.

### Fixed
- TRELLIS.2 on a Mac takes any picture again. The studio cuts the background out with our
  own remover first, as the NVIDIA route already did. The old "allow rembg" switch went
  with the classic viewer, and it loaded BRIA RMBG-2.0 (non-commercial, and it crashed on
  a Mac asking for an NVIDIA card), so it is gone for good. Reported by MeAndVR.
- Humanoids with hair, a cape, a skirt or a sword are no longer called "not a humanoid"
  and refused preset moves. The skeleton check wanted an exact bone layout, so one extra
  bone on the hips or chest failed it. Extra bones now just follow the body part they
  hang from. Four-legged creatures are still turned away. Reported by MeAndVR.
- Setting up Hunyuan3D-MLX (Xiong) from Setup & Status now builds both of its Python
  environments before fetching weights. It used to fetch only the weights, so it said
  "done" and the route still showed "not installed" (#97).

### Removed
- `--allow-rembg` on `scripts/trellis_space_generate.py`. It loaded BRIA RMBG-2.0; cut the
  picture out first instead (the studio does it for you).

## [0.4.1] - 2026-10-08

### Added
- **AMD support on Linux (ROCm)**, contributed by [@dlm21](https://github.com/dlm21) in
  #92. An AMD card is now detected, and Setup & Status has an AMD tab. Three routes run
  on it:
  - **Pixal3D** compiles itself with HIP for your card. There is no AMD prebuilt, so the
    first setup compiles for 10-20 minutes, once, and needs ROCm's HIP SDK.
  - **Generate Image** installs stable-diffusion.cpp's ROCm build.
  - **Auto-rig** installs PyTorch's ROCm build.

  Tested on an RX 7900 XTX and a Ryzen AI Max+ 395. TRELLIS.2 and Hunyuan3D-2.1 need
  NVIDIA-only parts, so Setup says they are not available on AMD.
- `PIXAL3D_CMAKE_FLAGS` adds your own CMake flags to a local Pixal3D build.
- A heads-up before a run when the graphics card looks too full, naming the programs
  using it. It warns and never blocks, because some machines share memory with the
  graphics and report less than they can use.

### Changed
- On Linux, the Blender that Setup & Status installed is used before any Blender on
  your PATH, which can be too old or bring its own Python.

### Fixed
- A run that ran out of graphics memory now says so, instead of "exited with code -6".
- The image tab says why a run failed, not just "sd-cli exited with code N".
- Generate Image installs releases that contain symlinks correctly. Links that point
  outside the install folder are skipped.
- Stable Fast 3D frees graphics memory on Linux cards too, not only on a Mac.

## [0.4.0] - 2026-10-08

The headline: **rig and animate humanoids, on your own machine.** Type a sentence or drop
a picture, and get back a textured, rigged character with moves, ready for a game engine.
Free, local, no account.

### Added
- **Rig and animate humanoids locally.** Auto-rig adds a skeleton (SkinTokens), and preset
  moves from Kimodo are fitted onto it: rest pose straightened, arms kept out of the body
  and armour, feet on the floor. Download the animated GLB for Godot, Unity, Unreal,
  Blender or three.js. Set up from Setup & Status (~1.6 GB, asks first); runs on Apple
  Silicon and NVIDIA. Every result records its licences.
- **The studio: the new home of AssetFurnace.** Your Library on the left, one 3D viewer in
  the middle, and a Steps panel on the right that shows what is done and runs the next
  step. `./lab` opens it. **Setup & Status** is its own page in the same look, with a way
  back to the studio.
- **Create: from an idea, a picture or a GLB to a finished asset in one go.** Pick what you
  want (a picture, One prop, Nine props from a 3×3 sheet, or a moving character), press
  Make it, and every step runs in order. Click any step to stop there. Progress shows in
  the viewer.
- **Runs carry on when you close the tab.** Reopen the studio and it picks the run back
  up. An **Activity** page lists everything that ran, with logs when something fails.
- **Open GLB:** look at any GLB from your computer, or drop one on the page. Nothing is
  copied into the Library.
- **How to use:** a short page in the studio that walks through each part.
- Rename an asset by clicking its title; hide assets without deleting them.

### Changed
- **New name: AssetFurnace.** A darker ember look and a new wordmark. The repo keeps its
  name, so existing links and clones still work.
- **Each try is a new try.** Pictures and 3D models now get a fresh random seed every
  time, so trying again gives a different result. The run record keeps the seed, so any
  result can be repeated.
- **Qwen-Image pictures are yours, plainly.** Qwen confirmed that what you generate is
  yours, so Setup, the run records and the docs say that instead of a licence warning.

### Removed
- **The classic viewer and its tabs** (Generate, Generate Image, Finish, Props, Animate,
  Rig Edit, Pose, Rig Review, Compare). The studio does all of it except side-by-side
  Compare, which returns in the studio soon. Old links to the classic viewer open the
  studio. Want the classic viewer? It is in release 0.3.9.
- `serve.py --open`, `--labels` and `--static-only`, which served the classic viewer.

## [0.3.9] - 2026-10-04

### Changed
- **Pixal3D models now face the front.** Pixal3D writes models facing away from glTF's
  front, so viewers and game engines showed their backs first. Each run is now turned
  half a turn as it is saved, together with the camera Pixel Match projects through, so
  Pixel Match still lands the photo on the right side. Prop sheets turned this way
  split with the same names as before; older sheets still split correctly.
- **Far prop LODs are now smaller files.** Each LOD after the first is baked with half
  the texture size of the one before, down to 256 (1024, 512, 256 by default). Before,
  every LOD carried a full-size texture, so LOD2 was nearly as big as LOD0. `--resume`
  will not mix in LODs baked the old way.

### Fixed
- **NVIDIA: the Pixal3D installer says why it is compiling.** On a driver older than
  575 it compiles for 10+ minutes; it now says so before starting, and that updating
  the driver makes it a one-minute download instead.
- **Pixal3D runs, and the props cut from them, now record their licence class**
  (commercial-conditional: MIT with the DINOv3 encoder, as for TRELLIS.2). It was
  missing, so the Props tab showed none.
- **Rig Review rebinds now report Blender's real error.** A crash in the rebind script
  used to exit cleanly and surface only as "missing artifacts"; Blender now exits with
  an error code, so the viewer shows the failure and its log.

## [0.3.8] - 2026-10-03

### Added
- **Prop sheets: many props from one image, in one run.** Generate a grid of props,
  turn the whole sheet into 3D with one Pixal3D run, then split it into separate,
  upright, named props (`scripts/blender_split_props.py`) and give each prop
  compressed LODs with Finish's normal and metallic-roughness bake
  (`scripts/finish_props.py`). The walkthrough and what was measured are in
  `docs/prop-sheets.md`. Built by @AdrielSantana (#77, #78).
- **Props tab in the viewer.** Split a prop sheet and bake every prop's LODs from the
  browser, with a 3D view and downloads per prop, a warning when gltfpack is missing, and
  a **Turn 90°** button that re-bakes just the prop that came out facing sideways.
- **Install gltfpack from Setup & Status.** One click, under 2 MB, and the Props tab's
  files come out much smaller. The Props tab now says so in plain words and links there,
  instead of asking you to put a native release on your PATH.

### Changed
- **The Props tab's names box is easier to fill in.** It fits a 3x3 sheet, takes commas
  as well as new lines, and when two names land on one line it says which line and how
  to fix it. Its hint now says to follow the order in the picture, which an image model
  does not always take from your prompt.

### Fixed
- **Hunyuan paint no longer runs short of memory after the shape stage.** The shape
  stage now hands its GPU memory back before the paint stage starts, so paint is less
  likely to be killed on smaller Macs, and the run's `.json` record now includes the
  vertex count. Thanks @gabelul (#85).
- **Install Blender and the Mac Run setup button show their progress again.** The page
  asked for a progress feed at an address the viewer never answered, so both ran blind.
- `blender_bake_normals.py` no longer knocks normal-map values from 1 to 63 down a
  step when it fixes the map's sign. It truncated where it should have rounded. The
  normal map Finish bakes goes through the same step.
- Finish now stops when one of its Blender stages crashes. Blender exited 0 on a Python
  error, so the retopology or detail bake read as done.
- Finished models now pass the Khronos glTF validator with no warnings. The detail
  bake ships the tangents its normal map was baked against, instead of leaving every
  engine to make up its own, and gives the odd zero-length one a direction. These three
  Finish fixes are also @AdrielSantana's (#76).
- Stopping the viewer (Ctrl-C) now stops a running Finish job too, instead of leaving its
  Blender stages running in the background until the next start.
- The viewer starts even when a folder inside `output/` is called `pid`. Its cleanup after
  a crash tried to delete that folder as a stale process file, and gave up with an error.
- `serve.py --open` shows the models it was given again. Its link landed on Setup & Status
  (or on About, on the first visit after an update) instead of on Compare.
- The menu bar stays on one row in a narrower window and scrolls sideways, instead of
  wrapping its labels and cutting off About.

## [0.3.7] - 2026-10-02

### Added
- **TRELLIS.2 on Linux with an NVIDIA card.** Setup & Status offers **Set up**, and
  Generate 3D runs it. It uses Microsoft's own TRELLIS.2 code, not the Mac port, with the
  same settings. Setup checks your Hugging Face access to the gated DINOv3 encoder before
  downloading anything, says what it will fetch (~16 GB) and asks first. Tested end to end
  on an RTX 3090. Windows is not supported for TRELLIS.2 yet. Also available as
  `scripts/bootstrap_trellis_cuda.py` and `scripts/trellis_cuda_generate.py`.
- **Hunyuan3D-2.1 on Linux with an NVIDIA card.** A new route, **Hunyuan3D-2.1 (NVIDIA)**,
  runs Tencent's own code: shape, then PBR paint, in one run. Setup says what it will
  fetch (~19.7 GB, including the DINOv2 encoder upstream downloads unannounced) and asks
  first; it compiles the paint rasterizer for your card, so it needs the CUDA 12 toolkit
  and a 24 GB card. Tested end to end on an RTX 3090. Not licensed in the EU, the UK or
  South Korea. Also available as `scripts/bootstrap_hunyuan_cuda.py` and
  `scripts/hunyuan_cuda_generate.py`.
- **Setup & Status has a tab per machine: Mac, NVIDIA, AMD.** It opens on yours, the only
  one with buttons; the others show what that machine gets. AMD says support is coming.
- **Finish this model**, straight from a Generate result, with its source picture: no
  download and re-upload.
- **The installer starts the lab.** Run the install command and the viewer opens. On a
  RunPod pod it prints the pod's link; over plain SSH, the tunnel command. Start it again
  any time with `./lab`.
- **Sign in to Hugging Face from Setup & Status.** Paste a Read token; the page checks it
  and shows, per gated model, whether your account has access, with a link to request it.
  A backend's "this model is gated" warning goes away once you have access. No terminal
  needed.
- **Install Blender from Setup & Status on Linux.** Blender 4.2 LTS from blender.org, into
  `~/blender-lts`, no admin rights. Finish finds it.

### Changed
- **Pixal3D on NVIDIA installs the ready-made build** instead of compiling one, so setup
  takes a fraction of the time, most of all on machines with few CPU cores. It runs 12
  steps instead of 8, a small cost on NVIDIA. An old driver still gets a local compile,
  and `scripts/bootstrap_pixal3d.py --compile` asks for one.
- Generate 3D only offers the routes your machine can run.
- With Debug off, a generated model now keeps its record (`<name>.json`) beside the GLB,
  and a Pixal3D model keeps the camera Pixel Match needs.
- NVIDIA and Hunyuan setups install the background remover, so a first generation never
  fetches one you did not agree to.
- **Fresh installs get the versions we tested.** The viewer and every NVIDIA route install
  pinned package versions, and upstream code and weights come from fixed commits, so a
  new release elsewhere can no longer break an install overnight.

### Fixed
- **Install Blender works on Linux.** blender.org's download server turned the installer
  away as a bot, so it failed for everyone; found by the NVIDIA one-shot test.
- **Updating with the install command works after you have generated.** The viewer wrote
  learned timings into a tracked file, so the installer refused every later update. Timings
  now live in `output/`, and the installer moves an old copy there.
- **Pixal3D models keep their licence record.** With Debug off, it was deleted, and Finish
  then skipped Pixel Match without saying so. Spotted by @AdrielSantana in #78. When Pixel Match is skipped, the finished
  result now says why.
- **Remove on one route keeps files another route uses** (the background remover).
- Setup & Status picks a running setup back up after a refresh, shows a moving bar while
  compiling instead of an empty one, and no longer calls a compile "stalled".
- Generate 3D notices a setup that finished in another tab, instead of saying "not
  installed" until a reload.
- Live progress no longer lags behind when the lab is reached through a proxy (RunPod,
  nginx, Cloudflare).
- Mac-only options no longer show on NVIDIA, and routes that cut pictures out themselves no
  longer ask for a pre-masked PNG.

### Security
- **BRIA RMBG-2.0 stays out of the NVIDIA TRELLIS.2 route too.** Upstream loads it by
  default; `scripts/patch_trellis_cuda_no_bria.py` removes it, and the route refuses to run
  without that patch. Pictures are cut out by our own background remover instead.

### Removed
- **Stable Fast 3D on NVIDIA.** It is Mac only again. Its pinned packages (an old
  huggingface-hub and rembg) replaced the lab's own, which breaks the Hugging Face access
  check and the background remover, and TRELLIS.2, Hunyuan3D-2.1 and Pixal3D all beat it
  on NVIDIA. An existing SF3D install there is no longer offered in Generate 3D.

## [0.3.6] - 2026-10-01

### Fixed
- **The viewer loads again.** 0.3.5 shipped with a typo in one script that stopped the
  whole app starting: no tabs, Browse did nothing and dropped models downloaded instead of
  opening. A test now parses every viewer script, so this cannot ship again.
- **A `.provenance.json` beside the GLB is kept.** With Debug off, the viewer deleted
  everything but the GLB, licence record included; the record now stays with the file.

## [0.3.5] - 2026-09-30

### Added
- **Pixel Match: Finish keeps your picture's real pixels.** Text, logos, numbers and faces
  that a generator or a repaint redraws as lookalikes now come through exactly: every
  surface the picture can see takes its real pixel. On by default for Pixal3D models made
  on this machine (their camera is found automatically); untick **Pixel Match** to turn it
  off. Also available as `scripts/photo_paint.py`.
- **Before and after in Finish.** A finished run opens side by side with the model you
  started from, cameras locked together; every finished run on disk has a **Compare**
  button too.
- **Rebuild button for Pixal3D** in Setup & Status. It shows when your install predates
  this repo's latest fixes (such as the 8-step default) and recompiles it in a few
  minutes, downloading nothing. No Terminal needed.
- **Blender shows in Setup & Status**, found or not, with where to get it. Finish and the
  rig tools need it; the viewer never installs it for you.

### Changed
- **Finish no longer repaints by default.** Pixal3D models arrive painted and Pixel Match
  keeps the front exact, so a finish takes seconds instead of minutes and needs no extra
  download. **Also repaint the sides and back** is still there (Apple Silicon, needs the
  8.7 GB Hunyuan paint weights).
- **Pixal3D setup brings BiRefNet-lite** (224 MB), the background remover. Without it the
  cut-out fell back to u2net, which eats thin and light-coloured parts; on a fresh Linux
  install it took a white robot's upper arms. The download is listed before you agree.
- **Mac-only routes point NVIDIA users somewhere.** TRELLIS.2 and Hunyuan3D say "Mac port
  here" and link the official NVIDIA version, instead of a bare "needs Apple Silicon".
- **TRELLIS.2 warns about its gated DINOv3 encoder up front** (Hugging Face login plus
  Meta's approval), so nobody waits out a 14 GB download to hit a login error.
- **Finish runs are easier to read.** The finished model is the only GLB at the top of
  the run folder, named after the asset and its face count (`vanguard_5k.glb`). The
  in-between models sit in `steps/`, numbered in the order they were made
  (`1_retopo.glb` to `4_baked.glb`), and what you started from sits in `input/`. Runs
  made before this keep their old layout and still open and resume.

### Fixed
- **Finish runs on Linux and Windows (NVIDIA).** It used to look for Blender only where a
  Mac keeps it, so it failed on every other machine. It now finds Blender on the PATH or
  in each system's usual folders (`I2L_BLENDER` overrides), and the Finish page says
  before you start if Blender is missing. The repaint needs Apple Silicon for now, so off
  a Mac it is skipped: the photo layer still keeps the front exact, and the sides and back
  keep the generator's own paint. The installers now say if Blender is missing; they
  never install it.
- Starting the viewer no longer kills a Finish run that another process is still running
  (a second viewer, or a script). Only jobs left behind by a crashed session are stopped.
- Finish's list of past runs refreshes when you open the tab.
- **Hunyuan3D-MLX paint now works on a fresh install.** The weight downloader fetched
  paint from Tencent's repo, which is missing two files paint needs and ships a third in
  the wrong format, so a new install could make shapes but not paint them. It now fetches
  Xiong's MLX-ready copy of the same weights (8.7 GB, was listed as 8.3 GB), which also
  includes the RealESRGAN super-res weights, so that manual step is gone.
  Thanks @gabelul for the report (#65).

## [0.3.4] - 2026-09-28

### Added
- `scripts/bootstrap_pixal3d.py --rebuild` recompiles an existing Pixal3D install with
  this repo's patches, which is how existing Mac and Linux installs get the 8-step default.
  Minutes, no model downloads, and no Xcode setup needed.
- **A better background remover.** BiRefNet-lite now cuts the subject out for Pixal3D,
  TRELLIS and SF3D. The old one (u2net) lost white parts against light backgrounds and
  thin things like sword blades and axe handles; BiRefNet-lite keeps them. It is an
  optional 224 MB download from **Setup & Status** (or `scripts/bootstrap_matte.py`);
  without it, runs use u2net as before and say so. Cutout edges no longer carry a thin
  outline of the old background colour.

### Changed
- Generated images now save to `output/images/` instead of `output/images/research_only/`.
  Each image's provenance record still carries Qwen-Image's licence.
- Pixal3D now runs 8 sampling steps instead of 12 by default: 15-30% faster, with the
  same shape and front in our tests. Small markings on the sides the photo can't see can
  come out a little softer; pick **12 (full)** under Steps for hero assets. Mac installs
  get this automatically on their next Pixal3D build; older builds keep running 12.

### Fixed
- Pixal3D no longer offers 1536 in Generate 3D. Its single-image mode only runs at 1024,
  so picking 1536 failed as soon as the run started.
- The finished-model preview in Generate 3D showed the whole viewer (tabs, menu, About)
  inside its own panel. It now shows just the model.

## [0.3.3] - 2026-09-27

### Added
- Finish now bakes the original's detail onto the finished model: a **normal map** (the
  fine relief a retopology throws away) and the source's **metallic-roughness map**, so
  metal stays shiny and skin stays matte instead of everything getting the same flat
  sheen. New "Bake detail" stage, a few seconds long; `--skip-bake` turns it off. The
  normal map was flagged by [@AdrielSantana](https://github.com/AdrielSantana) in #49.
  Good catch, we'd missed it.

### Fixed
- Windows with an NVIDIA GPU: the installer now installs PyTorch with CUDA. It used to get
  the CPU-only build (the only one PyPI has for Windows), so everything ran on the
  processor. Re-running the installer replaces a CPU-only PyTorch. Fixed, pending
  verification on real Windows machines: if you try it, please tell us how it went.
  Reported by [@paisanllc](https://github.com/paisanllc) in #50.
- Pixal3D now writes a record of each run (`<model>.json` beside the GLB): the input
  image, settings, licence and file hashes, like the other routes. It wrote none before,
  from the viewer or the command line. Reported by
  [@paisanllc](https://github.com/paisanllc) in #50.

## [0.3.2] - 2026-09-27

### Added
- The project is now licensed under Apache-2.0, with a `NOTICE` file asking forks and
  derived projects to credit image-to-3dlab. Model weights keep their own licences.

### Changed
- Qwen-Image: the pictures you generate are yours, following Qwen's
  [21 Sept statement](https://x.com/QwenDevs/status/2101917379785838660) that outputs are
  not part of the licensed materials. A 3D model made from one no longer counts as
  non-commercial. The licence text itself still says non-commercial, so we say plainly
  that it is ambiguous and that commercial users should check it themselves.

### Fixed
- A fresh install now includes `trimesh`, `fast_simplification` and `rtree`. The mesh tools
  and 13 test modules needed them, but nothing installed them.
- `scripts/README.md` no longer lists `build_showcase_reel.py`, which isn't in the repo yet.
  The registry tests failed on every fresh clone.
- NVIDIA driver 610 and newer: Setup no longer refuses every model. The driver renamed
  the CUDA field that `nvidia-smi` prints, so we couldn't read the CUDA version and
  treated the card as too old. Found, diagnosed and tested on an RTX 5090 by
  [@paisanllc](https://github.com/paisanllc) in #50.

## [0.3.1] - 2026-09-24

### Fixed
- Windows: the viewer no longer crashes on start after an interrupted job, and stopping
  a job now works there too (it used a Mac/Linux-only call).
- Pixal3D no longer tells you to "enable rembg" for images without a cut-out. It removes
  the background itself, and the badge now says so.
- Setup: the download progress bar now appears under the model you clicked, not at the
  bottom of the page.

## [0.3.0] - 2026-09-24

**Now runs on NVIDIA Linux.** Text to image to 3D works on a Linux machine with an NVIDIA
card, as well as on Apple Silicon: images via stable-diffusion.cpp's Vulkan build, 3D via
Pixal3D and Stable Fast 3D on CUDA. Tested end to end on an RTX 4090 and an RTX 3090 Ti.
One line installs it, and the same line updates it. Windows is wired up but untested.

### Added
- **Text to image to 3D on NVIDIA (Linux, and Windows untested).** The Generate Image
  tab and the Pixal3D route now run on a Linux or Windows machine with an NVIDIA card as
  well as on Apple Silicon. Nothing was ported: both upstreams publish NVIDIA builds, and
  the installers now choose the right one for the machine. The CUDA runtime is bundled,
  so there is no CUDA toolkit to install.
- **`scripts/bootstrap_pixal3d.py`** replaces `bootstrap_pixal3d_cpp.sh`. Macs still build
  from source with Metal. On Linux with the CUDA toolkit it compiles for the card, which
  ran about twice as fast as upstream's prebuilt on a 4090 (unless the toolkit is newer
  than the driver). Otherwise NVIDIA machines get the prebuilt CUDA 12 build when the
  driver is 575 or newer, or it says which driver to install. `--prebuilt` picks the
  prebuilt anyway, for comparing the two. It names
  the route, the size and the licence and asks before downloading, which the shell
  script never did.
- **Stable Fast 3D on NVIDIA Linux, and `scripts/bootstrap_sf3d.py`.** SF3D now runs on
  CUDA when there is a card. The new installer builds its texture baker with CUDA when
  the CUDA toolkit matches PyTorch, with its CPU kernel when it does not, and with Metal
  on a Mac. It also fetches DINOv2 (1.1 GB) up front, which SF3D used to download
  unannounced on its first run, and explains the gated licence step if Hugging Face refuses.
  Setup & Status can now install SF3D by itself.
- **The viewer says when a new version is out.** While it runs, it asks GitHub at most once
  a day for the newest release (nothing about you is sent) and shows a slim banner with the
  exact line that updates this install. Offline, nothing happens. Dismiss it until the next
  release, turn it off on the About page, or set `I3D_NO_UPDATE_CHECK=1`.
- **A one-line installer, which is also the updater.** `install.sh` (Mac and Linux) and
  `install.ps1` (Windows, untested) check the machine, install the code and Python 3.11,
  and print how to start the viewer. Re-running moves to the newest release and refuses to
  overwrite local edits. They download no model weights. `--yes` and `--dry-run` are
  there for scripts and agents.
- **An About page, which also announces updates.** `Credits & Info` is now `About`. Its top
  says hello, names your machine and lists the routes that run on it, with what changed
  in the latest release read from this changelog. The viewer lands there once on a first
  visit and once after each update. The name in the top bar opens it too, and lives in
  `viewer/brand.json`.
- **No silent CPU runs on NVIDIA.** If stable-diffusion.cpp cannot reach the GPU it quietly
  runs on the CPU instead, which takes many minutes per picture. The installer now checks
  for the GPU before downloading weights, and the viewer stops a CPU-only image job at
  once. Both say what fixes it (on a headless Linux box, `apt install libegl1 libgl1`).

### Fixed
- `image_to_3dlab.__version__` said 0.1.0 through the 0.2.0 release. A test now keeps
  it in step with this changelog.
- **SF3D models came out inside a grey slab** when the input came from Generate Image.
  Those images have a transparency channel that is really just noise, and SF3D took
  that as "already cut out", so the background became geometry. SF3D now checks
  whether anything is actually transparent, and cuts the background out if not.
- SF3D on NVIDIA Linux failed at the texture step when the CUDA toolkit did not match
  PyTorch. The baker falls back to its CPU kernel there, but SF3D still handed it GPU
  data. It now bakes on the CPU and hands the result back to the GPU.
- Generate Image read sd-cli's output in 256-byte blocks, so short lines could sit unseen
  until more arrived. It now reads whatever is there.
- Setup & Status said a finished download was a few bytes ("done · 120 B") with newer
  huggingface_hub, which stores the files outside each model's folder and links to them.
  Sizes now follow the links and count each file once.
- Setup & Status showed "0 B of 8.4 GB" while Pixal3D fetched its 674 MB build, and on a
  slow line would have called it stalled. Until weights arrive it now shows the current
  step, and only claims a stall once they have started.
- Pixal3D's CUDA compile ran one job per CPU with no limit, and on a 96-CPU machine
  with 31 GB of memory the compilers were killed for running out of it. It now caps the
  job count by memory as well, and reads a container's real limits, not the host's.

### Removed
- `scripts/bootstrap_pixal3d_cpp.sh`, superseded by `scripts/bootstrap_pixal3d.py`.

## [0.2.0] - 2026-09-23

### Added
- **A `Generate Image` tab, and `Generate` is now `Generate 3D`.** The pipeline assumed you
  already had a picture; this is the step before that. Type a prompt, get an image, hand it
  to Generate 3D. It runs Qwen-Image 2.1 locally through `stable-diffusion.cpp` on Metal.
  Defaults are the measured fast ones rather than the upstream recipe: the model does not
  use guidance, so `--cfg-scale 6.0` was doing two passes per step for nothing.
- **`scripts/bootstrap_qwen_image.py`** — installs that route: a prebuilt
  `stable-diffusion.cpp` binary and 13.4 GB of weights. It names the backend, the route,
  the size and the licence, then stops until you agree. Setup & Status lists it alongside
  the 3D backends and its download button runs this.
- **A `research-only` licence class in `provenance.py`.** Qwen-Image is non-commercial, and
  unlike the existing classes that permits no commercial use at all. `validate_run_policy`
  allows it only for a private showcase, and `allow_conditional` is not consent to it. The
  restriction sits at the front of the chain, so a mesh made from a generated picture
  inherits it.
- **`scripts/blender_agent.py`** — lets a local model build and light a scene in Blender by
  calling a fixed set of verbs rather than writing Blender Python, which small models get
  wrong. Each round that changes the scene is rendered and the picture handed back, so the
  model sees its own work.
- **A visual README.** The page now opens on three source images above the models
  generated from them, and carries a 360° turntable of one of them — a still cannot show
  that a result is a real model rather than a flattering angle. Also `social-preview.jpg`,
  the 1280x640 card for when the repo is linked on X, Slack or Discord (upload it under
  *Settings → General → Social preview*; GitHub cannot take it from the tree). 543 KB
  added in total, against a documented budget in `docs/images/README.md`.
- **`pixal3d_generate.py --gss/--gsh`** — guidance strength is now reachable from the
  wrapper, and `--gss` defaults to 10 rather than leaving `trellis-cli` on 7.5. That
  default is what dropped the warrior girl's sword blade entirely; 10 recovers it.
- **`scripts/retopo_repaint.py --resume`** — reuses any stage artifact already sitting
  beside the output instead of recomputing it, so a run that died in compression is not
  charged for the five-minute repaint a second time (measured: 8s → 0.1s on a
  retopologise+compress run). A zero-byte artifact counts as a stage that died mid-write
  rather than one that finished, so the stage that actually failed is the one re-run.
- **Pixal3D as a backend** — `scripts/bootstrap_pixal3d_cpp.sh` builds the C++/GGML runtime
  (raven38/pixal3d.cpp) with Metal and fetches the 8.1 GB single-view Q8_0 weights;
  `scripts/pixal3d_generate.py` runs image → textured GLB; the viewer offers it alongside
  the other backends. One pass, no repaint stage, 5m50s on the moss fox.
- **`scripts/export_decode_highpoly.py`** — turns a cached decode into the high-poly PLY a
  normal bake reads (19,172,397 faces on the Snag, 98% of which `generate.py` discards).
  Welds and repairs winding per component; deliberately does not decimate, because
  fast_simplification shatters these meshes (1,072 components to 215,842).
- **`scripts/compress_glb_textures.py`** — re-encodes a GLB's textures in place, leaving
  geometry untouched. The paint stage writes a 4096² albedo and a 4096² metallic-roughness
  map as uncompressed PNG: 30.5 MB of a 32 MB asset. Snag 32.0 → 4.8 MB, fox 31.3 → 4.4 MB,
  a difference measuring below the renderer's own sampling noise (5.48/255 against 6.00 for
  the same file rendered twice). Default is core-glTF JPEG at 2048; `--format webp` is
  smaller where the destination handles the extension.
- **Finishing runs are recoverable from the browser** — the Finish panel lists every run
  under `output/finish/`, with a download link for one that completed and a Resume button
  for one that stopped part-way. The job registry lives in the server's memory and dies
  with it; the run directories do not, so a run whose browser tab was closed is no longer
  lost. Each directory now holds a `settings.json` written before the first stage, which
  is what makes a resume faithful; one without it is listed but not offered for resume.
- **Real progress during the repaint** — the paint stage's own `step 7/15` output is
  parsed into the progress panel, with a per-stage and overall ETA extrapolated from
  measured pace rather than a constant. The overall bar is weighted by measured stage
  cost (retopology 5%, repaint 92%, compress 3%), so it moves continuously through the
  five minutes that used to show one unchanging row.
- **Finishing jobs in the browser** (`POST /api/finish`) — retopologise, repaint and
  compress an asset the viewer already has, with SSE progress and the result and record
  fetched by URL. Refuses to start while a generation is running; every setting is
  bounds-checked before it reaches a subprocess argument.
- **`scripts/retopo_repaint.py`** — runs retopologise → repaint → compress as one command,
  keeping every intermediate and writing a JSON record of the settings used, so assets
  finished in a batch are comparable. Emits `I2L_STAGE::` progress lines.

### Changed
- **Generation timings no longer read as hardware-neutral advice.** "10 steps is enough"
  and "1024 is slowest" were written on one Mac; on a fast GPU the extra step costs under
  a second and the advice inverts. The hints now give the mechanism rather than the
  verdict, and the "timings are from one machine, share yours" line is on the Generate 3D
  tab as well as Generate Image — it was only on the faster of the two steps.

### Fixed
- **A generated image's background came back as geometry.** Pixal3D was handed pictures
  that had never been cut out, so it reconstructed the backdrop as mesh: the flat grey
  studio background behind a low-poly fox returned as two enormous white sheets either
  side of its head, welded to the model. Two faults, one behind the other. `has_alpha()`
  decided "already matted" from the file's *mode*, and Qwen-Image writes RGBA whose alpha
  is opaque noise (219-255, nothing transparent, corners included) -- so background
  removal was skipped on every image the new Generate Image tab produces. Behind that, the
  un-matted branch built a command line `trellis-cli` rejects outright (`--pixal3d-weights`
  requires `--sv-image`), which had never been noticed because the first fault meant it had
  never once run. `has_alpha` now inspects the channel rather than the mode, and the
  subject is cut out with u2net before generation, with `--matte` / `--no-matte` to
  override. Asking `trellis-cli` to matte instead was measured and does nothing: it makes
  the same mode-based mistake, and the mesh came back with identical extents and face
  count.
- **Tests and the code they test now share one copy of each module.** `viewer/` and
  `scripts/` are not on Python's path, so test files hand-loaded their modules with
  `importlib` — and every hand-load makes a *new* copy. Where production code imported the
  same name, the test and the code under test held two different objects, so a
  monkeypatch reached nothing. `tests/conftest.py` puts both directories on the path, the
  two exposed files (`download_api`, `backend_catalog`) use a plain `import`, and
  `tests/test_no_module_forks.py` fails if a test ever hand-loads a name production code
  imports. Files whose module nobody else imports are untouched: a private copy cannot
  diverge from anyone.
- **One catalogue of backends, not two.** The Generate tab kept its own list and the
  Setup & Status page kept another, and they had drifted: Stable Fast 3D and the dgrauet
  Hunyuan route were missing from the catalogue entirely, the Xiong route was spelled two
  ways, and asking the readiness endpoint about the image route answered "unknown
  backend" for something the other page lists. `backend_catalog.py` is now the single
  registry every route is looked up in, and a backend that has a live probe of its own
  layers that detail on top rather than replacing it. Routes the viewer cannot install for
  you (SF3D's shell bootstrap, the Tencent-licensed Hunyuan shape clone) say so and print
  the command, instead of offering a button that throws on click.
- **A test that had stopped testing anything.** `tests/test_backend_catalog.py` loaded a
  second copy of the catalogue module under the same name, so a monkeypatch in one test
  file landed on a different object than the code under test held. The "an unsupported
  machine is refused before anything downloads" guard silently passed without refusing
  anything, visible only when the two files ran in a non-alphabetical order.
- **The Setup & Status page now says when a backend cannot run on your machine**, instead
  of offering a Set up button that failed with a raw `[WinError 2] The system cannot find
  the file specified` (reported from Windows, after a successful Hugging Face login).
  Support is declared per backend, so the NVIDIA routes will switch themselves on by
  naming the platform rather than by unpicking a macOS check. The viewer also refuses such
  a download server-side, so nothing is fetched before the failure.
- **Virtual environment paths are resolved per platform** (`.venv/bin/python` against
  `.venv\Scripts\python.exe`), and a command that is missing is now explained — "run
  `uv sync` in ..." — rather than surfacing the operating system's error number.
- **`pixal3d_generate.py` could not run on a relative path.** `trellis-cli` is launched from
  its own tree so it can find its Metal library, so a relative input or output resolved
  against *that* directory and the run died immediately with `can't fopen`. Both paths are
  resolved before the command is built.
- **A finished Finish run left the browser with no GLB.** The worker's own
  `I2L_STAGE::done` marker reached the browser as a `phase: "done"` event carrying no
  artifact URLs. The page treated it as the job's completion, closed its event stream on
  it, and so never received the real completion event — the only one with `result_url` —
  leaving a download link pointing at `undefined` while the finished asset sat complete
  in `output/finish/`. The worker's marker is now swallowed: only the job API, the one
  thing that knows the URLs, may end a run.
- **The last stage in a progress panel never ticked.** A stage was only marked done when
  a *later* stage started, and the last stage has none, so it sat on "estimating…" for
  good. A terminal event now completes the whole list (and marks the running stage failed
  on an error). Affected Generate as well as Finish.
- **The Finish progress bar never filled.** Its fill was styled by `#generate-overall-bar`
  alone, an id the Finish panel's identically structured bar does not have; the rule is
  now `.progress-track > div`.
- **Stages with no sub-progress claimed to be estimating.** Retopology and compression
  report no percentage of their own, and the panel rendered that as `· ~estimating…`,
  which reads as a stall. They now read `running`.
- **Normal bakes came out as rainbow confetti, and now do not.** The decode is non-manifold,
  so winding repair cannot converge and roughly half the rays returned the hit normal
  reversed — 48.9% of hits more than 90° from the low-poly normal, upper quartile 164°. A
  tangent-space normal cannot point into the surface, so `blender_bake_normals.py` negates
  any texel that does (`--keep-sign` opts out) and reports the fraction, which reads as the
  source's winding quality. Negative-Z texels went from 48.1% to 0.1%.
- `blender_bake_normals.py` no longer ties `max_ray_distance` to the cage extrusion, shade-
  smooths the bake source, and takes `--device`.
- **Retopology face targets were silently doubled.** The Decimate ratio was computed against
  `len(mesh.polygons)`, but COLLAPSE decimation applies its ratio to *triangles* and the
  voxel remesh before it emits *quads*. Asking for 40,000 faces produced 79,991; asking for
  20,000 produced 39,361. Now computed against the triangle count: 40,000 lands at 39,987.
  Face counts recorded before this fix are roughly twice what was requested.
- `blender_retopo_bake.py` welds by position before doing anything else, and accepts a voxel
  fraction of `0` to skip the remesh. A glTF mesh arrives split along every UV seam and
  measures as broken until welded — the shipped Snag reads 237,359 non-manifold edges as
  loaded and 2,671 welded, the same file.

### Removed
- **The repository was slimmed from 244 MB to 8.5 MB and its history rewritten.** This is
  an image → 3D pipeline people clone and run, and 96% of what it carried was not that:
  a promo-video project with its own brief, bug notes, audio masters and renders; 90 MB of
  backend-comparison meshes; screenshots from working sessions; per-creature rigs and
  animations; and 49 run manifests pointing at source art the repository does not contain,
  so none of them could run for anyone else.

  All of it still exists for us — `videos/`, `assets_to_test/`, `manifests/*.json` and
  `characters/<name>/` are git-ignored rather than deleted. Per-creature rigs and
  animations moved into `characters/<name>/` alongside their own tests, so `scripts/` and
  `tests/` now describe the pipeline and nothing else.

  **Two consequences worth knowing.** The history was rewritten with `git-filter-repo` and
  force-pushed, so anyone holding an existing clone or fork needs a fresh clone — an old
  copy cannot be reconciled with the rewritten history. And **entries further down this
  file reference files that are no longer in the repository**; they were accurate when
  written, and nothing in the pipeline depends on them.

### Fixed
- **`blender_retopo_bake.py` silently shipped meshes it had not retopologised.** Blender's
  QuadriFlow declines with a *warning* rather than an exception when it will not run, so the
  `try/except` never fired, the operator left the mesh untouched, and the script wrote the
  intermediate voxel mesh while printing an "out faces" line as though it had worked. On one
  asset that produced 1,324,656 triangles from a request for 20,000 -- 4.7x **larger** than
  the input. It now verifies the face count actually moved, falls back to collapse
  decimation, and fails loudly if nothing reduced the mesh.

  QuadriFlow refuses every mesh this pipeline produces, and its error message is a red
  herring. Ruled out by measurement: manifoldness (zero non-manifold edges and vertices
  after the voxel remesh), inconsistent normals, component count (refused on a single
  separated component), and size (refused at 58k faces). It accepts a primitive sphere.
- Ignore `hunyuan_mlx/*/outputs/`. The paint stage writes its results beside its own code,
  64 MB on the first run, into a repository deliberately cut to 8.5 MB.
- Expose the reduced mesh's surface response as arguments to `blender_retopo_bake.py`
  (`metallic`, `roughness`, `ior`). Only base colour is baked, so the source's
  metallic-roughness *map* does not survive and the material would otherwise ship
  mathematically flat, which reads as dead plastic under any light. The right values depend
  on whether the artwork is wet bark, dry stone or painted metal, so they are tuned per
  asset rather than fixed; the defaults are a neutral organic surface.
- Add `--clay` to `scripts/render_glb_comparison.py`, which strips materials and renders
  neutral grey. Texture and geometry fail in different ways, and a broken UV map makes a
  sound mesh look ruined, so a shape comparison has to take the paint off.

### Fixed
- **Filter degenerate decode faces on the CPU instead of on Metal.** Boolean-mask indexing
  a multi-million-row tensor on MPS returned a garbage index -- observed as
  `index -1097849984 is out of bounds: 0, range 0 to 7419814` while dropping 426 bad faces
  from a 7.4M-face decode. Metal work is queued, so the fault surfaced later at the first
  synchronisation and killed a run whose sampling had already finished. The gather is cheap
  at this size and the result is identical. The fault has not reproduced, so this is a
  precaution against the most likely trigger rather than a confirmed fix.

### Added
- Add an `mlx` sparse-attention backend for TRELLIS.2 on Apple Silicon
  (`scripts/patch_trellis_mlx_attention.py` plus `image_to_3dlab/mlx_attention.py`),
  selected with `--sparse-attn-backend mlx`.

  TRELLIS.2-4B has a head dimension of 128. PyTorch's MPS backend has no fused attention
  kernel, and the vendored Metal kernel supports head dimensions only through 64, so the
  model falls back to unfused SDPA. Measured at the real Stage-3 shape (9,801 tokens,
  12 heads, head dim 128), **attention is 93.2% of sampling time**.

  On a full 1024-cascade Storm Ram run against a recorded baseline with identical seed and
  parameters, sampling went from **1760.7s to 963.6s (1.83x) at fp32**, and to **552.2s
  (3.19x) at fp16**. Two incidental findings: fp16 on torch MPS SDPA is *slower* than fp32,
  so half precision is not a lever on the old path; and the MLX-vs-torch fp32 difference is
  ~1e-3 on unit-scale inputs, arising from MLX's arithmetic on Metal rather than from the
  fused kernel.

  The change is additive. The existing `sdpa` path is untouched and remains the default,
  and the new backend defaults to fp32 so it changes speed without changing precision.
  `I2L_MLX_ATTN_DTYPE=fp16` opts into the faster, lower-precision path.

  Requires `mlx` in the vendor venv:
  `uv pip install --python vendor/trellis-space-mac/.venv/bin/python mlx`.

### Added
- Expose the sparse-attention backend in the web UI's TRELLIS panel
  (`sparse_attn_backend`, validated to `sdpa` or `mlx`, passed straight through to the
  wrapper). It defaults to `sdpa` because `mlx` needs
  `scripts/patch_trellis_mlx_attention.py` applied to the vendored checkout and mlx
  installed in its venv, and a default that fails on a fresh clone is worse than one that
  is merely slower.

### Added
- Offer attention precision as part of the web UI's backend choice: `sdpa`, `mlx`
  (fp32) or `mlx-fp16`. Precision is a property of the fused MLX kernel, so it belongs
  to the same control rather than a second one -- fp16 on the stock `sdpa` path is
  measurably *slower* than fp32 and would be a meaningless combination to offer. The
  chosen precision is pinned into the job's environment rather than inherited, so two
  runs that look identical in the UI cannot compute different things.

### Added
- Surface the MLX attention backend in the browser: a readiness check
  (`mlx_attention_status`) reports whether the vendored checkout carries the dispatch
  branch and whether mlx is installed in its venv, the Setup card names whichever step is
  missing, and the backend's options are disabled until both are satisfied rather than
  left to crash a run partway through. Readiness is advisory: the default `sdpa` path
  needs none of it, so an unready MLX never blocks generation.
- Document the attention backends in the in-app Credits & Info tab and
  `docs/info_and_credits.md`, including Apple MLX's attribution and a Speed section giving
  the measured 34.3 / 22.4 / 14.3 minute comparison and its caveats.

### Fixed
- Record the attention precision in the run manifest (`sparse_attn_dtype`). It travels by
  environment variable rather than by flag, so two runs that computed different things
  produced identical provenance records and a comparison made later could not be
  interpreted. It is `null` for non-MLX backends rather than a default, because a
  plausible-looking value would be a lie in a provenance record.

### Added
- Add `scripts/render_glb_comparison.py`: render several GLBs from one fixed camera,
  headlessly, and lay them out as a single comparison image for documentation. It never
  touches a running Blender session, and it crops every panel with one shared box, because
  per-panel crops rescale subjects independently and manufacture differences between assets
  that are actually identical. Also adds `docs/images/` with a size and naming convention,
  since this repository is deliberately slim.

### Fixed
- Correct the attention-backend claims in the web UI and the Credits & Info tab. They
  advertised a fixed speedup, which is true at 1024 and false at 512: attention cost grows
  with the square of the token count, and at 512 the stock path is already fast enough that
  the fused kernel's advantage is cancelled by the cost of moving tensors into MLX and back
  (measured 176s against 184s, inside noise). The guidance now says where the option is
  worth choosing, and records that the choice does not change the output.

### Fixed
- Release MLX's reserved Metal memory at the sampling/decode boundary, and report how much
  was held. Three 1024 runs failed during decode with MLX resident in the process, each
  with a different symptom -- a garbage negative index, an out-of-range hashmap lookup, and
  a sparse tensor size mismatch. Varied corruption-shaped failures fit memory pressure
  better than one logic bug, and re-decoding the same cached latents in a fresh process has
  succeeded every time. MLX keeps a buffer cache separate from torch's, which stays claimed
  after sampling while decode -- the most memory-hungry stage -- runs without that headroom.
  **This is a hypothesis under test rather than a confirmed fix**, which is why it prints
  what it released instead of acting silently.
- Gate the MLX attention tests per test rather than at module level. A module-level skip
  was silently disabling the pure packing-maths tests in any interpreter without torch and
  mlx, which is the one the suite normally runs under: ten tests reported as skipped when
  six of them needed neither library.

### Added
- Document a second, independent colour effect in TRELLIS.2: at `1024_cascade` an asset can
  come out markedly desaturated compared with the same asset at `512`, and the effect
  follows the pipeline type rather than the seed (two seeds per setting, clean split). Each
  pipeline type selects a *different texture flow model*, so changing resolution changes
  which model paints the asset rather than only how finely it samples. Recorded in
  `docs/trellis2-flat-illustration-colour-drift.md` with a four-panel comparison.

### Added
- Test a third-party report that PyTorch's MPS attention silently returns garbage above
  ~18,000 tokens, and record that **it does not reproduce here**. Measured against a CPU
  reference, torch MPS tracks it to ~1.5e-07 up to 32,768 key/value tokens chunked, and up
  to 12,288 unchunked, with no cliff. The write-up states what that does not establish: the
  unchunked path could not be tested past 12,288 because the score tensor exceeds 16 GiB,
  and it was measured on one torch version. It also notes why this repository may be immune
  — the `sdpa` branch already chunks the query axis for memory reasons — and that MLX's
  fused kernel never materialises the score tensor at all.

### Fixed
- Correct the record on the decode faults. Releasing MLX's Metal cache before decode was
  committed as a hypothesis under test; instrumenting the boundary refuted it, showing MLX
  holding 0.31 GB with a 0.17 GB peak against a decode needing tens of gigabytes. The call
  stays because it is cheap and correct, but it is **not** a fix. The documentation now says
  the cause is unknown, and names the untested control: every clean decode so far was either
  a small mesh or a from-latents run, so the backend is perfectly confounded with sampling
  and decoding in one process at scale.

### Added
- Add `blender_quadruped_pipeline.py`: staged Rigify binding with alignment checks,
  reference-pose capture, profile-tuned walk/trot and standing transitions, audit
  reports, and a documented LLM-assisted tuning workflow. Visible meshes are not remeshed.
- Document the accepted fox trot, rejected neck-deformation experiments and
  portability requirements in [the reusable quadruped gait plan](docs/reusable-gait-quadruped-trot.md).
- **A reusable quadruped gait for the Rigify `basic_quadruped` metarig**:
  `scripts/quadruped_gait.py` holds the maths as pure functions and
  `scripts/blender_quadruped_walk.py` drives Blender. `--gait walk|trot|scamper` with
  cadence, stride, lift, bob, roll and tail motion all derived from *the rig's own*
  proportions -- the ram and the fox are within 5% in height but have inverted limb
  segments, so absolutes copied between creatures over-reach the IK and skate the feet.
  Rotation axes are calibrated by probing each chain rather than assumed, because Rigify
  bone rolls differ between chains and a wrong guess still prints plausible numbers.

  Authored cycles **audit themselves** against the failures this pipeline has actually
  shipped, each bound carrying the measured number that justifies it: a welded body
  (0.00 motion), high-stepping (8.72% of body height), over-striding (3.3x), feet that
  skate (planted 6 frames of 33), and a loop that pops. Bounds scale with the gait, so a
  scamper is not failed for lifting more than a walk.

  Two relationships hold the result together, both measured on the accepted reference
  walk and confirmed independently on a second animal: **foot lift is 0.27x stride** --
  set independently it drifted to 1.18 and the gait marched on the spot -- and lateral
  body roll is **0.35x the vertical bob**, since matching the two puts a hip swing at
  stride frequency that reinforces with the tail into a disco strut.

  Full findings, including the fox's 94.3%-extension foreleg and what it forbids, are in
  `docs/quadruped-gait-2026-09-20.md`.
- **`scripts/blender_bind_rig.py` binds a mesh to an armature headlessly**, driving the
  existing voxel-proxy weight transfer on a saved `.blend` rather than over the live GUI
  socket, where a remesh of a few hundred thousand vertices blocks Blender's handler long
  enough to wedge the session. It applies object scale before solving: `voxel_size` on the
  Remesh modifier is measured in *local* space while `mesh.dimensions` is world space, so
  a mesh scaled 1.5 silently got a proxy 1.5x coarser than requested -- coarse enough to
  fuse a quadruped's legs and bleed weights between them. Mismatched mesh and armature
  scales also distort every later deformation.

  With `--generate-rigify` it runs Rigify generation first (reusing `blender_rebind`'s
  `regenerate_rigify`) and binds to the generated rig's `DEF-` bones instead of to the
  metarig, which is what makes the result posable from the IK/FK controls rather than by
  dragging deform bones. Scale is applied to the metarig *before* generation, since a rig
  generated from a scaled metarig is born scaled and applying scale afterwards has to
  fight the constraints, drivers and widget sizes generation just created. Rigify's `WGT-`
  control widgets are excluded from mesh selection.

### Fixed
- **Bone heat weighting failed on every bone at once when the voxel proxy had loose
  islands.** A voxel remesh of a generated decode routinely leaves a few orphan specks
  floating off the body -- one moss fox produced 13 isolated 8-vertex cubes. Bone heat
  solves a single linear system across the whole surface, so an island with no bone inside
  it makes that system singular: Blender reported "failed to find solution for one or more
  bones" and left *all* 34 vertex groups empty, not just the islands'. `transfer_weights`
  now reduces the throwaway proxy to its largest connected island first, which took that
  fox from 0 of 34 groups weighted to 34 of 34 with no unweighted vertices.

### Added
- **`scripts/README.md` indexes every tool in `scripts/`, and a test keeps it honest.**
  Ninety-odd scripts had no index, so the only way to find out whether a tool already
  existed was to read the directory listing and guess from filenames. The new registry
  groups them by what you are trying to do — generate, pre-flight, repair the mesh,
  texture and material, measure and judge, Blender staging, Blender geometry, rig and
  animate, vendor patches.

  It is generated from the scripts' own docstrings rather than written beside them,
  because a hand-maintained index of that size is wrong within a month and a wrong
  index is worse than none. `tests/test_scripts_registry.py` fails if a script is
  missing from the registry, if the registry names a script that no longer exists, or
  if a summary has drifted from its docstring — so a new script is not finished until
  it is listed. It honours `.gitignore`, so deliberately local tools stay unlisted.

- **`scripts/paint_eyes.py` repaints a generated head's eyes at a usable resolution.**
  No image-to-3D backend models eyes; they paint them into the same atlas that carries
  the whole body, and eyes are small, so they get almost nothing. A clay render of the
  moss fox's head shows a smooth muzzle with a faint mound where each eye belongs, and
  its 1024x1024 atlas spends about a 25x25 patch on each one — no iris edge, no pupil,
  no highlight, and the two sides do not match, because the generator hallucinated each
  independently. Every backend here fails this way; the fox is just where it was measured.

  The script gives each eye its own planar UV projection and a small dedicated material,
  so an eye gets ~300 texels across without growing the shared atlas. The patch starts as
  a resample of the original texture, so the fur around the eye and the boundary with the
  atlas material are unchanged; only the eye is painted over it. Placement is measured,
  not guessed: image moments fit the dark almond the generator painted, so the new eye
  lands where the old one was and stays consistent with the eyelid shading around it.
  That fit is also what makes it work on an unfamiliar creature — the only per-asset
  input is a rough point inside each eye. The roughness map is painted too, so the eye
  is wet and catches a real specular highlight rather than a baked white dot.

  Everything about the eye is a knob (`--iris "#6f9ec4"`, `--pupil-scale`, `--iris-scale`,
  `--sclera`, `--forward`), one iris colour derives its own rim and limbal ring, and a
  material whose roughness is a plain value rather than a packed map is handled by
  synthesising the map. It keeps the original UVs in a backup layer, so `--revert` undoes
  the whole edit and the style can be re-tuned without reimporting, and `--export` writes
  a GLB with that working layer left out.

- **A runnable manifest template.** `manifests/example-trellis2.json` is a copy-and-edit
  starting point and the only tracked manifest, with `manifests/README.md` explaining why
  the rest are ignored. It also documents the detail that is easiest to get wrong: paths
  inside a manifest resolve relative to the manifest file, not the working directory.
- **`docs/browser-workshop.md` is linked from the README.** It is the product and
  architecture boundary for the browser workshop — upload a creature image, generate a 3D
  asset, make it deformable with a known rig, paint it, author an animation, export a GLB
  — and nothing pointed at it.

### Changed
- `blender_joint_markers.send` takes an optional read timeout; it was hard-coded to 300s.


### Added
- **A local, non-blocking TinyCLIP advisor for TRELLIS.2 inputs.** The Generate page now
  warns about flat/vector-style artwork before an expensive run and scores a selected
  image with the pinned MIT-licensed TinyCLIP ViT-8M/16 checkpoint. Conservative
  thresholds catch both known near-black flat-dog inputs while leaving ambiguous images
  as uncertain. The advisor never alters the source or disables generation; manual visual
  inspection remains the fallback.
- **TRELLIS.2 flat-illustration input guidance and investigation.** Controlled MPS/CUDA,
  colour, style, resolution, and material-stage tests traced the near-black dog outputs to
  an input-dependent upstream material-generation failure, strongest on flat/vector art
  without recognizable 3D lighting cues—not to the Metal port. The guide documents the
  current user recommendation, evidence, regression set, and next product steps.
- **Ram headbutt and Rigify pose curves.** A headbutt/charge clip for the custom
  quadruped rig (horns as the weapon, jaw shut, front legs as landing gear that fold
  back at impact), plus walk/trot and headbutt curves retargeted onto a
  Rigify-generated quadruped. The Rigify headbutt drives only the `spine_fk` chain:
  `head`/`neck` pose bones exist on the Basic Quadruped metarig but move zero deform
  bones, so posing them is dead motion.
- **`--hind-lead-l` / `--hind-lead-r` on the walk cycle.** Swing amplitude is
  symmetric, so more forward reach always bought an equally bigger backward kick.
  These add a static per-side bias after the cosine, shifting a leg's swing range
  forward without changing its span.
- **RigNet inference on Apple Silicon**, via a patch to the vendored checkout plus
  glue that drives its five-network pipeline on our own model ids. Spike is paused,
  not concluded — see `docs/progress/2026-08-21-rignet-spike.md`.
- **Reusable Blender scene helpers** for the dungeon-stage lane: append a rigged
  character into the live scene, inspect a scene or unopened `.blend`, frame an orbit
  camera, and bake a named Action's frame sequence at the locked stage angle.

### Fixed
- **TRELLIS recovery checkpoints now exist before decoding starts.** Upstream
  `pipeline.run(return_latent=True)` still decoded before returning its latents, so a
  decoder crash could erase an hour-long sampling run even with Debug enabled. The
  wrapper now postpones that built-in decode, checkpoints the sampled latents first, and
  performs one decode instead of two. Failed web-UI runs retain the checkpoint even when
  Debug is off; successful non-debug runs remove it after the GLB has been written.
- **An image with alpha is not necessarily an image that was cut out.** The TRELLIS
  wrapper gated on "does any pixel have alpha < 255", which two transparent letterbox
  bars satisfy while the subject still sits on an opaque backdrop. `preprocess_image`
  keeps every opaque pixel, so the backdrop was reconstructed as geometry: a ~45-minute
  run at resolution 1024 ending in a slab behind the subject. The wrapper now also
  measures the outer border ring and refuses an uncut image up front, naming the
  measurement and offering `--allow-uncut` for a subject that genuinely reaches the
  frame edge. Across this repo's own assets the split is total — every real cutout
  scores 0.0%, the one uncut image scored 39%.
- **The web UI now rejects an uncut image at upload**, before a job is created, with the
  same measurement in the message. It imports the wrapper's helper rather than restating
  the rule, because the original bug came from the UI and the wrapper each keeping their
  own idea of "has alpha". If the check cannot run (no numpy in the server interpreter) the
  upload proceeds and the wrapper refuses it at run start instead.
- **A failed generation now says why in the browser.** The error banner reported
  `generator exited with code 1` while the real explanation -- an alpha refusal, a missing
  weight, a traceback -- sat unread in the log tail. The job now walks back past the
  progress chatter and surfaces the generator's own last words, keeping the exit code as a
  separate field.
- **Quadruped joint markers were mirrored, and four were missing.** Every `*_L`
  marker sat at x<0.5 and every `*_R` at x>0.5, so the rig's left leg was the
  character's right — caught by eye on the Tempest Ram. `blender_build_rig.py` also
  referenced four `*_toe` markers the table never defined, crashing the rig build the
  first time the pipeline ran end to end on a non-fox character. The hind mid-leg
  joint is now `stifle` rather than `knee`, matching the front limb's naming, and the
  armature is `QuadRig` rather than `FoxRig`.
- **`rigify_walk_pose.sample()` accepted degenerate frame counts**, raising
  `ZeroDivisionError` at zero and returning two frames of nonsense at one. It now
  raises `ValueError`, matching both sibling pose modules.

### Added
- **Rig Review room with deform/fit skeleton separation.** Inspect tapered deform bones,
  search their hierarchy, lower mesh opacity, toggle x-ray rendering, and optionally load a
  fingerprint-verified `.rig.json` fit skeleton mapped in armature-local coordinates. Select
  and drag fit joints in the viewport, edit precise positions, mirror paired changes,
  undo/reset corrections, and download the revised sidecar for Blender rebind. A matching
  prepared `.blend` can be submitted directly to a queued headless Blender rebind; progress
  covers Rigify regeneration, voxel weight transfer, and export, then the replacement GLB
  is loaded automatically with downloadable artifacts.
- **Animate room for rigged GLB/GLTF inspection.** Load a bound character, inspect its
  bone/skinned-mesh/clip inventory, toggle the skeleton, play or scrub embedded animation
  clips, switch back to the bind pose, and control loop playback in the browser.
- **Click-to-inspect deform bones in Animate.** Always-visible joint markers can be selected
  without mistaking an orbit drag for a click; the inspector shows hierarchy plus immutable
  bind and live pose transforms while clips play.
- **Generate-page jobs now survive the server dying.** All job state (subprocess handle,
  event log) lived only in the web server's process memory, so if `viewer/serve.py` itself
  crashed or was closed mid-run — which happened twice on 2026-08-20, once as a silent
  death and once as a false "stuck" alarm that turned out to be a slow-but-healthy run —
  there was nothing on disk to say a job was in flight, and its detached subprocess
  (`start_new_session=True`, so Cancel can `killpg` it independently) could be left running
  as an untracked ghost. Each job now writes `<job-dir>/pid` the moment its subprocess
  starts; on the next server startup, `_reconcile_orphaned_jobs` finds any leftover pid
  files, kills whichever processes are still alive, and annotates that job's `run.log`
  either way so it stops trailing off silently. A clean shutdown (Ctrl-C, `kill`) now also
  kills the active job's process group before exiting, via new `SIGTERM`/`SIGINT` handlers
  in `serve.py` — previously only `SIGINT` was even caught, and neither one touched the
  child.

### Changed
- **Xiong's Hunyuan3D-MLX shape+paint port moved from `vendor/hunyuan-mlx-paint`
  (git-ignored) into this repo's tracked tree at `hunyuan_mlx/`.** It's MIT-licensed code,
  so cloning this repo alone now gets it; only `weights/` (git-ignored) needs a separate
  download, via the new `hunyuan_mlx/download_weights.py` (Hugging Face). The two patch
  scripts that used to reapply fixes to the git-ignored vendor copy
  (`scripts/patch_hunyuan_xiong_shape_deps.py`,
  `scripts/patch_hunyuan_paint_occlusion_fill.py`) are retired — their fixes are just part
  of the tracked source now. dgrauet's shape stage (`vendor/hunyuan-mlx`, used by the
  hybrid backend) stays vendored on purpose: it's Tencent-licensed *code*, not just
  weights, and a fresh A/B against Xiong's 2.0 shape stage (2026-08-19) confirmed it's
  still the cleanest shape available, so the hybrid backend is kept.
- **`hunyuan-mlx-xiong` Generate-page backend now exposes model choice** (2.1 / 2.0 /
  2.0-turbo, default 2.0) instead of hardcoding 2.1. Benchmarked 2026-08-19: 2.0 is
  fastest-to-clean-result and Xiong's own recommended pick; 2.1 was never Xiong's
  recommendation (weaker DINOv2-large conditioner). See `docs/hunyuan-mlx-recipes.md`.

### Fixed
- **Setup panel showed all Hunyuan3D-MLX (Xiong, full pipeline) shape weights as missing,
  even when downloaded.** `_hunyuan_xiong_readiness()`'s `weights` field was a flat
  `{name: bool}` dict; the frontend indexes into it expecting `{label, present, human}`
  objects (the shape every other backend uses). A JS boolean has no `.present`/`.label`
  property, so the panel always took the "missing" branch and rendered the model name as
  the literal string `"undefined"`. Confirmed on this repo's real weights: all three
  models (2.1, 2.0, 2.0-turbo — 13.7 GB / 4.6 GB / 4.6 GB) were actually on disk the whole
  time.
- **Generate mode's alpha-transparency check silently blamed the image when Pillow wasn't
  installed.** `image_has_transparent_alpha()`'s bare `except Exception` caught a missing
  Pillow import the same as a genuinely opaque image, so on any interpreter without Pillow
  every upload failed the check — "no transparent alpha foreground" — regardless of
  whether the image had real transparency. Confirmed on `leather_satchel.png`: alpha range
  0–255, but the server's own interpreter had no PIL at all. Now raises a clear,
  actionable error instead of a wrong 422. Quick start updated to set up a small venv with
  Pillow for exactly this reason — a bare `pip install Pillow` outside a venv refuses to
  run at all on Homebrew Python.
- **Generate page showed no progress at all during Hunyuan's shape stage.**
  `_hunyuan_parse_line` only recognized paint-stage print lines plus a single
  `"shape generated"` completion marker for the *entire* shape stage — the shape
  pipeline's own `[denoise] i/n`, `[vae] grid...`, `[mesh]...` progress lines were logged
  as raw text but never turned into progress events, so the browser sat at 0% for the
  whole shape stage (seconds to tens of minutes depending on model/settings) before
  jumping straight to 100%. Found via a real web-UI test run. Now maps shape-stage denoise
  steps, VAE decode, and mesh extraction to incremental `phase: "shape"` progress.
- **Two "patchy" weight-wiring workarounds in Hunyuan's paint stage, closed properly**
  now that the code is ours to edit rather than an untouchable vendored blob. (1) The
  `weights/dinov2-giant` symlink is gone — `run_paint_pbr.py` and
  `test_pbr_parity.py` now load DINOv2 directly from where it actually ships
  (`weights/hunyuan3d-paintpbr-v2-1/dinov2/`). (2) RealESRGAN super-res weights
  (`weights/realesrgan/rrdbnet.npz`) had no documented source or reproducible conversion;
  `hunyuan_mlx/paint/scripts/convert_realesrgan.py` now fetches the official
  `xinntao/Real-ESRGAN` release and converts it — verified bit-identical to the
  previously-undocumented file already in place.
- **Hunyuan paint-stage texture tear on concave geometry** (inner thigh, armpit, ear
  folds) — present on both Hunyuan backends since they share the same paint code. The old
  `MeshRender.inpaint()` filled camera-occluded texels by grabbing the nearest
  already-painted texel in flat 2D UV-atlas space; xatlas packs unrelated 3D regions next
  to each other on that flat sheet, so occluded creases got filled with an unrelated
  chart's color. Root-caused by measuring true camera occlusion directly (7.8% of surface
  texels invisible from all 6 fixed views, clustered into ~7 localized regions — a real
  occlusion signature, not rasterizer noise). Fixed via `MeshRender.inpaint_occlusion_aware()`,
  which fills occluded-but-in-chart texels from their nearest neighbor in 3D surface space
  instead. Verified end-to-end on a real asset.

### Added
- **New Generate-page backend: Hunyuan3D-MLX (Xiong, full pipeline)**, alongside the existing
  dgrauet-shape + Xiong-paint hybrid (now labeled explicitly as such in the dropdown so the
  two aren't confused). New `scripts/hunyuan_mlx_xiong_generate.py` chains ZimengXiong's own
  shape stage (`vendor/hunyuan-mlx-paint/python/shape`, a separate venv/weights from the
  hybrid's dgrauet shape stage) into the same paint stage the hybrid already uses — one
  author, one repo, end to end. Exposes shape-stage quantization (`quantize=8` by default)
  since ZimengXiong's shape stage runs full-precision by default, which measured ~48 minutes
  for one shape-only run versus dgrauet's ~5 minutes; the quantized default is unbenchmarked
  for speed as of this writing. Details and caveats in `docs/info_and_credits.md` and the
  Generate page's Credits & Info tab.
- **`docs/info_and_credits.md`** — an elaborated, editable Markdown counterpart to the
  in-app Credits & Info tab.
- **`docs/progress/`** — a home for targeted, curated writeups going forward, as opposed to
  the raw investigation logs (see Changed, below).
- **Generate page now drives all three backends** (TRELLIS.2 clean port, SF3D, Hunyuan3D-MLX)
  instead of only TRELLIS. `viewer/generate_api.py` gained a `BackendSpec` registry
  (interpreter, wrapper, settings validation, progress parsing, and readiness are all
  per-backend) so the job runner, SSE progress stream, and setup-status check dispatch by
  backend id instead of being hardcoded to one. New `scripts/hunyuan_mlx_generate.py` chains
  dgrauet's shape stage, a `fast_simplification` remesh, and ZimengXiong's paint stage
  (bridging their two separate venvs) into one CLI, mirroring `trellis_space_generate.py`'s
  shape — the exact recipe (octree_resolution=512, ≤500k-face decimation) validated
  end-to-end on 2026-08-18. The paint stage's seed is now configurable (`PAINT_SEED` env var)
  instead of hardcoded. Job output folders are now named `<image>__<backend>__<timestamp>`
  (or a user-supplied label) instead of an opaque UUID, so a batch of generate-page runs
  stays legible without manual renaming. The ComfyUI Hunyuan path was evaluated and dropped —
  all three "Mac ComfyUI" candidates found still ship Tencent's unmodified CUDA-only
  `custom_rasterizer`, which cannot build on macOS at all.
- **`scripts/mark_asset.py`** — an append-only register of human verdicts on generated
  assets (`output/verdicts.jsonl`). The provenance sidecar records source art, settings and
  output but never whether the result was any good, so a render that looked right could not
  be traced back to the GLB that produced it. Keyed by content hash because the interesting
  derived assets have no sidecar and get renamed; snapshots the forensic measurements beside
  the verdict so it accumulates into the fine-tuning dataset described in
  `docs/training-trellis.md`; and records whether the judgement was made backface-culled,
  since a double-sided verdict cannot distinguish a solid mesh from a hollow one.
- **`scripts/restore_pbr_material.py`** — re-attaches the metallicRoughness map that
  `--material-mode matte` orphaned, on assets already on disk. `matte` only ever rewrote the
  GLB's JSON chunk, so the 3072² map is still in every file we shipped, merely unreferenced;
  restoring it is a JSON edit rather than a regeneration. Also restores `metallicFactor: 1.0`
  (in glTF the factor multiplies the texture — restoring the map while leaving the factor at
  0.0 changes nothing) and turns `doubleSided` off to match the reference. Verified on the
  moss fox: the orphaned texture has an all-zero red channel and G/B distributions matching
  the Hugging Face reference's own MR map.
- **`scripts/glb_forensics.py`** — dumps what a GLB actually contains (PBR channels present,
  `doubleSided`, texture sizes, boundary vs non-manifold edges, winding, signed volume,
  edge-length CV) so a reference asset from a hosted demo can be diffed against ours
  instead of judged by eye. Reads the glTF JSON chunk directly rather than through a mesh
  library, because loaders normalise materials — the very thing being inspected.
- **`docs/hunyuan-eval-2026-08-13.md`** — Hunyuan3D evaluated from first principles, with
  every claim graded MEASURED / READ / CLAIMED. Records that upstream Hunyuan3D has been
  unmaintained since October 2025, that the "CUDA-blocked paint stage" was a build-system
  problem, and that a dev's April port notes are pinned to a diffusers release that is now
  two versions stale with the two most output-affecting fixes coupled to it.

### Changed
- **The old `docs/` tree (60 files: `docs/legacy/` plus every dated session-investigation
  doc) is no longer tracked.** It was our own working notes, not something a user of this
  repo needs, and it had accumulated broken cross-references as things moved. It now lives
  in an untracked, gitignored `journal/` folder (still on disk locally, still in git history
  before this commit — nothing was deleted, only untracked). `docs/` is being rebuilt as a
  smaller, curated, tracked folder going forward (see Added, above); `CLAUDE.md` and
  `README.md` had their now-dead `docs/...` links removed or replaced with inline summaries.
- **`viewer/` model panes now use image-based studio lighting instead of a 3-point rig.**
  The three directional lights (borrowed from `scripts/blender_stage.py`'s diagnostic rig)
  gave asymmetric, harshly-shadowed results that didn't match how Blender's Material
  Preview/LookDev viewport actually lights an object — that viewport uses a studio HDRI
  environment map, not lamps. Added `vendor/environments/RoomEnvironment.js` (ported from
  three.js's own example) and bake it per-renderer with `PMREMGenerator` into
  `scene.environment`, with only a faint hemisphere light left for ambient fill.
- **`--material-mode` now defaults to `pbr`, not `matte`.** `matte` discarded TRELLIS's
  metallic-roughness map and pinned the factors flat, so every organic asset shipped with no
  specular response under any light. Measuring our maps against the Hugging Face reference
  shows they match closely — moss fox roughness 0.765 / metallic 0.412 against the
  reference's 0.784 / 0.384, Flicker 0.396 / 0.000 against 0.404 / 0.004 — so TRELLIS was
  producing exactly what the reference implementation ships and we were deleting it on
  export. Judged backface-culled on Flicker: eye reflections return and the body gains
  surface variation. `matte` remains available.
- `restore_pbr_material.py --roughness-scale` multiplies the roughness map for subjects that
  still read duller than their source art.

### Fixed
- **`hunyuan-mlx-xiong`'s remesh step crashed on any mesh over the 300k-face decimation
  target** (`scripts/patch_hunyuan_xiong_shape_deps.py`). `run_remesh()`'s
  `import fast_simplification` had never actually succeeded — the package isn't in vendor's
  own `pyproject.toml` (upstream never decimates) and nothing installed it into
  `vendor/hunyuan-mlx-paint/python/shape/.venv`, the venv the wrapper is invoked with. Went
  unnoticed because no prior run had crossed the threshold. Re-apply after every bootstrap;
  `vendor/` is git-ignored.
- **Clean TRELLIS.2 port now produces GLBs end-to-end on Apple Silicon.** The decode→GLB
  bake was blocked by cumesh Metal simplify crashing on ~20M-face meshes. The clean-port
  wrapper (`vendor/upstream-audit-worktree/scripts/trellis_space_generate.py`) now CPU
  pre-caps the decoded mesh with `fast_simplification` — in a subprocess (the C extension
  crashes in any process that imported o_voxel's Metal/OpenCV deps), with verify-and-retry
  (its output is nondeterministically corrupt above ~20M input faces) and a post-filter for
  the residual corrupt indices that segfaulted mtlbvh's BVH build — hands `to_glb` CPU
  tensors, frees the 4B pipeline before the bake, and caches the decoded mesh so
  `--from-decode` re-bakes without the model or a re-decode. First assets: Lucian,
  controller, Flicker (Flicker geometrically matches the HF demo control). See
  `docs/MPS-BAKE-FIXES-2026-08-15.md`.
- **`viewer/serve.py` imports `generate_api` robustly.** The sibling import only resolved
  when run as a script; importlib-loaded by the test suite it broke collection.
- **The 200,000-face cap that was destroying 94% of every decode**
  (`scripts/patch_trellis_face_cap.py`). The Mac port pre-simplified the decoded mesh —
  ~3.2 million triangles — down to 200k with a crude decimator *before* o_voxel's
  postprocess, so hole filling, non-manifold repair, simplification, UV unwrapping and the
  texture bake all ran on wreckage. This was the cause of the crazed, cracked surfaces. It
  also made `bake_target_faces` **inert above 200k**: 300,000 and 3,000,000 both produced
  ~197k faces. Lifting it gives 290,662 faces, no crash, and no crazing. Re-apply after
  every bootstrap; `vendor/` is git-ignored.
- **Meshes shipped inside-out** (`scripts/fix_winding.py`, wired into the TRELLIS backend
  via `TrellisOptions.fix_winding`). Generated assets had inconsistent face winding and
  frequently negative signed volume (-0.02369 on Flicker). glTF materials are double-sided
  by default so previews looked fine, but backface-culled — as every game engine renders —
  the asset was hollow. This also means previously reported "see-through hole" and tear
  percentages were substantially counting flipped faces, not missing geometry.

### Changed
- **`docs/self-inflicted-damage.md` is the new entry point** for mesh-quality work. It
  documents both defects above, how the official TRELLIS.2 HuggingFace demo exposed them as
  a control group, and which earlier conclusions are withdrawn — notably "painted markings
  become geometry" (the demo carves no grooves from the same artwork) and "do not raise
  `bake_target_faces`". `docs/baseline.md` carries a banner: its method stands, its numbers
  were measured on damaged meshes.

### Added
- **A source-vs-render comparison** (`scripts/compare_to_source.py`). Renders an asset from
  a camera matched to its source image and lays out source / textured / culled grey /
  silhouette overlay. Every other metric here measures the mesh against itself and so
  cannot see a dead texture or a thin marking. Angles are fixed per subject: Flicker 130,
  Snag 95, fox 210. See `docs/baseline.md`.
- **`soften_markings.py --protect`** — a mask of regions to leave alone. Softening treats
  every dark region as flat paint, which is wrong for darkness that is *shading of real
  geometry*: lightening Flicker's ear hollows made the generator build a membrane that
  tore. With the ears protected, see-through holes fall from 2.67% to 1.07% of body area
  across eight angles, with no angle worse than baseline.
- **Marking projection** (`scripts/project_markings.py`). Paints the source's markings back
  onto a generated texture after they have been softened out of the conditioning image.
  Samples per texel from interpolated projected coordinates, derives the mask by comparing
  the two conditioning images, and transfers the marking as a ratio so the artwork's own
  lighting is not baked in.
- **Re-unwrap and retopology bakes** (`scripts/blender_reunwrap_bake.py`,
  `scripts/blender_retopo_bake.py`). Both work; both are negative results, kept so the
  measurements are not repeated.

### Changed
- **The tear metric is a diagnostic, not a gate.** It cannot see a dead texture, a missing
  sheen or a thin marking, and Flicker's score halved while the mesh visibly got worse.
  Judge with the four-panel comparison instead. `docs/finishing.md` carries a banner.
- **`docs/baseline.md` is the current state of Flicker, Snag and the fox**, all measured the
  same way on 2026-08-12, and supersedes older per-experiment notes where they disagree.

### Fixed
- **The Snag's flat eye was self-inflicted.** `material_mode: matte` strips metalness
  entirely, so a wet eyeball has no material to sit on; grading cannot restore it. Restore
  gloss with the existing eye mask first, then grade.
- **Most of the Snag's apparent tearing is flipped faces**, not missing geometry —
  Recalculate Outside removes nearly all of it.

### Added
- **A tear metric that gates post-processing** (`scripts/ribbon_metric.py`). The share of
  faces touching an open edge: 0% is closed, 1-3% is a surface with tears, and the
  thorn-knot Snag measures **40.9%** — a mesh of ribbons two or three triangles wide, which
  no repair can fix. Measured across the library to set the gate empirically: Flicker 3.1%
  (the asset judged best by eye), moss fox 14.7%, Snag 40.9%. **Necessary but not
  sufficient** — both SF3D assets score a perfect 0.0% and are unusable, so it may reject
  an asset but never accept one.
- **A finishing layer for generated assets** (`scripts/surface_detail.py`,
  `scripts/blender_bake_ao.py`, `scripts/feature_mask.py`). Generated assets arrive with no
  surface at all: TRELLIS emits one flat roughness for the whole subject. This derives a
  normal and roughness map from the albedo, bakes contact-scale ambient occlusion from the
  geometry, and can mask a single feature — an eye — to make it glossy. See
  `docs/finishing.md`.
- **Feature masking from a render** — locate a feature in a rendered image, raycast back
  onto the mesh, and rasterise the hit faces' UVs into a mask. Colour cannot do this: after
  grading, a hue threshold for the Snag's eye shatters into 155 fragments.
- `scripts/visibility_cull.py` — deletes faces never observed from outside. Works as
  specified and does **not** fix the shattering, for a reason worth keeping: anything
  visible in a render is by definition seen by the cull.
- `scripts/soften_markings.py` — reduces the contrast of flat painted markings in a
  conditioning image, protecting genuinely dark features such as eyes.
- `scripts/lift_lightness.py` — brightens an albedo without shifting hue or saturation.
  Prefer fixing the lighting; this is the second choice.
- `docs/finishing.md`, plus a "How to use this repo" section in the README covering all
  seven pipeline steps and a proposed schema-v2 `finishing` manifest block.
- `docs/second-opinion-snag-mesh.md` and `docs/handoff-to-worklings-coder.md` — two
  independent reviews of the shattered mesh and the evidence exchanged with them.

### Fixed
- The visibility cull no longer destroys the material. It had replaced the mesh's materials
  with the face-ID shader and exported without restoring them, shipping correct UVs and no
  albedo.
- `lift_lightness` scales linear RGB rather than LAB's L channel. The first version claimed
  to preserve hue and saturation while doing the opposite — holding a/b fixed while raising
  L desaturates, measured at 13% loss. A test caught it.

### Changed
- **The recipe is per-subject and human-judged.** Bark wants matte with strong derived
  relief; glazed ceramic wants gloss and *no* relief, because an albedo-derived normal map
  turns painted markings into dents. Ambient occlusion is the only step that transferred
  between subjects unchanged — it is measured from geometry, while normal and roughness are
  inferred from paint.
- **The albedo transform is not constant across subjects**, so there is no single global
  inverse. The Snag's highlights are crushed; Flicker's shadows are. Grade strength is
  chosen per subject off a rendered lineup.


### Fixed
- Documented that the see-through holes on detailed subjects are **zero-thickness
  sheets, not tears**, and that a Blender Solidify pass closes every one of them:
  pangolin 97.82 → 0.00, moss fox 126.58 → 0.00, monolith 44.78 → 0.00 (hole perimeter
  relative to the mesh diagonal). Costs roughly 4x the faces. This supersedes the
  art-direction rule recorded earlier the same day, which said detailed surfaces should
  be avoided; they need thickening, not avoiding. See `docs/open-questions.md` §1d.

### Added
- Provenance now records `software.pipeline_revision` — this repository's commit and
  whether the working tree was dirty — alongside the existing `backend_revision`. The
  patches that change TRELLIS's behaviour live in this repo, so the backend SHA alone
  never identified the code that produced an asset. Two runs with identical recorded
  parameters could behave differently with nothing in the sidecar to show it: the
  clockwork pangolin generated 2026-08-02 declares `bake_target_faces: 200000`, but the
  commit that made that value take effect on Metal landed five days later.
- Repository guide (`CLAUDE.md`) with layout, commit conventions, and changelog rules.
- `docs/` folder with an index and an architecture overview.
- This changelog.
- TRELLIS material normalization: exported GLBs are rewritten to render as an
  opaque, matte surface (`alphaMode` → `OPAQUE`, `metallicFactor` → 0, the
  metallic-roughness texture dropped), fixing the transparent/mirror-shard look
  while leaving geometry and the baked albedo untouched. On by default; opt out
  with `--trellis-raw-material` (or `"normalize_material": false` in a manifest).
  Recorded in provenance as `material_normalized`.
- TRELLIS material mode (`--trellis-material-mode {matte,pbr}`, or `"material_mode"`
  in a manifest). Both modes force `alphaMode` to `OPAQUE`; `matte` (default) also
  drops metalness for organic subjects, while `pbr` keeps the baked
  metallic-roughness so genuinely metallic subjects (brass, chrome) keep their
  sheen. Recorded in provenance as `material_mode`.
- Blender preview script `--env {dark,studio}` option. `dark` (default) is the
  near-black world that flatters matte assets; `studio` lifts the world and enables
  ray-traced reflections so metallic (`pbr`) assets preview with real sheen.

- `scripts/colour_match_albedo.py`, which grades a generated GLB's baked albedo
  toward the colour of its source concept art. TRELLIS renders the moss fox a cool
  grass green where the concept is a warm yellow-olive (the source leads red over
  green by +17, the bake by -20). The correction runs in CIE LAB and touches only
  the a/b chroma channels, leaving lightness alone, so hue moves without flattening
  the cream-versus-green structure — the concept art is lit and the albedo is not,
  so their lightness legitimately differs. `--strength` scales the correction.

- `scripts/remove_loose_parts.py`, which drops disconnected junk from a generated
  mesh while preserving UVs and the baked texture. On the hero fox it removes 688
  components totalling 5,604 faces, taking connected components from 226 to 3.
- `scripts/classify_thickness.py`, which measures local thickness by ray casting.
  Recorded as a **failed** approach to deriving solid-vs-foliage labels without a
  painted mask: on the moss fox the tail measures thicker than the legs, so no
  threshold separates them. Kept for the negative result.
- `scripts/blender_render_asset.py --culled` and `--recalc-normals`. `--culled`
  renders plain grey with backface culling — what SceneKit and RealityKit actually
  show, where a textured `doubleSided` render hides holes entirely.
- Brute-force UV packing, on by default. `scripts/patch_ovoxel_pack_options.py`
  teaches `o_voxel.postprocess.to_glb` to forward `xatlas_pack_charts_kwargs` (which
  `cumesh`'s `uv_unwrap` already accepted), and `scripts/patch_trellis_quality.py`
  adds `--uv-brute-force-packing` / `--no-uv-brute-force-packing`. Measured on the
  hero fox through the real Metal path, atlas coverage goes 52.90% → 58.76% for one
  extra second on 101k faces — no geometry change, no regeneration. The generator
  inspects `to_glb`'s signature first, so an unpatched or reinstalled `o_voxel`
  warns and packs the old way rather than failing at bake time.

### Fixed
- **Hole filling no longer destroys the texture.** `scripts/fill_holes.py` welded by
  position and exported the welded mesh, collapsing the vertices glTF splits at every
  UV seam, so its output had no UVs and no material. It now welds only to locate
  boundaries and appends patches against the original vertex indices, leaving existing
  geometry and the baked texture untouched. Its own boundary-edge report is also fixed;
  counting on raw indices measured UV islands, not geometry.
- `bake_target_faces` is now honoured on the Metal bake path. The patch that
  introduced the option only rewrote the CPU fallback's budget line, so every
  Metal-accelerated run (that is, every run on Apple Silicon) silently pinned the
  mesh at a hardcoded 200,000 faces and ignored the manifest. The 200,000 remains
  as a ceiling — it guards against an `mtlbvh` crash on large meshes — so only
  lower requests are honoured.
- Blender preview script (`scripts/blender_render_asset.py`) no longer double-rotates
  imported glTF assets (the importer already converts Y-up to Z-up), which had laid
  meshes face-down, and now clears the default startup Cube/Light/Camera so they
  cannot occlude the asset or hijack the active camera.
- Blender preview script now starts each render from a clean slate, removing every
  object and collection left in a long-lived session (by an earlier render or other
  tooling, regardless of naming) so nothing interpenetrates or occludes the new asset.

## [0.1.0] - 2026-08-02

### Added
- CLI (`pipeline.py`) with three backends: SF3D (`--fast`), Hunyuan3D via ComfyUI
  (`--quality`), and TRELLIS.2 (`--trellis`).
- Manifest-driven runs (schema v1) with pre-generation license policy validation.
- Provenance sidecars recording input/output hashes, license classification,
  component licenses, package versions, and backend revision.
- License-class output foldering and the TRELLIS BRIA-disable guardrail.
- Bootstrap and patch scripts for the vendored backends; Blender render helper.
- pytest coverage for provenance and the ComfyUI client.
