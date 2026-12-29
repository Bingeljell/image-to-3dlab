"""The studio's pure browser modules, run under Node against the shipped files."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node is required to execute browser ES modules")


def _run(module: str, body: str):
    url = (REPO / "viewer" / "studio" / module).as_uri()
    program = f"import * as m from {json.dumps(url)};\n{body}"
    result = subprocess.run([NODE, "--input-type=module", "--eval", program],
                            check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(result.stdout)


KNIGHT = {"name": "rune knight", "kind": "character", "stage": "animated",
          "picture": "images/k/k.png", "model": "a/k.glb", "finished": "finish/k/k_40k.glb",
          "rigged": "animate/k/k_rigged.glb", "clips": [{"name": "dance"}, {"name": "run"}], "props": []}
FOX = {"name": "fox", "kind": "picture", "stage": "picture", "picture": "images/f/f.png",
       "model": None, "finished": None, "rigged": None, "clips": [], "props": []}
SHEET = {"name": "tavern", "kind": "prop set", "stage": "finished", "picture": None, "model": "a/s.glb",
         "finished": None, "rigged": None, "clips": [], "props": [{"name": "barrel", "file": "props/s/barrel_LOD0.glb"}]}


@needs_node
def test_progress_and_next_step_per_kind():
    out = _run("library.js", f"""
      const a = {json.dumps([KNIGHT, FOX, SHEET])};
      console.log(JSON.stringify(a.map(x => [m.doneCount(x), m.stepCount(x), m.nextStep(x)?.id ?? null])));""")
    assert out == [[5, 5, None], [1, 5, "model"], [3, 3, None]]


@needs_node
def test_status_lines_read_like_sentences():
    out = _run("library.js", f"""
      console.log(JSON.stringify({json.dumps([KNIGHT, FOX, SHEET])}.map(m.statusText)));""")
    assert out == ["Animated · 2 moves", "Picture", "1 prop, game-ready"]


@needs_node
def test_filters_and_what_the_viewer_shows():
    out = _run("library.js", f"""
      const a = {json.dumps([KNIGHT, FOX, SHEET])};
      console.log(JSON.stringify({{
        props: m.filterAssets(a, 'props').map(x => x.name),
        characters: m.filterAssets(a, 'characters').map(x => x.name),
        show: a.map(m.displayModel),
        url: m.servedUrl('/output/', 'images/a b/c#d.png'),
      }}));""")
    assert out["props"] == ["tavern"]
    assert out["characters"] == ["rune knight", "fox"]
    assert out["show"] == ["animate/k/k_rigged.glb", None, "props/s/barrel_LOD0.glb"]
    assert out["url"] == "/output/images/a%20b/c%23d.png"


@needs_node
def test_single_props_show_under_props_and_not_under_characters():
    barrel = {"name": "barrel", "kind": "prop", "stage": "finished", "props": []}
    out = _run("library.js", f"""
      const a = {json.dumps([KNIGHT, FOX, SHEET, barrel])};
      console.log(JSON.stringify({{
        props: m.filterAssets(a, 'props').map(x => x.name),
        characters: m.filterAssets(a, 'characters').map(x => x.name),
      }}));""")
    assert out["props"] == ["tavern", "barrel"]
    assert out["characters"] == ["rune knight", "fox"]


@needs_node
def test_a_steps_time_reads_in_plain_minutes_and_seconds():
    out = _run("library.js", """console.log(JSON.stringify(
      [7, 42.4, 60, 252, 3599, 3780, null, -1].map(m.duration)));""")
    assert out == ["7s", "42s", "1m 0s", "4m 12s", "59m 59s", "1h 3m", "", ""]


@needs_node
def test_axis_map_from_the_front_puts_x_right_y_up_z_nearest():
    out = _run("gizmo.js", """
      const p = m.projectAxes([0, 0, 1]);
      const by = Object.fromEntries(p.map(a => [a.key, [Math.round(a.x * 100) / 100, Math.round(a.y * 100) / 100, Math.round(a.depth * 100) / 100]]));
      console.log(JSON.stringify({ by, nearest: p[p.length - 1].key, farthest: p[0].key }));""")
    assert out["by"]["+x"] == [1, 0, 0]
    assert out["by"]["+y"] == [0, -1, 0]          # screen y grows downward
    assert out["by"]["+z"] == [0, 0, 1]
    assert out["nearest"] == "+z" and out["farthest"] == "-z"


@needs_node
def test_axis_map_looking_straight_down_does_not_break():
    out = _run("gizmo.js", """
      const p = m.projectAxes([0, 1, 0]);
      console.log(JSON.stringify(p.every(a => Number.isFinite(a.x) && Number.isFinite(a.y))));""")
    assert out is True


@needs_node
def test_best_ready_engine_comes_first_and_missing_weights_drop_out():
    catalog = {"backends": [
        {"id": "trellis", "kind": "3d", "rank": 3, "state": "ready", "build_present": True, "weights": [{"present": True}], "license": {"name": "MIT"}},
        {"id": "pixal3d", "kind": "3d", "rank": 1, "state": "ready", "build_present": True, "weights": [{"present": True}], "license": {"name": "MIT"}},
        {"id": "sf3d", "kind": "3d", "rank": 5, "state": "partial", "build_present": True, "weights": [{"present": False}]},
        {"id": "hunyuan-cuda", "kind": "3d", "rank": 2, "state": "unsupported", "supported_here": False},
        {"id": "autorig", "kind": "tool", "rank": 0},
    ]}
    out = _run("jobs.js", f"console.log(JSON.stringify(m.readyEngines({json.dumps(catalog)}).map(e => e.id)));")
    assert out == ["pixal3d", "trellis"]


@needs_node
def test_engine_picker_agrees_with_setup_about_ready():
    # A user's Setup page showed TRELLIS.2 "ready", yet the Create picker hid it: Setup
    # trusts the server's state, which counts TRELLIS ready once built (its weights fetch
    # on first run, and TinyCLIP/BiRefNet are optional on a Mac). The picker must agree.
    catalog = {"backends": [
        {"id": "pixal3d", "kind": "3d", "rank": 1, "state": "ready", "build_present": True, "weights": [{"present": True}]},
        {"id": "trellis", "kind": "3d", "rank": 3, "state": "ready", "build_present": True,
         "weights": [{"present": True}, {"present": False}, {"present": False}]},
        {"id": "hunyuan_xiong", "kind": "3d", "rank": 2, "state": "missing", "build_present": False, "weights": [{"present": False}]},
    ]}
    out = _run("jobs.js", f"console.log(JSON.stringify(m.readyEngines({json.dumps(catalog)}).map(e => e.id)));")
    assert out == ["pixal3d", "trellis"]


@needs_node
def test_errors_are_put_in_plain_words():
    out = _run("jobs.js", """console.log(JSON.stringify([
      m.plainError('Blender: Error: Not enough memory for 4096 x 4096 bake'),
      m.plainError('Pixal3D (C++/GGML) is not installed/ready'),
      m.plainError('a generation is running; wait for it to finish'),
      m.plainError('could not map skeleton to SOMA'),
      m.plainError(''),
    ]));""")
    assert out[0].startswith("This Mac ran out of memory")
    assert out[1].startswith("This engine is not installed")
    assert out[2].startswith("Another job is running")
    assert out[3].startswith("This doesn't look like a humanoid")
    assert out[4].startswith("The step stopped without saying why")


@needs_node
def test_install_help_for_blender_is_shown_as_it_is():
    """2026-10-19, the first site report: a Mac with no Blender was told Blender had crashed."""
    message = "Finish needs Blender 4.2 or newer, and none was found. Install Blender from blender.org."
    out = _run("jobs.js", f"console.log(JSON.stringify(m.plainError({json.dumps(message)})));")
    assert out == message


@needs_node
def test_what_a_plan_still_needs_is_shown_as_it_is():
    """The list can name Blender and an engine that is not set up; either word alone was reworded
    as a crash or as one missing engine, and the list was lost."""
    import activity_api

    message = (f"{activity_api.PLAN_NEEDS} a picture engine (for Picture); Blender 4.2 or newer (for Finish); "
               "the auto-rig (for Rig and Animate). Each is on the Setup & Status page.")
    out = _run("jobs.js", f"console.log(JSON.stringify(m.plainError({json.dumps(message)})));")
    assert out == message


@needs_node
def test_following_a_job_reports_progress_and_ends_on_a_terminal_status():
    out = _run("jobs.js", """
      const replies = [
        { status: 'running', last_event: { phase: 'bake', pct: 40, message: 'Baking' }, log_tail: 'a' },
        { status: 'running', last_event: { phase: 'bake', pct: 80, message: 'Baking' }, log_tail: 'ab' },
        { status: 'done', last_event: { phase: 'done', result_url: '/x.glb' }, log_tail: 'abc' },
      ];
      let i = 0;
      const fetchImpl = async () => ({ json: async () => replies[Math.min(i++, replies.length - 1)] });
      const seen = [];
      const job = m.followJob('/api/finish/1/status', { interval: 1, fetchImpl, onUpdate: (u) => seen.push([u.status, u.percent]) });
      const final = await job.done;
      console.log(JSON.stringify({ seen, final: final.status, url: final.last_event.result_url }));""")
    assert out["seen"] == [["running", 40], ["running", 80], ["done", None]]
    assert out["final"] == "done" and out["url"] == "/x.glb"


@needs_node
def test_a_job_with_no_news_for_three_minutes_is_flagged_as_stalled():
    out = _run("jobs.js", """
      let clock = 0;
      const replies = [{ status: 'running', last_event: { phase: 'shape' } }, { status: 'running', last_event: { phase: 'shape' } }, { status: 'done', last_event: {} }];
      let i = 0;
      const fetchImpl = async () => { clock += 200000; return { json: async () => replies[Math.min(i++, 2)] }; };
      const stalls = [];
      await m.followJob('/s', { interval: 1, fetchImpl, now: () => clock, onUpdate: (u) => stalls.push(u.stalled) }).done;
      console.log(JSON.stringify(stalls));""")
    assert out == [False, True, False]


@needs_node
def test_library_search_hides_and_pages():
    assets = [{"name": f"knight {i}", "kind": "character", "hidden": i % 10 == 0} for i in range(45)]
    assets.append({"name": "tavern barrel", "kind": "prop set", "hidden": False})
    out = _run("library.js", f"""
      const a = {json.dumps(assets)};
      const v = (o) => {{ const r = m.visibleAssets(a, o); return [r.rows.length, r.more, r.hiddenCount]; }};
      console.log(JSON.stringify({{
        first: v({{}}),
        withHidden: v({{ showHidden: true }}),
        search: v({{ query: 'BARREL' }}),
        twoWords: v({{ query: 'knight 4' }}),
        props: v({{ filter: 'props' }}),
      }}));""")
    assert out["first"] == [30, 11, 5]        # 46 assets, 5 hidden: 41 shown in pages of 30
    assert out["withHidden"] == [30, 16, 5]
    assert out["search"] == [1, 0, 0]
    assert out["twoWords"] == [8, 0, 1]       # "4" anywhere: 4, 14, 24, 34, 40-44 (9); 40 is hidden
    assert out["props"] == [1, 0, 0]


@needs_node
def test_the_studio_opens_on_create_unless_a_run_is_going():
    out = _run("library.js", """
      console.log(JSON.stringify([m.openingView(null), m.openingView({ id: 'r1' }), m.openingView(undefined)]));""")
    assert out == ["create", "running", "create"]


@needs_node
def test_only_a_glb_opens_in_the_viewer():
    out = _run("library.js", """
      console.log(JSON.stringify(['cart.glb', 'KNIGHT.GLB', 'scene.gltf', 'boy.png', 'glb', ''].map(m.isModelFile)));""")
    assert out == [True, True, False, False, False, False]


@needs_node
def test_a_cancelled_run_reads_as_cancelled_not_as_a_failure():
    out = _run("create.js", """
      const a = { steps: ['picture', 'model'], status: 'running', current: 'picture', done: [], made: {}, percent: 10, message: 'Drawing', full_log: 'x', stalled: false };
      console.log(JSON.stringify(m.chainEvents(a, { ...a, status: 'cancelled' })));""")
    assert out == [["cancel", "picture"]]


@needs_node
def test_a_cancelled_step_shows_no_log_and_a_failed_one_keeps_it():
    out = _run("jobs.js", """
      console.log(JSON.stringify([m.jobEnd({ status: 'cancelled', log_tail: 'noise' }), m.jobEnd({ status: 'error', last_event: { message: 'Killed' }, log_tail: 'a\\nb' })]));""")
    cancelled, failed = out
    assert cancelled == {"cancelled": True, "why": "Cancelled. Everything finished before this step is kept.", "log": ""}
    assert failed["cancelled"] is False and failed["log"] == "a\nb" and failed["why"]


@needs_node
def test_a_live_log_stays_where_the_reader_left_it():
    out = _run("jobs.js", """
      const bottom = { scrollTop: 300, clientHeight: 100, scrollHeight: 400 };
      const reading = { scrollTop: 10, clientHeight: 100, scrollHeight: 400 };
      console.log(JSON.stringify([
        m.logScroll(null, 400),
        m.logScroll(bottom, 500),
        m.logScroll(reading, 500),
      ]));""")
    assert out == [400, 500, 10]


@needs_node
def test_a_setup_card_header_shows_one_size():
    out = _run("setup.js", """
      const here = { human_expected: '8.6 GB', human_present: '9.4 GB', bytes_present: 1 };
      const missing = { human_expected: '8.6 GB', human_present: '0 B', bytes_present: 0 };
      const partial = { human_expected: '8.6 GB', human_present: '4.0 GB', bytes_present: 1 };
      console.log(JSON.stringify([
        m.cardSize(here),
        m.cardSize(missing),
        m.cardSize(partial),
        m.cardSize(here, { readOnly: true }),
      ]));""")
    assert out == ["9.4 GB", "8.6 GB", "4.0 GB", "8.6 GB"]


@needs_node
def test_a_shared_repo_names_each_file_on_the_setup_card():
    out = _run("setup.js", """
      console.log(JSON.stringify([
        m.weightRow({ label: 'Qwen3-VL vision projector (Q8_0)', source: 'Qwen/Qwen3-VL-8B-Instruct-GGUF',
          source_url: 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF', human_expected: '717.4 MB', present: false }),
        m.weightRow({ label: 'Qwen3-VL-8B text encoder (Q4_K_M)', source: 'Qwen/Qwen3-VL-8B-Instruct-GGUF',
          source_url: 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF', human_expected: '5.0 GB',
          present: true, human_present: '4.7 GB' }),
      ]));""")
    assert "Qwen3-VL vision projector (Q8_0)" in out[0]
    assert "Qwen3-VL-8B text encoder (Q4_K_M)" in out[1]
    assert "717.4 MB" in out[0] and "on disk" not in out[0]
    assert "4.7 GB" in out[1] and "5.0 GB" not in out[1] and "on disk" not in out[1]
    assert out[0] != out[1]


@needs_node
def test_the_hunyuan_recipes_path_is_a_link_on_the_setup_card():
    out = _run("setup.js", """
      console.log(JSON.stringify(m.linkRepoPaths(
        'See docs/hunyuan-mlx-recipes.md. Other text stays.')));""")
    assert out == (
        'See <a href="/docs/hunyuan-mlx-recipes.md" target="_blank" rel="noopener">'
        'docs/hunyuan-mlx-recipes.md</a>. Other text stays.'
    )


@needs_node
def test_unsupported_machine_summary_does_not_claim_it_has_its_own_tab():
    out = _run("setup.js", """
      const platforms = [
        { id: 'apple-silicon', label: 'Mac (Apple Silicon)' },
        { id: 'nvidia', label: 'NVIDIA (Windows / Linux)' },
        { id: 'amd', label: 'AMD (ROCm, Linux)' },
      ];
      const supported = [
        'an AMD GPU with ROCm on Linux',
        'an Apple Silicon Mac',
        'an NVIDIA GPU',
      ];
      const unsupported = {
        host: { id: 'other', label: 'Windows (AMD64)', any_backend_runs_here: false, supported },
        platforms,
        backends: [],
        views: { amd: [] },
      };
      const mac = {
        host: { id: 'apple-silicon', label: 'Apple Silicon Mac', any_backend_runs_here: true, supported },
        platforms,
        backends: [],
        views: { amd: [] },
      };
      console.log(JSON.stringify([
        m.summarise(unsupported, 'amd'),
        m.summarise(mac, 'amd'),
      ]));""")
    assert "This machine is Windows (AMD64)." in out[0]
    assert "an AMD GPU with ROCm on Linux, an Apple Silicon Mac or an NVIDIA GPU" in out[0]
    assert "nothing to install yet" in out[0]
    assert "Its own tab has the Set up buttons" not in out[0]
    assert "Showing what runs on AMD (ROCm, Linux)." in out[1]
    assert "Its own tab has the Set up buttons." in out[1]


@needs_node
def test_a_progress_card_stays_inside_the_viewer_when_moved_or_resized():
    out = _run("jobs.js", """
      const bounds = { w: 800, h: 600 };
      const box = { x: 100, y: 80, w: 400, h: 300 };
      console.log(JSON.stringify([
        m.moveBox(box, 50, -20, bounds),
        m.moveBox(box, -500, 900, bounds),
        m.resizeBox(box, -300, -200, bounds),
        m.resizeBox({ x: 700, y: 500, w: 400, h: 300 }, 50, 50, bounds),
      ]));""")
    assert out == [
        {"x": 150, "y": 60, "w": 400, "h": 300},
        {"x": 0, "y": 300, "w": 400, "h": 300},
        {"x": 100, "y": 80, "w": 280, "h": 220},
        {"x": 350, "y": 250, "w": 450, "h": 350},
    ]


@needs_node
def test_the_log_drops_the_picture_models_tokenizer_chatter():
    log = "\n".join([
        "<|im_start|>user",
        '" to 17 tokens ["<|im_start|>", "system", "\u010a", "Com", "preh", "end",',
        '"\u0120and", "\u0120analyze", "\u0120the", "\u0120provided", "\u0120prompt", ".", "',
        "<|im_end|>\", \"\u010a\", ]",
        "denoising step 2/10",
    ])
    out = _run("jobs.js", f"console.log(JSON.stringify(m.readableLog({json.dumps(log)}, 4)));")
    assert out == "denoising step 2/10"


@needs_node
def test_every_3d_try_gets_a_fresh_seed():
    out = _run("create.js", """
      const form = m.planForm({ steps: ['model'], description: 'x', modelSeed: m.freshSeed(() => 0.5) });
      console.log(JSON.stringify([m.freshSeed(() => 0.5), form.get('model_seed'), m.planForm({ steps: ['model'] }).get('model_seed')]));""")
    assert out == [1073741823, "1073741823", None]


@needs_node
def test_one_prop_and_nine_props_are_told_apart_by_name():
    out = _run("plan.js", "console.log(JSON.stringify([m.WANTS.prop.label, m.WANTS.set.label]));")
    assert out == ["One prop", "Nine props"]


@needs_node
def test_a_sheet_is_put_away_so_the_viewer_under_it_can_be_seen():
    """Create, Activity, How to use and About are opaque sheets over the viewer. Anything that
    shows a model has to take one away first, or the click loads the model behind it and looks
    like nothing happened (2026-10-09)."""
    out = _run("pages.js", """
      // a stage with sheets in it, in document order, like the real one
      const stage = { sheets: [] };
      stage.querySelector = (selector) => (selector === '.sheet' ? stage.sheets[0] ?? null : null);
      const open = (name) => stage.sheets.push({
        className: 'sheet', name,
        remove() { stage.sheets.splice(stage.sheets.indexOf(this), 1); },
      });
      const names = () => JSON.stringify(stage.sheets.map((s) => s.name));
      open('create');
      m.closeSheet(stage);
      const afterCreate = names();
      open('activity');
      m.closeSheet(stage);
      m.closeSheet(stage);                            // closing nothing is not an error
      console.log(JSON.stringify({ afterCreate, afterActivity: names(), bare: names() }));""")
    assert out["afterCreate"] == "[]"
    assert out["afterActivity"] == out["bare"] == "[]"


def test_everything_the_studio_shows_in_the_viewer_puts_a_sheet_away_first():
    """Both routes into the viewer -- picking a Library asset, and watching a run -- have to
    clear the sheet. Opening a GLB already did; the other two did not."""
    app = (REPO / "viewer" / "studio" / "app.js").read_text(encoding="utf-8")

    def body(name: str) -> str:
        start = app.index(f"function {name}(")
        return app[start:app.index("\n}", start)]

    for name in ("show", "showMaking", "openCreateSheet", "openFile"):
        assert "closeSheet(" in body(name), name
    pages_import = next(line for line in app.splitlines() if line.startswith("import") and "'./pages.js'" in line)
    assert "closeSheet" in pages_import, "closeSheet is not imported from pages.js"


@needs_node
def test_the_how_to_page_covers_every_button_in_the_top_bar():
    html = (REPO / "viewer" / "studio.html").read_text(encoding="utf-8")
    import re
    bar = html.split('<header class="bar">')[1].split("</header>")[0]
    labels = [re.sub(r"<[^>]+>", "", m).strip() for m in re.findall(r'class="ghost[^"]*"[^>]*>([^<]+)<', bar)]
    out = _run("pages.js", "console.log(JSON.stringify(m.GUIDE.map(([title, text]) => title + ' ' + text).join(' ')));")
    assert labels and all(label in out for label in labels if label != "How to use"), labels
    for must in ("+ Create", "Steps", "Download GLB", "Cancel", "close the tab"):
        assert must in out, must


@needs_node
def test_addons_page_escapes_html_and_builds_author_line():
    out = _run("addons_page.js", """
      const addon = {
        tier: "verified",
        author: { name: "A & B <script>", url: "https://example.test" },
        links: { repo: "https://repo.test", site: "https://site.test" }
      };
      console.log(JSON.stringify([m.escapeHtml('<b>'), m.authorLine(addon), m.tierBadge(addon), m.ratingLine(addon)]));
    """)
    assert out[0] == "&lt;b&gt;"
    assert "A &amp; B &lt;script&gt;" in out[1]
    assert "https://repo.test" in out[1]
    assert "https://site.test" in out[1]
    assert "Verified" in out[2]
    assert out[3] == ""


@needs_node
def test_addons_page_links_cannot_carry_script_or_break_out_of_the_link():
    # The author and source links come from the add-on list, which other people write.
    out = _run("addons_page.js", """
      console.log(JSON.stringify([
        m.authorLine({ author: { name: "a", url: 'https://x.test/" onfocus="alert(1)' } }),
        m.authorLine({ author: { name: "a", url: "javascript:alert(1)" },
                       links: { repo: "javascript:alert(1)", site: "http://plain.test" } }),
      ]));
    """)
    assert out[0] == 'by <a href="https://x.test/&quot; onfocus=&quot;alert(1)" target="_blank" rel="noopener">a</a>'
    assert out[1] == "by a"


@needs_node
def test_addons_page_shows_rating_and_the_three_labels():
    out = _run("addons_page.js", """
      console.log(JSON.stringify([
        m.ratingLine({ rating: 4.5, ratings_count: 12 }),
        m.tierBadge({ tier: "listed" }),
        m.tierBadge({ tier: "unknown" }),
        m.tierBadge({ no_longer_listed: true }),
      ]));
    """)
    assert "4.5" in out[0] and "(12)" in out[0]
    assert "Listed" in out[1] and "No longer" not in out[1]
    assert "Unknown" in out[2]
    assert "No longer listed" in out[3]


@needs_node
def test_addons_page_says_not_run_checked_only_for_a_listed_add_on_we_did_not_run():
    out = _run("addons_page.js", """
      console.log(JSON.stringify([
        m.tierBadge({ tier: "listed", run_checked: false }),
        m.tierBadge({ tier: "listed", run_checked: true }),
        m.tierBadge({ tier: "listed" }),
        m.tierBadge({ tier: "verified", run_checked: false }),
      ]));
    """)
    assert "Not run-checked" in out[0]
    assert "Not run-checked" not in out[1] and "Not run-checked" not in out[2] and "Not run-checked" not in out[3]


@needs_node
def test_addons_page_names_the_tools_a_partial_test_run_left_out():
    out = _run("addons_page.js", """
      console.log(JSON.stringify([
        m.tierBadge({ tier: "listed", run_checked: true, run_skipped: ["fit", "la<b>el"] }),
        m.tierBadge({ tier: "listed", run_checked: true, run_skipped: [] }),
      ]));
    """)
    assert "Partly run-checked" in out[0] and "fit, label" in out[0] and "<b>" not in out[0]
    assert "run-checked" not in out[1]


@needs_node
def test_addons_page_badge_says_cloud_or_on_this_machine():
    out = _run("addons_page.js", """
      console.log(JSON.stringify([m.runsBadge({ runs: "cloud" }), m.runsBadge({ runs: "local" }), m.runsBadge({})]));
    """)
    assert "Cloud" in out[0]
    assert "On this machine" in out[1]
    assert "On this machine" in out[2]


@needs_node
def test_addons_page_shows_a_picture_only_for_a_plain_https_link():
    out = _run("addons_page.js", """
      console.log(JSON.stringify([
        m.pictureHtml({ name: "A & B", picture: "https://example.test/a.jpg" }),
        m.pictureHtml({ name: "X", picture: "javascript:alert(1)" }),
        m.pictureHtml({ name: "X" }),
      ]));
    """)
    assert 'src="https://example.test/a.jpg"' in out[0]
    assert "A &amp; B" in out[0]
    assert out[1] == "" and out[2] == ""


@needs_node
def test_addons_page_builds_input_controls():
    out = _run("addons_page.js", """
      console.log(JSON.stringify([
        m.inputControl({ id: "x", type: "text", label: "Name" }),
        m.inputControl({ id: "y", type: "number", label: "Count", min: 1, max: 10 }),
        m.inputControl({ id: "z", type: "choice", label: "Kind", choices: ["a", "b"] }),
        m.inputControl({ id: "w", type: "toggle", label: "On" }),
      ]));
    """)
    assert 'type="text"' in out[0] and 'data-input="x"' in out[0]
    assert 'min="1"' in out[1] and 'max="10"' in out[1]
    assert '<option value="a">a</option>' in out[2] and '<option value="b">b</option>' in out[2]
    assert 'type="checkbox"' in out[3]


def test_the_classic_viewer_is_gone_and_old_links_land_in_the_studio():
    viewer = REPO / "viewer"
    assert not (viewer / "app.js").exists() and not (viewer / "modes").exists()
    assert 'url=./studio.html' in (viewer / "index.html").read_text(encoding="utf-8")
    studio = (viewer / "studio.html").read_text(encoding="utf-8")
    assert "index.html" not in studio and "Classic" not in studio
    assert 'href="./setup.html"' in studio


def test_setup_has_a_way_back_to_the_studio_and_every_element_its_script_needs():
    import re
    page = (REPO / "viewer" / "setup.html").read_text(encoding="utf-8")
    assert page.count('href="./studio.html"') >= 2  # the logo, the Back button, the Done link
    script = (REPO / "viewer" / "studio" / "setup.js").read_text(encoding="utf-8")
    ids = set(re.findall(r"s\('([a-z-]+)'\)", script)) - {"huggingface"}  # that one is a card it builds
    missing = [i for i in ids if f'id="{i}"' not in page]
    assert ids and not missing, missing


def test_a_machine_with_no_route_is_not_told_that_amd_is_coming():
    """AMD ships: five routes in the catalogue list it and the README says so. The
    no-route banner used to promise it anyway -- on the one screen whose whole job is to
    tell a visitor what this machine can actually run."""
    script = (REPO / "viewer" / "studio" / "setup.js").read_text(encoding="utf-8")
    assert "nothing to install yet" in script
    banner = script.split("nothing to install yet")[0].rsplit("return `", 1)[-1]
    for promise in ("coming", "not yet", "later", "soon"):
        assert promise not in banner.lower(), promise


def test_the_banner_it_prints_names_amd_as_a_supported_machine():
    """The sentence the banner builds lists what every backend needs, so it is only honest
    while AMD is in that list. This is the fact the banner above used to contradict."""
    sys.path.insert(0, str(REPO / "viewer"))
    from backend_catalog import catalog_status

    supported = catalog_status(host="other")["host"]["supported"]
    assert any("AMD" in entry for entry in supported), supported


RECIPES = json.loads((REPO / "image_to_3dlab" / "prompt_recipes.json").read_text(encoding="utf-8"))


def test_every_goal_has_tips_and_the_3d_goals_add_wording():
    goals = RECIPES["goals"]
    assert set(goals) >= {"character", "prop", "set", "picture", "upload"}
    assert all(goal["tips"] for goal in goals.values())
    for key in ("character", "prop", "set"):
        assert goals[key]["wording"]
    assert "A-pose" in goals["character"]["wording"] and "empty hands" in goals["character"]["wording"]


def test_character_wording_asks_for_clearly_defined_eyes():
    # Small realistic faces came out with a dark-rimmed shelf for eyes; slightly larger,
    # clearly defined eyes with eyelids fixed it (2026-10-14, viking + mage).
    wording = RECIPES["goals"]["character"]["wording"]
    assert "slightly larger, clearly defined eyes with visible eyelids" in wording


def test_the_added_wording_names_only_what_it_wants_and_leaves_fingers_alone():
    # Naming a thing summons it ("no cape" draws a cape), and asking about fingers curls or
    # doubles them (2026-10-12). The words the studio adds follow both rules.
    import re
    for key, goal in RECIPES["goals"].items():
        words = set(re.findall(r"[a-z']+", goal["wording"].lower()))
        assert not words & {"no", "not", "never", "without", "don't"}, key
        assert not words & {"finger", "fingers"}, key


@needs_node
def test_each_starting_point_gets_only_the_steps_it_needs():
    out = _run("plan.js", """console.log(JSON.stringify({
      ideaChar: m.planFor('idea', 'character'),
      pictureProp: m.planFor('picture', 'prop'),
      ideaSet: m.planFor('idea', 'set'),
      ideaPicture: m.planFor('idea', 'picture'),
      glbChar: m.planFor('model', 'character'),
      glbCharFinish: m.planFor('model', 'character', { finishUpload: true }),
      stop: m.stopAfter(m.planFor('idea', 'character'), 'model'),
      reasons: [m.ALLOWED.model.picture, m.ALLOWED.picture.picture],
    }));""")
    assert out["ideaChar"] == ["picture", "model", "finished", "rigged", "animated"]
    assert out["pictureProp"] == ["model", "finished"]
    assert out["ideaSet"] == ["picture", "model", "split"]
    assert out["ideaPicture"] == ["picture"]
    assert out["glbChar"] == ["rigged", "animated"]
    assert out["glbCharFinish"] == ["finished", "rigged", "animated"]
    assert out["stop"] == ["picture", "model"]
    assert all(isinstance(r, str) for r in out["reasons"])


@needs_node
def test_a_run_that_stops_before_it_starts_does_not_say_undefined():
    out = _run("plan.js", """console.log(JSON.stringify({
      named: m.stoppedLine(m.stoppedStep(null, 'model', ['picture', 'model'])),
      unknown: m.stoppedLine(m.stoppedStep(null, null, ['picture', 'model'])),
      kept: m.stoppedLine(m.stoppedStep('picture', 'nope', ['picture', 'model'])),
      empty: m.stoppedLine(m.stoppedStep(null, undefined, [])),
    }));""")
    assert out == {
        "named": "Stopped at 3D model",
        "unknown": "Stopped",
        "kept": "Stopped at Picture",
        "empty": "Stopped",
    }
    assert "undefined" not in json.dumps(out)


@needs_node
def test_front_and_back_adds_a_back_picture_before_the_3d_model():
    out = _run("plan.js", """console.log(JSON.stringify({
      ideaChar: m.planFor('idea', 'character', { frontBack: true }),
      pictureProp: m.planFor('picture', 'prop', { frontBack: true }),
      ideaSet: m.planFor('idea', 'set', { frontBack: true }),
      ideaPicture: m.planFor('idea', 'picture', { frontBack: true }),
      glbChar: m.planFor('model', 'character', { frontBack: true }),
      off: m.planFor('idea', 'character'),
      label: m.STEP_LABELS.back,
    }));""")
    assert out["ideaChar"] == ["picture", "back", "model", "finished", "rigged", "animated"]
    assert out["pictureProp"] == ["back", "model", "finished"]
    assert out["ideaSet"] == ["picture", "model", "split"]        # a sheet of nine has no back
    assert out["ideaPicture"] == ["picture"]                       # no 3D, no back
    assert out["glbChar"] == ["rigged", "animated"]                # the model exists already
    assert out["off"] == ["picture", "model", "finished", "rigged", "animated"]
    assert out["label"] == "Back picture"


@needs_node
def test_the_prompt_gets_the_goals_wording_and_warnings_for_trouble_words():
    out = _run("plan.js", f"""
      const r = {json.dumps(RECIPES)};
      console.log(JSON.stringify({{
        added: m.composePrompt('An orc blacksmith with short tusks.', 'character', r),
        off: m.composePrompt('An orc blacksmith', 'character', r, false),
        picture: m.composePrompt('A sunset over hills', 'picture', r),
        warnCape: m.troubleFor('a knight with a red cape holding a sword', 'character', r).map(w => w.word),
        propCape: m.troubleFor('a cape on a hook', 'prop', r).length,
        notInside: m.troubleFor('a landscaper gnome', 'character', r).length,
      }}));""")
    assert out["added"].startswith("An orc blacksmith with short tusks. full body, front view, "
                                   "standing in an A-pose")
    assert out["off"] == "An orc blacksmith"
    assert out["picture"] == "A sunset over hills"
    assert out["warnCape"] == ["cape", "holding"]
    assert out["propCape"] == 0            # capes are fine on a prop
    assert out["notInside"] == 0           # "landscaper" is not "landscape"


@needs_node
def test_prompt_text_flattens_line_breaks_without_losing_punctuation():
    text = "A brass robot.\r\n  Its boots are blue,\rwith a red scarf."
    period = "A brass robot.\n"
    comma = "A brass robot,\r"
    out = _run("plan.js", f"""
      const r = {json.dumps(RECIPES)};
      const text = {json.dumps(text)};
      console.log(JSON.stringify({{
        plain: m.normalizePromptText(text),
        withoutRecipe: m.composePrompt(text, 'character', r, false),
        withPeriod: m.composePrompt({json.dumps(period)}, 'character', r),
        withComma: m.composePrompt({json.dumps(comma)}, 'character', r),
        withoutPunctuation: m.composePrompt('A brass robot', 'character', r),
      }}));""")
    assert out["plain"] == "A brass robot. Its boots are blue, with a red scarf."
    assert out["withoutRecipe"] == out["plain"]
    wording = RECIPES["goals"]["character"]["wording"]
    assert out["withPeriod"] == f"A brass robot. {wording}"
    assert out["withComma"] == f"A brass robot, {wording}"
    assert out["withoutPunctuation"] == f"A brass robot, {wording}"


@needs_node
def test_progress_is_read_from_whichever_field_a_step_uses():
    out = _run("jobs.js", """console.log(JSON.stringify([
      m.percentOf({ overall_pct: 55 }), m.percentOf({ percent: 40 }), m.percentOf({ progress: 0.25 }), m.percentOf({ phase: 'x' })]));""")
    assert out == [55, 40, 25, None]


@needs_node
def test_the_live_log_drops_engine_chatter():
    log = "\n".join([
        "loading model weights",
        "[VERBOSE] ggml - ggml_metal_library_compile_pipeline: loaded kernel_unary_f32_f32_4_op=100_cnt=1",
        "0x9e21eb100 | th_max = 1024 | th_width = 32",
        "",
        "sampling step 3/10",
        "[DEBUG] tensor shapes ok",
        "sampling step 4/10",
    ])
    out = _run("jobs.js", f"console.log(JSON.stringify(m.readableLog({json.dumps(log)}, 4)));")
    assert out == "loading model weights\nsampling step 3/10\nsampling step 4/10"


@needs_node
def test_the_starting_camera_looks_at_the_middle_of_a_model_on_the_floor():
    url = (REPO / "viewer" / "studio" / "floor.js").as_uri()
    three = (REPO / "viewer" / "vendor" / "three.module.js").as_uri()
    # floor.js imports 'three' by bare name (the page maps it); map it the same way here
    program = f"""
      import {{ register }} from 'node:module';
      register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s, c, n) {{ return s === 'three' ? {{ url: {json.dumps(three)}, shortCircuit: true }} : n(s, c); }}`));
      const m = await import({json.dumps(url)});
      const h = m.homeView(2);
      console.log(JSON.stringify(h));"""
    result = subprocess.run([NODE, "--input-type=module", "--eval", program], check=True, capture_output=True, text=True, encoding="utf-8")
    out = json.loads(result.stdout)
    assert out["target"] == [0, 1, 0]
    assert out["position"] == [1.45, 1.35, 2.45]


@needs_node
def test_a_server_run_becomes_the_progress_calls_the_view_understands():
    out = _run("create.js", """
      const a = { steps: ['picture', 'model'], status: 'running', current: 'picture', done: [], made: {}, percent: 10, message: 'Drawing', full_log: '', stalled: false };
      const b = { ...a, current: 'model', done: ['picture'], made: { picture: 'images/p.png' }, percent: null, message: 'Shaping' };
      const c = { ...b, status: 'error', error: 'This Mac ran out of memory.', full_log: 'Killed' };
      console.log(JSON.stringify([m.chainEvents(null, a).map((e) => e[0]), m.chainEvents(a, b), m.chainEvents(b, c).map((e) => e[0]),
                                  m.chainEvents(b, { ...b, status: 'done', done: ['picture', 'model'] }).map((e) => e[0])]));""")
    first, second, failed, finished = out
    assert first == ["step", "progress"]
    assert second[0] == ["done", "picture", {"picture": "images/p.png"}] and second[1] == ["step", "model"]
    assert failed == ["fail"]
    assert finished == ["done", "finish"]


@needs_node
def test_the_page_follows_a_run_the_server_carries_and_lands_on_the_result():
    out = _run("create.js", """
      const snaps = [
        { steps: ['rigged', 'animated'], status: 'running', current: 'rigged', done: [], made: {}, message: 'Rigging' },
        { steps: ['rigged', 'animated'], status: 'done', current: null, done: ['rigged', 'animated'], made: { rigged: 'animate/r.glb' } },
      ];
      const calls = [];
      let sent = null, poll = 0;
      const fetchImpl = async (url, opts) => {
        if (opts?.method === 'POST') { sent = Object.fromEntries(opts.body.entries()); return { ok: true, json: async () => ({ id: 'r1' }) }; }
        return { json: async () => snaps[Math.min(poll++, snaps.length - 1)] };
      };
      const ui = new Proxy({}, { get: (_, k) => (...args) => calls.push(k) });
      const ok = await m.runChain({ steps: ['rigged', 'animated'], description: 'sensei', firstMove: 'walk' },
        { ui, ctx: { reload: async () => {} }, fetchImpl, interval: 0 });
      console.log(JSON.stringify({ ok, calls, title: sent.title, steps: JSON.parse(sent.steps), move: sent.first_move }));""")
    assert out["ok"] is True
    assert out["title"] == "sensei" and out["steps"] == ["rigged", "animated"] and out["move"] == "walk"
    assert out["calls"] == ["begin", "cancelWith", "step", "progress", "done", "done", "finish"]


@needs_node
def test_activity_says_how_long_in_words_and_groups_by_day():
    out = _run("pages.js", """
      const recs = [{ time: '2026-10-06T23:10:00' }, { time: '2026-10-06T09:00:00' }, { time: '2026-10-05T22:00:00' }, { time: '2026-09-30T10:00:00' }];
      console.log(JSON.stringify({ d: [38, 252, 3780, 60].map(m.duration),
        g: m.byDay(recs, new Date('2026-10-06T23:30:00Z')).map((g) => [g.label, g.items.length]) }));""")
    assert out["d"] == ["38 s", "4 min 12 s", "1 h 3 min", "1 min"]
    assert out["g"] == [["Today", 2], ["Yesterday", 1], ["2026-09-30", 1]]


@needs_node
def test_a_character_is_turned_to_face_the_camera_whichever_way_its_feet_point():
    url = (REPO / "viewer" / "studio" / "floor.js").as_uri()
    three = (REPO / "viewer" / "vendor" / "three.module.js").as_uri()
    program = f"""
      import {{ register }} from 'node:module';
      register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s, c, n) {{ return s === 'three' ? {{ url: {json.dumps(three)}, shortCircuit: true }} : n(s, c); }}`));
      const m = await import({json.dumps(url)});
      // turn each forward by the angle (about +Y) and report where it ends up
      const turned = [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-0.03, 0, -1]].map(([x, y, z]) => {{
        const a = m.facingAngle([x, y, z]);
        return [x * Math.cos(a) + z * Math.sin(a), -x * Math.sin(a) + z * Math.cos(a)].map((v) => Math.round(v * 100) / 100);
      }});
      console.log(JSON.stringify({{ turned, none: m.facingAngle(null) }}));"""
    out = json.loads(subprocess.run([NODE, "--input-type=module", "--eval", program], check=True,
                                    capture_output=True, text=True, encoding="utf-8").stdout)
    assert out["none"] == 0
    for x, z in out["turned"]:
        assert abs(x) < 0.01 and z > 0.99  # everyone ends up facing +Z, the camera


@needs_node
def test_a_prop_sheet_splits_from_the_studio_not_the_classic_view():
    out = _run("steps.js", """
      const sheet = { kind: 'prop set', model: 'm/sheet.glb', props: [], clips: [] };
      const ctx = { presets: [], engines: [] };
      console.log(JSON.stringify({ sheet: m.stepBody('finished', sheet, ctx), character: m.stepBody('finished', { ...sheet, kind: 'character' }, ctx) }));""")
    assert 'data-run="finished"' in out["sheet"] and "Split into props" in out["sheet"]
    assert "index.html" not in out["sheet"]
    assert "Split into props" not in out["character"]


@needs_node
def test_create_makes_a_fresh_picture_each_time_unless_a_seed_is_kept():
    out = _run("create.js", """
      const fresh = m.pictureSettings({ size: 1024, steps: 16 }, () => 0.5);
      const kept = m.pictureSettings({ newEachTime: false, seed: 7, size: 999, steps: 900 });
      const defaulted = m.pictureSettings({}, () => 0.5);
      const form = m.planForm({ steps: ['picture'], description: 'x', pictureSettings: kept });
      console.log(JSON.stringify({ fresh, kept, defaulted, sent: JSON.parse(form.get('picture_settings')) }));""")
    assert out["fresh"] == {"width": 1024, "height": 1024, "steps": 16, "seed": 1073741823}
    assert out["kept"] == {"width": 1024, "height": 1024, "steps": 50, "seed": 7}  # odd sizes fall back, steps are capped
    assert out["defaulted"]["width"] == out["defaulted"]["height"] == 1024
    assert out["sent"] == out["kept"]


@needs_node
def test_retry_picture_settings_keep_the_previous_steps_and_seed_when_unchecked():
    out = _run("create.js", """
      const retry = m.retryPictureSettings({ width: 1024, height: 1024, steps: 17, seed: 447606998181262 });
      const zero = m.retryPictureSettings({ steps: 6, seed: 0 });
      const rectangle = m.retryPictureSettings({ width: 1024, height: 768, steps: 6, seed: 9 });
      console.log(JSON.stringify({
        retry,
        zero,
        rectangle,
        fresh: m.pictureSettings(retry, () => 0.5),
        kept: m.pictureSettings({ ...retry, newEachTime: false }),
        zeroKept: m.pictureSettings({ ...zero, newEachTime: false }),
        missing: m.retryPictureSettings(null),
      }));""")
    assert out["retry"] == {"size": 1024, "steps": 17, "seed": 447606998181262, "touched": True}
    assert out["zero"] == {"size": 1024, "steps": 6, "seed": 0, "touched": True}
    assert out["rectangle"] == {"steps": 6, "seed": 9, "touched": True}
    assert out["fresh"]["seed"] == 1073741823  # retry still starts with a new picture by default
    assert out["kept"] == {"width": 1024, "height": 1024, "steps": 17, "seed": 447606998181262}
    assert out["zeroKept"]["seed"] == 0
    assert out["missing"] is None


@needs_node
def test_retry_goal_keeps_a_supported_previous_choice_or_uses_the_asset_category():
    out = _run("plan.js", """
      console.log(JSON.stringify({
        savedPicture: m.retryWant('picture', 'character'),
        character: m.retryWant(null, 'character'),
        prop: m.retryWant(null, 'prop'),
        picture: m.retryWant(null, 'picture'),
        set: m.retryWant(null, 'prop set'),
        unknown: m.retryWant('not-a-goal', 'not-a-category'),
        picturePlan: m.planFor('idea', m.retryWant('picture', 'character')),
      }));""")
    assert out["savedPicture"] == "picture"
    assert out["character"] == "character"
    assert out["prop"] == "prop"
    assert out["picture"] == "picture"
    assert out["set"] == "set"
    assert out["unknown"] == "character"
    assert out["picturePlan"] == ["picture"]


@needs_node
def test_describe_textarea_fits_its_full_content_after_prefill_and_edits():
    out = _run("create.js", """
      const box = { style: {}, scrollHeight: 312, clientHeight: 312, offsetHeight: 314 };
      m.fitTextarea(box);
      const prefilled = box.style.height;
      box.scrollHeight = box.clientHeight = 74;
      box.offsetHeight = 76;
      m.fitTextarea(box);
      console.log(JSON.stringify({ prefilled, shrunk: box.style.height, overflow: box.style.overflowY }));""")
    assert out == {"prefilled": "314px", "shrunk": "76px", "overflow": "hidden"}


@needs_node
def test_create_rerender_keeps_its_scroll_position():
    out = _run("create.js", """
      const sheet = { scrollTop: 612 };
      m.rerenderKeepingScroll(sheet, () => { sheet.scrollTop = 0; });
      console.log(JSON.stringify({ scrollTop: sheet.scrollTop }));""")
    assert out == {"scrollTop": 612}


@needs_node
def test_create_remembers_open_and_closed_advanced_sections():
    out = _run("create.js", """
      console.log(JSON.stringify(m.detailStates([
        { dataset: { detail: 'picture' }, open: true },
        { dataset: { detail: 'model' }, open: false },
      ])));""")
    assert out == {"picture": True, "model": False}


@needs_node
def test_create_picture_toggle_preserves_each_advanced_section_open_state():
    """Changing picture settings rerenders the real Create template, preserving details."""
    out = _run("create.js", """
      class Node {
        constructor(tag = 'div', attrs = {}) {
          this.tagName = tag; this.attrs = attrs; this.dataset = {};
          for (const [key, value] of Object.entries(attrs)) if (key.startsWith('data-')) this.dataset[key.slice(5)] = value;
          this.children = []; this.listeners = {}; this.style = {}; this.open = 'open' in attrs;
          this.checked = 'checked' in attrs; this.value = attrs.value || ''; this.type = attrs.type || '';
          this.textContent = ''; this.scrollTop = 0;
        }
        addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
        dispatch(type) { const e = { target: this, preventDefault() {}, stopPropagation() {} };
          for (const fn of this.listeners[type] || []) fn(e); this['on' + type]?.(e); }
        appendChild(child) { this.children.push(child); child.parentNode = this; return child; }
        remove() { this.removed = true; }
        focus() {}
        closest(selector) { return selector === 'details' && this.parentNode?.tagName === 'DETAILS' ? this.parentNode : null; }
        querySelectorAll(selector) { const found = []; const visit = (n) => { for (const c of n.children) { if (matches(c, selector)) found.push(c); visit(c); } }; visit(this); return found; }
        querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
        set innerHTML(html) { this.children = []; this.scrollTop = 0; parse(this, html); }   // a rebuild loses the scroll
      }
      const matches = (n, selector) => {
        if (selector === 'form' || selector === 'textarea' || selector === 'select') return n.tagName.toLowerCase() === selector;
        if (selector.startsWith('.')) return (n.attrs.class || '').split(' ').includes(selector.slice(1));
        if (selector === 'details[data-detail]') return n.tagName === 'DETAILS' && n.dataset.detail !== undefined;
        const d = selector.match(/^\\[data-([^=\\]]+)(?:="([^"]*)")?\\]$/);
        return Boolean(d && Object.prototype.hasOwnProperty.call(n.dataset, d[1]) && (d[2] === undefined || n.dataset[d[1]] === d[2]));
      };
      const attrsOf = (s) => Object.fromEntries([...s.matchAll(/([\\w-]+)(?:="([^"]*)")?/g)].map((x) => [x[1], x[2] ?? '']));
      const parseInputs = (parent, html) => { for (const x of html.matchAll(/<(input|button|select|textarea)\\b([^>]*)>/g)) parent.appendChild(new Node(x[1].toUpperCase(), attrsOf(x[2]))); };
      const parse = (parent, html) => {
        for (const x of html.matchAll(/<details\\b([^>]*)>([\\s\\S]*?)<\\/details>/g)) {
          const d = new Node('DETAILS', attrsOf(x[1])); const s = /<summary>([\\s\\S]*?)<\\/summary>/.exec(x[2]);
          if (s) { const summary = new Node('SUMMARY'); summary.textContent = s[1]; d.appendChild(summary); }
          parseInputs(d, x[2]); parent.appendChild(d);
        }
        const form = new Node('FORM'); parent.appendChild(form); parseInputs(form, html);
      };
      globalThis.document = { createElement: () => new Node(), addEventListener() {}, removeEventListener() {} };
      globalThis.ResizeObserver = undefined; globalThis.URL = { createObjectURL: () => 'blob:test', revokeObjectURL() {} };
      // no global scrollTop here: a browser has none, and one hid a ReferenceError on every rerender
      const stage = new Node();
      const handle = m.openCreate({ stage, recipes: { goals: { character: {} }, trouble: [] }, engines: [{ id: 'pixal3d', label: 'Pixal3D' }], presets: [], pictureEngines: [], onStart() {} });
      const sheet = stage.children[0]; const picture = () => sheet.querySelector('[data-detail="picture"]');
      const model = () => sheet.querySelector('[data-detail="model"]');
      const sourceDrop = sheet.querySelector('[data-drop]');
      const toggle = () => sheet.querySelector('[data-pic="newEachTime"]').dispatch('change');
      picture().open = true; model().open = false; toggle();
      const closed = model().open; const pictureWhileModelClosed = picture().open;
      model().open = true; toggle();
      const reopened = model().open;
      sheet.scrollTop = 120;
      sheet.querySelector('[data-have="picture"]').onclick();
      const scrollKept = sheet.scrollTop;
      const pendingSource = handle.sourceRevision();
      const used = await handle.usePicture({ name: 'library source.png', type: 'image/png', size: 1 });
      console.log(JSON.stringify({ hasPicture: Boolean(picture()), hasModel: Boolean(model()), closed,
        pictureWhileModelClosed, reopened, source: handle.pictureName(), used,
        pendingSourceStillCurrent: handle.isSourceCurrent(pendingSource), sourceDropPreserved: sourceDrop === sheet.querySelector('[data-drop]'),
        modelPreserved: model() === sheet.querySelector('[data-detail="model"]'), scrollKept }));
    """)
    assert out == {"hasPicture": False, "hasModel": True, "closed": False, "pictureWhileModelClosed": True,
                   "reopened": True, "source": "library source.png", "used": True,
                   "pendingSourceStillCurrent": False, "sourceDropPreserved": True, "modelPreserved": True,
                   "scrollKept": 120}


@needs_node
def test_picture_preview_waits_for_decode_before_resolving():
    out = _run("create.js", """
      let finish;
      class FakeImage {
        set src(value) { this.url = value; }
        decode() { return new Promise((resolve) => { finish = resolve; }); }
      }
      let ready = false;
      const pending = m.preloadPicture('blob:new', FakeImage).then(() => { ready = true; });
      await Promise.resolve();
      const before = ready;
      finish();
      await pending;
      console.log(JSON.stringify({ before, after: ready }));
    """)
    assert out == {"before": False, "after": True}


@needs_node
def test_library_picture_loader_ignores_stale_success_and_error_after_source_change():
    out = _run("library-picture.js", """
      let pending;
      const errors = []; const used = [];
      const selected = [];
      const target = { revision: 0, sourceRevision() { return this.revision; }, canUseLibraryPicture() { return true; },
        isSourceCurrent(revision) { return this.revision === revision; },
        usePicture(file) { used.push(file.name); return true; }, showError(message) { errors.push(message); } };
      const loader = m.createLibraryPictureLoader({
        fetchPicture: () => new Promise((resolve, reject) => { pending = { resolve, reject }; }),
        freshUrl: (picture) => picture, getTarget: () => target,
        makeFile: (parts, name) => ({ parts, name }),
        onUsed: (asset) => selected.push(asset.picture),
      });
      const first = loader.load({ picture: 'images/old.png' });
      target.revision = 1;
      pending.resolve({ ok: true, blob: async () => ({ type: 'image/png' }) });
      await first;
      const second = loader.load({ picture: 'images/old.png' });
      target.revision = 2;
      pending.reject(new Error('old request failed'));
      await second;
      console.log(JSON.stringify({ used, errors, selected }));
    """)
    assert out == {"used": [], "errors": [], "selected": []}


@needs_node
def test_library_picture_loader_marks_only_a_successful_source_as_selected():
    out = _run("library-picture.js", """
      let resolveFetch;
      const selected = []; const target = { sourceRevision: () => 0, canUseLibraryPicture: () => true,
        isSourceCurrent: () => true, usePicture: () => true, showError() {} };
      const loader = m.createLibraryPictureLoader({
        fetchPicture: () => new Promise((resolve) => { resolveFetch = resolve; }),
        freshUrl: (picture) => picture, getTarget: () => target,
        makeFile: (parts, name) => ({ parts, name }), onUsed: (asset) => selected.push(asset.id),
      });
      const pending = loader.load({ id: 'library-1', picture: 'images/one.png' });
      resolveFetch({ ok: true, blob: async () => ({ type: 'image/png' }) });
      await pending;
      console.log(JSON.stringify(selected));
    """)
    assert out == ["library-1"]


@needs_node
def test_library_input_selection_renders_the_input_version_and_opens_its_family():
    out = _run("library-selection.js", """
      const viewerAsset = { id: 'viewer', family: 'family' };
      const inputAsset = { id: 'input-version', family: 'family' };
      const members = [viewerAsset, inputAsset];
      const options = { current: viewerAsset, inputId: inputAsset.id, viewingMaking: false };
      console.log(JSON.stringify({
        inputRow: { className: 'asset', ariaCurrent: String(m.libraryRowSelection(inputAsset, options)) },
        viewerRow: { className: 'asset', ariaCurrent: String(m.libraryRowSelection(viewerAsset, options)) },
        familyOpen: m.libraryFamilyOpen(members, { key: 'family', openFamilies: new Set(), current: viewerAsset, inputId: inputAsset.id }),
      }));
    """)
    assert out == {"inputRow": {"className": "asset", "ariaCurrent": "true"},
                   "viewerRow": {"className": "asset", "ariaCurrent": "false"}, "familyOpen": True}


@needs_node
def test_library_picture_loader_ignores_old_request_after_create_reopens():
    out = _run("library-picture.js", """
      let pending;
      const used = [];
      const oldTarget = { sourceRevision: () => 0, canUseLibraryPicture: () => true,
        isSourceCurrent: () => true, usePicture: () => used.push('old'), showError() {} };
      const newTarget = { sourceRevision: () => 0, canUseLibraryPicture: () => true,
        isSourceCurrent: () => true, usePicture: () => used.push('new'), showError() {} };
      let target = oldTarget;
      const loader = m.createLibraryPictureLoader({
        fetchPicture: () => new Promise((resolve) => { pending = resolve; }),
        freshUrl: (picture) => picture, getTarget: () => target,
        makeFile: (parts, name) => ({ parts, name }),
      });
      const old = loader.load({ picture: 'images/old.png' });
      target = newTarget;
      pending({ ok: true, blob: async () => ({ type: 'image/png' }) });
      await old;
      console.log(JSON.stringify(used));
    """)
    assert out == []


@needs_node
def test_create_asks_for_the_same_picture_steps_the_server_defaults_to():
    """Create sends its own steps, so a default changed only on the server never reaches the studio."""
    from viewer import image_api
    out = _run("create.js", "console.log(JSON.stringify(m.pictureSettings({}, () => 0)));")
    assert out["steps"] == image_api.DEFAULTS["steps"]


@needs_node
def test_create_sends_keep_everything_only_when_ticked():
    out = _run("create.js", """
      const on = m.planForm({ steps: ['model'], keepEverything: true });
      const off = m.planForm({ steps: ['model'] });
      console.log(JSON.stringify([on.get('keep_everything'), off.get('keep_everything')]));""")
    assert out == ["1", None]


@needs_node
def test_every_finished_step_can_be_downloaded_on_its_own():
    """The raw model stays downloadable after Finish (asked for by a user who lost it)."""
    out = _run("library.js", f"""
      const k = {json.dumps(KNIGHT)};
      console.log(JSON.stringify(['model', 'finished', 'rigged', 'picture', 'animated'].map(s => m.stepFile(k, s))));""")
    assert out == ["a/k.glb", "finish/k/k_40k.glb", "animate/k/k_rigged.glb", None, None]


@needs_node
def test_clay_and_normals_swap_the_paint_out_and_put_it_back():
    """Clay and Normals replace every mesh's material; Paint restores the model's own,
    including a mesh with several materials, whose groups need one material per slot."""
    out = _run("looks.js", """
      const one = { material: 'skin', userData: {} };
      const many = { material: ['robe', 'belt'], userData: {} };
      const looks = { clay: 'CLAY', normal: 'NORMAL' };
      const seen = [];
      for (const mode of ['clay', 'normal', 'clay', 'paint']) {
        m.applyLook([one, many], mode, looks);
        seen.push([one.material, many.material]);
      }
      const entries = [{ mesh: one }, { mesh: many }, { mesh: many }];
      console.log(JSON.stringify({ seen, meshes: m.meshesOf(entries).length }));""")
    assert out["seen"] == [
        ["CLAY", ["CLAY", "CLAY"]],
        ["NORMAL", ["NORMAL", "NORMAL"]],
        ["CLAY", ["CLAY", "CLAY"]],
        ["skin", ["robe", "belt"]],
    ]
    assert out["meshes"] == 2   # a two-material mesh is swapped once, not twice


@needs_node
def test_the_face_count_reads_the_viewport_stats():
    out = _run("looks.js", """
      console.log(JSON.stringify([
        m.faceLabel('893,412 faces\\n450,000 verts (as stored)'),
        m.faceLabel('loading… 40%'),
        m.faceLabel(''),
      ]));""")
    assert out == ["893,412 faces", "", ""]


def test_the_viewer_offers_clay_and_normal_views():
    """The buttons exist and are wired to the tested swap; the how-to page names them."""
    viewer = (REPO / "viewer" / "studio" / "viewer.js").read_text(encoding="utf-8")
    for act in ("clay", "normal"):
        assert f'data-act="{act}"' in viewer
    assert "applyLook(meshesOf(view.materials)" in viewer
    guide = (REPO / "viewer" / "studio" / "pages.js").read_text(encoding="utf-8")
    assert "clay" in guide and "normals" in guide and "face count" in guide


@needs_node
def test_view_pictures_is_offered_only_when_a_model_covers_the_picture():
    out = _run("library.js", f"""
      const a = {json.dumps([KNIGHT, FOX, SHEET])};
      console.log(JSON.stringify(a.map(m.canViewPictures)));""")
    # the knight's model hides its picture; the fox is only a picture; the sheet kept none
    assert out == [True, False, False]


RAW_RIG = {"name": "raw rig", "kind": "character", "stage": "rigged", "picture": "images/r/r.png",
           "model": "a/r.glb", "finished": None, "rigged": "animate/r/r_rigged.glb", "clips": [], "props": []}
UPLOAD = {"name": "upload", "kind": "model", "stage": "model", "picture": None, "model": "a/u.glb",
          "finished": None, "rigged": None, "clips": [], "props": []}


@needs_node
def test_steps_unlock_by_the_files_they_need_not_by_order():
    out = _run("library.js", f"""
      const steps = ['picture', 'model', 'finished', 'rigged', 'animated'];
      const a = {json.dumps([KNIGHT, FOX, RAW_RIG, UPLOAD])};
      console.log(JSON.stringify(a.map(x => steps.map(s => m.stepState(x, s)))));""")
    assert out == [
        ["done", "done", "done", "done", "done"],
        ["done", "now", "later", "later", "later"],
        # rigged straight from the raw model: Finish was skipped and can still run
        ["done", "done", "now", "done", "now"],
        # an upload with no picture: Finish and Rig are open, Animate waits for the rig
        ["done", "done", "now", "now", "later"],
    ]


@needs_node
def test_progress_counts_skipped_steps_as_not_done():
    out = _run("library.js", f"""
      const a = {json.dumps([RAW_RIG, UPLOAD])};
      console.log(JSON.stringify(a.map(x => [m.doneCount(x), m.nextStep(x)?.id ?? null])));""")
    assert out == [[3, "finished"], [2, "finished"]]


@needs_node
def test_finish_detail_takes_a_preset_or_a_custom_count():
    out = _run("library.js", """
      console.log(JSON.stringify([m.finishFaces('40000', '1'), m.finishFaces('custom', '62500.4')]));""")
    assert out == [40000, 62500]


@needs_node
def test_each_activity_entry_is_one_line():
    out = _run("pages.js", """
      const r = (step, result, seconds) => ({ time: '2026-10-12T17:19:05', title: 'blocky toy knight', step, result, seconds });
      console.log(JSON.stringify([r('rigged', 'done', 42), r('finished', 'error', 130), r('model', 'cancelled', 5)].map(m.activityLine)));""")
    assert out == [
        "✓ Rig · blocky toy knight · 17:19 · 42 s",
        "! Finish · blocky toy knight · 17:19 · 2 min 10 s · failed",
        "■ 3D model · blocky toy knight · 17:19 · 5 s · stopped",
    ]


@needs_node
def test_the_picture_guide_renders_from_the_real_doc():
    doc = (REPO / "docs" / "prompt-guide.md").read_text(encoding="utf-8")
    out = _run("guide.js", f"""
      const html = m.renderGuide({json.dumps(doc)});
      console.log(JSON.stringify({{ html, links: [
        m.isGuideLink('https://github.com/Bingeljell/image-to-3dlab/blob/main/docs/prompt-guide.md'),
        m.isGuideLink('https://github.com/Bingeljell/image-to-3dlab/blob/main/README.md')] }}));""")
    html = out["html"]
    assert html.startswith("<h2>Picking a picture")
    assert '<img src="/docs/images/prompt-guide-style-and-pose.jpg"' in html   # served by the studio
    assert "<h3>What works</h3>" in html and "<b>1. A soft 3D-render look.</b>" in html
    assert html.count("<li>") == 4                                            # the "go wrong" list
    assert "<pre class=\"log\">A [character] in A-pose" in html
    assert "**" not in html and "](" not in html                              # no raw Markdown left
    assert out["links"] == [True, False]


def test_the_tips_link_to_the_guide_the_studio_opens():
    recipes = json.loads((REPO / "image_to_3dlab" / "prompt_recipes.json").read_text(encoding="utf-8"))
    assert any("prompt-guide.md" in tip for tip in recipes["goals"]["character"]["tips"])
    assert (REPO / "docs" / "prompt-guide.md").is_file()


def _version(id_, family, version, updated, **extra):
    return {"id": id_, "family": family, "version": version, "updated": updated, "name": f"knight {version}",
            "kind": "character", "hidden": False, "main": False, **extra}


@needs_node
def test_a_family_is_one_row_that_shows_the_main_version_else_the_newest():
    assets = [_version("c", "f1", 3, 30), _version("a", "f1", 1, 10), _version("b", "f1", 2, 20),
              _version("x", "f2", 1, 25), _version("z", "f3", 1, 5, hidden=True)]
    out = _run("library.js", f"""
      const a = {json.dumps(assets)};
      const rows = (list, o) => m.visibleFamilies(list, o).rows.map(r => [r.key, r.shown.id, r.members.map(x => x.id).join('')]);
      const starred = a.map(x => x.id === 'a' ? {{ ...x, main: true }} : x);
      console.log(JSON.stringify({{
        plain: rows(a, {{}}),
        starred: rows(starred, {{}}),
        withHidden: rows(a, {{ showHidden: true }}),
        paged: m.visibleFamilies(a, {{ limit: 1 }}).more,
      }}));""")
    assert out["plain"] == [["f1", "c", "abc"], ["f2", "x", "x"]]     # newest shown; versions in order
    assert out["starred"][0] == ["f1", "a", "abc"]                    # the star wins over newest
    assert [r[0] for r in out["withHidden"]] == ["f1", "f2", "f3"]
    assert out["paged"] == 1


@needs_node
def test_the_version_a_step_just_made_is_the_new_id_in_the_same_family():
    before = [_version("a", "f1", 1, 10), _version("x", "f2", 1, 12)]
    after = before + [_version("b", "f1", 2, 40), _version("y", "f2", 2, 41)]
    out = _run("library.js", f"""
      const before = {json.dumps(before)}, after = {json.dumps(after)};
      console.log(JSON.stringify({{
        made: m.madeVersion(before, after, 'f1')?.id ?? null,
        none: m.madeVersion(after, after, 'f1')?.id ?? null,
      }}));""")
    assert out == {"made": "b", "none": None}      # f2's new version is someone else's


@needs_node
def test_a_finished_step_can_be_run_again_as_a_new_version():
    out = _run("steps.js", """
      const ctx = { presets: [], engines: [{ id: 'pixal3d', label: 'Pixal3D', license: 'x' }] };
      const knight = { kind: 'character', picture: 'i/k.png', prompt: 'A knight', model: 'm/k.glb', finished: 'f/k.glb', rigged: 'r/k.glb', clips: [] };
      const raw = { ...knight, finished: null };
      console.log(JSON.stringify({
        model: m.stepBody('model', knight, ctx), rig: m.stepBody('rigged', knight, ctx), rigRaw: m.stepBody('rigged', raw, ctx),
        picture: m.stepBody('picture', knight, ctx), noPrompt: m.stepBody('picture', { ...knight, prompt: null }, ctx),
        firstRig: m.stepBody('rigged', { ...raw, rigged: null }, ctx),
      }));""")
    assert "Make another 3D model" in out["model"] and "new version" in out["model"]
    assert "Re-rig" in out["rig"] and "new version" in out["rig"]
    assert 'data-k="rigsource"' in out["rig"]                       # finished and raw both exist: you choose
    assert 'data-k="rigsource"' not in out["rigRaw"]                # only the raw one: nothing to choose
    assert "Re-rig" not in out["firstRig"]                          # a first rig is just "rig it"
    assert "Draw another picture" in out["picture"] and out["noPrompt"] == ""


@needs_node
def test_a_deletion_is_described_in_plain_words_and_sizes():
    out = _run("library.js", """
      const folders = (...paths) => ({ folders: paths.map((path) => ({ path })) });
      console.log(JSON.stringify({
        rig: m.deletionWords(folders('animate/a__rig__1')),
        two: m.deletionWords(folders('finish/a__finish__1', 'animate/a__rig__1')),
        three: m.deletionWords(folders('images/p', 'commercial_conditional/m', 'finish/f')),
        none: m.deletionWords(folders()),
        sizes: [m.sizeText(0), m.sizeText(500 * 1024), m.sizeText(12.4 * 1024 ** 2), m.sizeText(1.46 * 1024 ** 3), m.sizeText('x')],
      }));""")
    assert out["rig"] == "its rig and moves" and out["two"] == "its finished model and its rig and moves"
    assert out["three"] == "its picture, its 3D model and its finished model" and out["none"] == "nothing"
    assert out["sizes"] == ["1 KB", "500 KB", "12 MB", "1.5 GB", ""]


@needs_node
def test_the_library_filters_by_step_engine_and_main_and_sorts_by_name():
    assets = [
        _version("a", "f1", 1, 30, name="Zed", stage="animated", model="x/z__pixal3d__1/z.glb"),
        _version("b", "f2", 1, 20, name="alpha", stage="model", model="x/a__trellis__1/a.glb", main=True),
        _version("c", "f3", 1, 10, name="Mid", stage="picture", model=None, finished=None),
        _version("d", "f1", 2, 5, name="Zed · v2", stage="model", model="x/z__trellis__2/z.glb"),
    ]
    out = _run("library.js", f"""
      const a = {json.dumps(assets)};
      const names = (o) => m.visibleFamilies(a, o).rows.map(r => r.shown.id).join('');
      console.log(JSON.stringify({{
        newest: names({{}}), byName: names({{ sort: 'name' }}),
        picture: names({{ stage: 'picture' }}), model: names({{ stage: 'model' }}),
        trellis: names({{ engine: 'TRELLIS.2' }}), starred: names({{ starred: true }}),
        engines: m.engineChoices(a),
      }}));""")
    assert out["newest"] == "abc" and out["byName"] == "bca"      # families: Zed (v2 inside), alpha, Mid
    assert out["picture"] == "c" and out["model"] == "bd"     # a family shows the version that matches
    assert out["trellis"] == "bd" and out["starred"] == "b"
    assert out["engines"] == ["Pixal3D", "TRELLIS.2"]


@needs_node
def test_finish_offers_three_tested_detail_levels_and_warns_about_custom():
    out = _run("steps.js", """
      const ctx = { presets: [], engines: [] };
      const html = m.stepBody('finished', { kind: 'character', picture: 'i/k.png', model: 'm/k.glb', finished: null, clips: [] }, ctx);
      const options = [...html.matchAll(/<option value="(\\w+)"( selected)?>([^<]*)<\\/option>/g)]
        .filter((o) => /^(\\d+|custom)$/.test(o[1])).map((o) => [o[1], !!o[2], o[3]]);
      console.log(JSON.stringify({ options, hint: /unexpected results/.test(html) }));""")
    values = [o[0] for o in out["options"] if o[0] != "1024"]
    detail = [o for o in out["options"] if o[0] in ("10000", "20000", "40000", "custom", "5000", "100000", "200000")]
    assert [o[0] for o in detail] == ["10000", "20000", "40000", "custom"]       # no 5k (broken), 100k or 200k
    assert [o[0] for o in detail if o[1]] == ["20000"]                           # 20,000 is the default
    assert "unexpected results" in detail[-1][2] and out["hint"] is True
    assert values


@needs_node
def test_an_agents_link_names_the_asset_to_open():
    out = _run("library.js", """console.log(JSON.stringify(
      ['#asset=03711bf99d31', 'asset=03711bf99d31', '#asset=../../x', '#asset=', '', null, '#other=1&asset=0123456789ab'].map(m.linkedAssetId)));""")
    assert out == ["03711bf99d31", "03711bf99d31", None, None, None, None, "0123456789ab"]


@needs_node
def test_finish_offers_a_custom_500_triangle_budget_for_characters():
    out = _run("steps.js", """
      const ctx = { presets: [], engines: [] };
      const html = m.stepBody('finished', { kind: 'character', picture: 'i/k.png', model: 'm/k.glb', finished: null, clips: [] }, ctx);
      console.log(JSON.stringify(html.match(/data-k="customFaces" min="([0-9]+)"/)?.[1] || null));""")
    assert out == "500"


@needs_node
def test_finish_detail_sends_a_triangle_count_or_full_detail():
    out = _run("library.js", """console.log(JSON.stringify(
      [m.finishDetailSettings('20000'), m.finishDetailSettings('custom', '30000'), m.finishDetailSettings('full'),
       m.finishDetailSettings('high')]));""")
    assert out == [{"faces": 20000}, {"faces": 30000}, {"keep_mesh": True}, {"faces": 50000, "high_detail": True}]


@needs_node
def test_finish_offers_a_game_budget_and_a_surface_maps_switch():
    """Both are in Advanced, in the studio's plain words, exactly as #239 asked for them."""
    out = _run("steps.js", """
      const ctx = { presets: [], engines: [] };
      const html = m.stepBody('finished', { kind: 'character', picture: 'i/k.png', model: 'm/k.glb', finished: null, clips: [] }, ctx);
      const sizes = [...html.matchAll(/<option value="(\\d+)"( selected)?>(\\d+ px)<\\/option>/g)].map((o) => o[1]);
      const surface = html.match(/Surface maps<select data-k="surface">(.*?)<\\/select>/);
      const choices = [...(surface?.[1] || '').matchAll(/value="(\\w+)"( selected)?>([^<]+)</g)].map((o) => [o[1], !!o[2], o[3]]);
      console.log(JSON.stringify({ sizes, choices,
        hint: /Bumps and shine\\. Drop them for a flat, matte look and smaller files, good for phones\\./.test(html),
        sizeHint: /Size of the model's pictures\\. Smaller means smaller files; 512 suits a phone\\./.test(html) }));""")
    assert out["sizes"] == ["512", "1024", "2048", "4096"]
    assert out["choices"] == [["keep", True, "Keep"], ["drop", False, "Drop"]]
    assert out["hint"] is True
    assert out["sizeHint"] is True


@needs_node
def test_the_texture_size_hint_is_plain_words():
    out = _run("steps.js", """
      const ctx = { presets: [], engines: [] };
      const html = m.stepBody('finished', { kind: 'character', picture: 'i/k.png', model: 'm/k.glb', finished: null, clips: [] }, ctx);
      console.log(JSON.stringify({ plain: /Size of the model's pictures\\. Smaller means smaller files; 512 suits a phone\\./.test(html),
        shader: /metallic|normal map|albedo|atlas/i.test(html) }));""")
    assert out == {"plain": True, "shader": False}


@needs_node
def test_the_finish_texture_choices_become_settings_with_one_size_for_every_map():
    out = _run("steps.js", """console.log(JSON.stringify([
      m.textureSettings({ texture: 512, surface: 'drop' }),
      m.textureSettings({ texture: 2048, surface: 'keep' }),
      m.textureSettings({})]));""")
    assert out[0] == {"texture_size": 512, "drop_surface_maps": True}
    assert out[1] == {"texture_size": 2048, "drop_surface_maps": False}
    assert out[2] == {"texture_size": 2048, "drop_surface_maps": False}


@needs_node
def test_finish_offers_the_edge_fade_switch_on_by_default_only_with_a_picture():
    out = _run("steps.js", """
      const ctx = { presets: [], engines: [] };
      const asset = (picture) => ({ kind: 'character', picture, model: 'm/k.glb', finished: null, clips: [] });
      console.log(JSON.stringify([asset('i/k.png'), asset(null)].map((a) => m.stepBody('finished', a, ctx))
        .map((html) => (html.match(/<input type="checkbox" data-k="edgefade"( checked)?>/) || [null, null]).map(Boolean))));""")
    assert out == [[True, True], [False, False]]


@needs_node
def test_finish_offers_the_nudge_switch_on_by_default_only_with_a_picture():
    out = _run("steps.js", """
      const ctx = { presets: [], engines: [] };
      const asset = (picture) => ({ kind: 'character', picture, model: 'm/k.glb', finished: null, clips: [] });
      console.log(JSON.stringify([asset('i/k.png'), asset(null)].map((a) => m.stepBody('finished', a, ctx))
        .map((html) => (html.match(/<input type="checkbox" data-k="nudge"( checked)?>/) || [null, null]).map(Boolean))));""")
    assert out == [[True, True], [False, False]]


@needs_node
def test_the_raw_model_stays_viewable_after_later_steps():
    finished = {**KNIGHT, "rigged": None, "clips": [], "stage": "finished"}
    raw_only = {**KNIGHT, "finished": None, "rigged": None, "clips": [], "stage": "model"}
    out = _run("library.js", f"""
      const cases = {json.dumps([KNIGHT, finished, raw_only, SHEET])};
      console.log(JSON.stringify(cases.map((a) => ['model', 'finished', 'rigged'].map((s) => m.canViewStep(a, s)))));""")
    assert out == [
        [True, True, False],     # rigged: raw and finished both viewable; the rig is already on screen
        [True, False, False],    # finished: the raw model is one click away
        [False, False, False],   # raw only: it is already what the viewer shows
        [False, False, False],   # a prop set shows its props
    ]


@needs_node
def test_model_stats_read_as_short_rows():
    out = _run("library.js", """console.log(JSON.stringify({
        rigged: m.statsRows({triangles: 19981, vertices: 23130, materials: 1, bones: 52, moves: ['idle', 'walk'],
                             bytes: 4.6 * 1024 ** 2,
                             textures: [{width: 2048, height: 2048}, {width: 2048, height: 2048}, {width: 1024, height: 1024}]}),
        plain: m.statsRows({triangles: 3, vertices: 3, materials: 0, bones: 0, moves: [], bytes: 2048,
                            textures: [{width: null, height: null}]}),
        none: m.statsRows(null),
      }));""")
    assert out["rigged"] == [["Triangles", "19,981"], ["Vertices", "23,130"],
                             ["Textures", "2 × 2048², 1 × 1024²"], ["Bones", "52"], ["Moves", "2"],
                             ["File size", "5 MB"]]
    assert out["plain"] == [["Triangles", "3"], ["Vertices", "3"], ["Textures", "1"], ["File size", "2 KB"]]
    assert out["none"] == []


@needs_node
def test_show_in_folder_is_offered_only_on_the_studios_own_machine():
    out = _run("library.js", """console.log(JSON.stringify(
        ['localhost', '127.0.0.1', '[::1]', '100.64.1.2', 'my-mac.local'].map(m.canReveal)));""")
    assert out == [True, True, True, False, False]


@needs_node
def test_a_picture_on_the_clipboard_becomes_a_named_file_and_anything_else_is_ignored():
    out = _run("create.js", """
      const file = (name, type) => new File(['x'], name, { type });
      const named = m.pastedPicture({ files: [file('image.png', 'image/png')] });
      const unnamed = m.pastedPicture({ files: [file('', 'image/jpeg')] }, () => 5);
      console.log(JSON.stringify({
        named: named.name, unnamed: [unnamed.name, unnamed.type],
        gif: m.pastedPicture({ files: [file('a.gif', 'image/gif')] }),
        text: m.pastedPicture({ files: [] }), none: m.pastedPicture(null),
        second: m.pastedPicture({ files: [file('notes.txt', 'text/plain'), file('', 'image/webp')] }, () => 9).name }));""")
    assert out == {"named": "image.png", "unnamed": ["pasted-5.jpg", "image/jpeg"], "gif": None,
                   "text": None, "none": None, "second": "pasted-9.webp"}


@needs_node
def test_a_picture_file_size_reads_in_bytes_kilobytes_or_megabytes():
    out = _run("create.js", """
      console.log(JSON.stringify([0, 500, 2048, 1048575, 3145728].map(m.fileSizeText)));""")
    assert out == ["0 B", "500 B", "2 KB", "1023 KB", "3.0 MB"]


@needs_node
def test_closing_a_sheet_from_outside_runs_its_own_clean_up():
    """2026-10-19 (#141): Create's paste listener outlived a sheet closed by a Library click,
    because closeSheet only removed the element. A sheet's clean-up now always runs."""
    out = _run("pages.js", """
      const calls = [];
      const el = { onSheetClose: () => calls.push('clean'), remove: () => calls.push('remove') };
      m.closeSheet({ querySelector: () => el });
      m.closeSheet({ querySelector: () => ({ remove: () => calls.push('plain') }) });
      m.closeSheet({ querySelector: () => null });
      console.log(JSON.stringify(calls));""")
    assert out == ["clean", "remove", "plain"]


@needs_node
def test_without_blender_finish_says_so_before_anyone_clicks():
    """2026-10-19's first site report: Finish was offered on a Mac with no Blender, and failed."""
    out = _run("steps.js", """
      const model = { kind: 'character', model: 'm/k.glb', picture: 'images/k.png', props: [], clips: [] };
      const sheet = { kind: 'prop set', model: 'm/sheet.glb', props: [], clips: [] };
      const ctx = (ready) => ({ presets: [], engines: [], blenderReady: ready });
      console.log(JSON.stringify([m.stepBody('finished', model, ctx(false)), m.stepBody('finished', sheet, ctx(false)),
                                  m.stepBody('finished', model, ctx(true)), m.stepBody('finished', model, { presets: [], engines: [] })]));""")
    missing, sheet, ready, unknown = out
    assert "needs Blender" in missing and "blender.org" in missing and 'data-run="finished"' not in missing
    assert sheet.startswith("<p") and "Splitting into props" in sheet
    assert 'data-run="finished"' in ready and 'data-run="finished"' in unknown


@needs_node
def test_the_in_place_switch_follows_the_move_you_pick():
    """Loops stay put and one-offs travel, so the switch has to bring each move's own answer."""
    out = _run("steps.js", """
      const presets = [{ id: 'walk', label: 'Walk', in_place: true },
                       { id: 'jump', label: 'Jump', in_place: false }];
      const html = m.stepBody('animated', { kind: 'character', rigged: 'a/k_rigged.glb', clips: [] },
                              { presets });
      console.log(JSON.stringify({
        has: html.includes('data-k="inplace"'),
        checked: /data-k="inplace" checked/.test(html),
        chips: [...html.matchAll(/data-preset="([a-z_]+)" data-in-place="([01])"/g)].map((r) => [r[1], r[2]]) }));""")
    assert out == {"has": True, "checked": True, "chips": [["walk", "1"], ["jump", "0"]]}


@needs_node
def test_the_speed_slider_starts_at_the_move_s_own_speed():
    """Hook and Jab ship at 1.3x, but the slider always said 1 and sent 1, so the studio played
    them slow while agents got 1.3x (review, 2026-11-10). Each chip carries its speed."""
    out = _run("steps.js", """
      const presets = [{ id: 'punch', label: 'Hook', speed: 1.3 },
                       { id: 'walk', label: 'Walk', in_place: true }];
      const html = m.stepBody('animated', { kind: 'character', rigged: 'a/k_rigged.glb', clips: [] },
                              { presets });
      console.log(JSON.stringify({
        slider: (html.match(/data-k="speed"[^>]*value="([0-9.]+)"/) || [])[1],
        shown: (html.match(/data-o="speed">([^<]+)</) || [])[1],
        chips: [...html.matchAll(/data-preset="([a-z_]+)"[^>]*data-speed="([0-9.]+)"/g)].map((r) => [r[1], r[2]]) }));""")
    assert out == {"slider": "1.3", "shown": "1.30×", "chips": [["punch", "1.3"], ["walk", "1"]]}


@needs_node
def test_steps_panel_runs_go_through_a_chain_so_a_reload_picks_them_up():
    out = _run("steps.js", f"""
      const knight = {json.dumps(KNIGHT)}, sheet = {json.dumps(SHEET)};
      const s = {{ backend: 'pixal3d', detail: {{ faces: 32000, hero: true }}, photo: true, edgeFade: true, nudge: false,
                   texture: 2048, preset: 'walk', speed: 1.2, spread: 5, inPlace: true, rigSource: 'finished' }};
      const plans = {{ model: m.chainPlan('model', knight, s), finished: m.chainPlan('finished', knight, s),
        rigged: m.chainPlan('rigged', knight, s), rawRig: m.chainPlan('rigged', knight, {{ ...s, rigSource: 'model' }}),
        animated: m.chainPlan('animated', knight, s), split: m.chainPlan('finished', sheet, s),
        noPicture: m.chainPlan('finished', {{ ...knight, picture: null }}, s) }};
      delete plans.model.modelSeed;
      console.log(JSON.stringify(plans));""")
    assert out["finished"]["steps"] == ["finished"]
    assert out["finished"]["made"] == {"picture": "images/k/k.png", "model": "a/k.glb"}
    assert out["finished"]["finishSettings"] == {"faces": 32000, "hero": True, "skip_photo": False,
                                                 "skip_edge_fade": False, "skip_nudge": True, "texture_size": 2048,
                                                 "drop_surface_maps": False}
    assert out["model"]["steps"] == ["model"] and out["model"]["engine"] == "pixal3d"
    assert out["rigged"]["made"]["finished"] == "finish/k/k_40k.glb" and "model" not in out["rigged"]["made"]
    assert out["rawRig"]["made"]["model"] == "a/k.glb" and "finished" not in out["rawRig"]["made"]
    assert out["animated"]["firstMove"] == "walk"
    assert out["animated"]["moveSettings"] == {"speed": 1.2, "arm_spread": 5, "in_place": True}
    assert out["split"]["steps"] == ["split"]
    assert out["noPicture"] is None   # the chain's Finish needs a picture: the card handles that case


@needs_node
def test_a_plan_s_files_and_settings_travel_to_the_server():
    out = _run("create.js", """
      const form = m.planForm({ description: 'k', steps: ['finished'], finishSettings: { hero: true },
        moveSettings: { speed: 2 } }, { model: 'a/k.glb' });
      console.log(JSON.stringify(Object.fromEntries([...form.entries()])));""")
    assert json.loads(out["finish_settings"]) == {"hero": True}
    assert json.loads(out["move_settings"]) == {"speed": 2}
    assert json.loads(out["made"]) == {"model": "a/k.glb"}


@needs_node
def test_hero_card_shows_for_characters_and_models_and_says_why_when_it_cannot_run():
    out = _run("steps.js", """
      const base = { picture: 'images/e/e.png', model: 'e__pixal3d__1/e.glb', finished: null };
      const off = (a) => { const html = m.heroCard(a); return html.includes('hero-card off') && !html.includes('data-run') ? html : false; };
      console.log(JSON.stringify({
        model: m.heroCard({ ...base, kind: 'model' }).includes('Finish as a Hero'),
        finishedChar: m.heroCard({ ...base, kind: 'character', finished: 'finish/x/e_20k.glb' }).includes('Make a Hero version'),
        alreadyHero: m.heroCard({ ...base, kind: 'character', finished: 'finish/x/e_hero.glb' }),
        prop: m.heroCard({ ...base, kind: 'prop' }), sheet: m.heroCard({ ...base, kind: 'prop set' }),
        notBuilt: m.heroCard({ ...base, kind: 'model', model: null }),
        trellis: off({ ...base, kind: 'model', model: 'e__trellis__1/e.glb' }),
        noPicture: off({ ...base, kind: 'model', picture: null }) }));""")
    assert {k: v for k, v in out.items() if k not in ("trellis", "noPicture")} == {
        "model": True, "finishedChar": True, "alreadyHero": "", "prop": "", "sheet": "", "notBuilt": ""}
    assert "Pixal3D" in out["trellis"]          # greyed out with the reason, never just gone
    assert "picture" in out["noPicture"]


@needs_node
def test_finish_detail_offers_hero_only_where_it_can_run_and_its_hint_follows_the_choice():
    out = _run("steps.js", """
      const ctx = { blenderReady: true, engines: [], presets: [] };
      const a = { kind: 'character', picture: 'i/k.png', model: 'm/k__pixal3d__1/k.glb', finished: null, clips: [] };
      const option = (html) => html.match(/<option value="hero"[^>]*>/)[0];
      const html = m.stepBody('finished', a, ctx);
      console.log(JSON.stringify({
        ok: option(html), trellis: option(m.stepBody('finished', { ...a, model: 'm/k__trellis__1/k.glb' }, ctx)),
        // the Detail menu shows and hides its own hint, never the Hero card's button above it
        heroButtons: (html.match(/data-hero[ >]/g) || []).length, hints: (html.match(/data-hero-hint/g) || []).length }));""")
    assert "disabled" not in out["ok"] and "disabled" in out["trellis"]
    assert out["heroButtons"] == 1 and out["hints"] == 1


@needs_node
def test_fix_a_spot_works_on_the_finished_model_even_once_rigged():
    out = _run("library.js", f"""
      const k = {json.dumps(KNIGHT)}, unrigged = {{ ...k, rigged: null, clips: [] }}, raw = {{ ...k, finished: null, rigged: null }};
      console.log(JSON.stringify({{
        riggedLatest: m.canFixShown(k), riggedViaView: m.canFixShown(k, {{ step: 'finished' }}),
        rawStep: m.canFixShown(k, {{ step: 'model' }}), pictures: m.canFixShown(unrigged, {{ pictures: true }}),
        unrigged: m.canFixShown(unrigged), notFinished: m.canFixShown(raw, {{ step: 'finished' }}),
        noteRigged: m.fixBlockedNote(k), noteRaw: m.fixBlockedNote(raw) }}));""")
    assert out["riggedViaView"] and out["unrigged"]
    assert not any(out[k] for k in ("riggedLatest", "rawStep", "pictures", "notFinished"))
    assert "View on the Finished step" in out["noteRigged"] and "Finish this one first" in out["noteRaw"]


@needs_node
def test_create_offers_hero_face_only_where_it_can_run():
    out = _run("create.js", """
      const s = (o) => ({ want: 'character', have: 'idea', hero: true, ...o });
      const steps = ['picture', 'model', 'finished'];
      console.log(JSON.stringify({
        offered: m.heroChoice(s({}), steps, true).includes('Hero face'),
        notForProps: m.heroChoice(s({ want: 'prop' }), steps, true), notStoppedEarly: m.heroChoice(s({}), ['picture', 'model'], true),
        greyedOnTrellis: m.heroChoice(s({}), steps, false).includes('disabled'),
        wanted: m.heroWanted(s({}), steps, true), notOnTrellis: m.heroWanted(s({}), steps, false),
        notWhenQuick: m.heroWanted(s({ hero: false }), steps, true), notFromAModel: m.heroWanted(s({ have: 'model' }), ['finished'], true) }));""")
    assert out == {"offered": True, "notForProps": "", "notStoppedEarly": "", "greyedOnTrellis": True,
                   "wanted": True, "notOnTrellis": False, "notWhenQuick": False, "notFromAModel": False}


GUIDE_PAGE = "https://assetfurnace.com/blog/how-to-use-assetfurnace"


@needs_node
def test_the_full_guide_is_one_address_the_studio_shares():
    assert _run("plan.js", "console.log(JSON.stringify(m.FULL_GUIDE));") == GUIDE_PAGE


def test_how_to_use_tips_and_about_all_link_the_full_guide():
    studio = REPO / "viewer" / "studio"
    pages, create = (studio / "pages.js").read_text(encoding="utf-8"), (studio / "create.js").read_text(encoding="utf-8")
    guide_sheet = pages.split("export function openGuide")[1].split("\n}\n")[0]
    about = pages.split("<h3>Find us</h3>")[1].split("</div>")[0]
    tips = create.split('class="tipsbox"')[1].split("</div>")[0]
    for where, text in (("How to use", guide_sheet), ("About", about), ("Tips", tips)):
        assert "FULL_GUIDE" in text, f"{where} does not link the full guide"


@needs_node
def test_copy_details_copies_what_the_server_scrubbed_and_nothing_if_it_cannot():
    out = _run("jobs.js", """
      const sent = [], copied = [];
      const clipboard = { writeText: async (t) => copied.push(t) };
      const ok = (text) => async (url, init) => { sent.push([url, JSON.parse(init.body)]);
        return { ok: true, json: async () => ({ text }) }; };
      const down = async () => ({ ok: false, json: async () => ({}) });
      const first = await m.copyDetails('Finish failed', '/Users/ada/x.log\\n' + 'y'.repeat(40000), { send: ok('~/x.log'), clipboard });
      const second = await m.copyDetails('', 'C:\\\\Users\\\\ada', { send: down, clipboard });
      await m.copyDetails('', '', { send: ok('z'), clipboard });
      console.log(JSON.stringify({ first, second, copied, url: sent[0][0], size: sent[0][1].details.length,
                                   fallback: sent[1][1].message }));""")
    assert out["first"] is True and out["second"] is False
    assert out["copied"] == ["~/x.log", "z"]          # the server's text, never the raw log
    assert out["url"] == "/api/bug-report" and out["size"] == 30000
    assert out["fallback"] == "A step failed"         # the server refuses an empty message


@needs_node
def test_create_takes_each_picture_engines_own_size_and_steps():
    """Flux: 1024 and 4 steps for a 3D source, 8 when the picture is the end product. Qwen: 768/8."""
    flux = {"id": "flux", "defaults": {"width": 1024, "steps": 4}, "picture_only_steps": 8}
    qwen = {"id": "qwen", "defaults": {"width": 768, "steps": 8}, "picture_only_steps": None}
    out = _run("create.js", f"""
      const flux = {json.dumps(flux)}, qwen = {json.dumps(qwen)};
      const form = m.planForm({{ steps: ['picture'], pictureEngine: 'qwen' }});
      console.log(JSON.stringify([m.pictureDefaults(flux), m.pictureDefaults(flux, true), m.pictureDefaults(qwen, true),
        m.pictureDefaults(null), form.get('picture_engine'), m.planForm({{ steps: ['picture'] }}).get('picture_engine')]));""")
    assert out == [{"size": 1024, "steps": 4}, {"size": 1024, "steps": 8}, {"size": 768, "steps": 8},
                   {"size": 1024, "steps": 8}, "qwen", None]


@needs_node
def test_create_offers_your_own_back_only_where_pixal3d_can_use_it():
    out = _run("create.js", """
      const fb = { ready: false, shape_ready: true };
      const shown = (s, f = fb, steps = ['model', 'finished']) => m.backSlotShown(s, f, steps);
      const form = m.planForm({ steps: ['model'], backFile: new File(['x'], 'b.png') });
      console.log(JSON.stringify([
        shown({ have: 'picture', want: 'prop', engine: 'pixal3d' }),
        shown({ have: 'idea', want: 'prop', engine: 'pixal3d' }),
        shown({ have: 'picture', want: 'prop', engine: 'trellis' }),
        shown({ have: 'picture', want: 'set', engine: 'pixal3d' }),
        shown({ have: 'picture', want: 'prop', engine: 'pixal3d' }, { shape_ready: false }),
        shown({ have: 'picture', want: 'prop', engine: 'pixal3d' }, fb, ['picture']),
        form.get('back_file')?.name ?? null, m.planForm({ steps: ['model'] }).get('back_file')]));""")
    # no picture engine needed (ready: false): your back needs no drawing
    assert out == [True, False, False, False, False, False, "b.png", None]


@needs_node
def test_draw_the_back_again_shows_for_a_front_and_plans_a_one_step_back_run():
    out = _run("steps.js", """
      const ctx = { frontBack: { ready: true } };
      const withBack = { picture: 'images/a/a.png', back: 'images/a/a__back.png', kind: 'character' };
      const plan = m.chainPlan('back', withBack, { change: 'a red cloak' });
      console.log(JSON.stringify({
        again: m.backRedo(withBack, ctx).includes('Draw the back again'),
        first: m.backRedo({ ...withBack, back: null }, ctx).includes('Draw a back picture'),
        none: m.backRedo({ ...withBack, back: null }, { frontBack: { ready: false } }),
        sheet: m.backRedo({ ...withBack, kind: 'prop set' }, ctx),
        steps: plan.steps, made: plan.made, change: plan.backSettings.instruction, seeded: Number.isInteger(plan.backSettings.seed),
        plain: 'instruction' in m.chainPlan('back', withBack, { change: '' }).backSettings }));""")
    assert out == {"again": True, "first": True, "none": "", "sheet": "", "steps": ["back"],
                   "made": {"picture": "images/a/a.png"}, "change": "a red cloak", "seeded": True, "plain": False}


@needs_node
def test_the_back_brush_shows_with_a_back_and_any_engine_and_maps_strokes_to_the_picture():
    """Both engines repaint (2026-10-30: the brush and the back redraw must work on Flux AND Qwen)."""
    out = _run("steps.js", """
      const both = { pictureEngines: [{ id: 'flux', label: 'FLUX', installed: true }, { id: 'qwen', label: 'Qwen', installed: true }] };
      const qwen = { pictureEngines: [{ id: 'qwen', installed: true }] };
      const asset = { picture: 'images/a/a.png', back: 'images/a/a__back.png' };
      console.log(JSON.stringify([
        m.backBrush(asset, qwen).includes('Fix part of the back'),
        m.backBrush({ ...asset, back: null }, qwen),
        m.backBrush(asset, { pictureEngines: [] }),
        m.backBrush(asset, qwen).includes('data-brushengine'),        // one engine: nothing to choose
        m.backBrush(asset, both).includes('data-brushengine'),
        m.backRedo(asset, both).includes('data-backengine'),
        m.chainPlan('back', asset, { change: '', backEngine: 'qwen' }).backSettings.engine]));""")
    assert out == [True, "", "", False, True, True, "qwen"]
    point = _run("brush.js", "console.log(JSON.stringify(m.toPicture(100, 50, { w: 400, h: 400 }, { w: 1024, h: 1024 })));")
    assert point == [256, 128]


@needs_node
def test_the_brush_form_is_what_the_server_reads():
    out = _run("brush.js", """
      const form = m.brushForm('images/a/a__back.png', 'a red satchel', new Blob(['x']), 7);
      console.log(JSON.stringify([form.get('picture'), form.get('instruction'), form.get('seed'), form.get('mask').name]));""")
    assert out == ["images/a/a__back.png", "a red satchel", "7", "mask.png"]



@needs_node
def test_the_brush_form_names_an_engine_only_when_one_was_chosen():
    out = _run("brush.js", """
      const chosen = m.brushForm('b.png', 'x', new Blob(['x']), 1, 'qwen');
      const same = m.brushForm('b.png', 'x', new Blob(['x']), 1);
      console.log(JSON.stringify([chosen.get('engine'), same.get('engine')]));""")
    assert out == ["qwen", None]


@needs_node
def test_back_versions_show_the_one_in_use_and_offer_use_and_delete_on_the_kept_ones():
    out = _run("steps.js", """
      const asset = { picture: 'images/a/a.png', back: 'images/a/a__back.png' };
      const url = (f) => '/output/' + f;
      const payload = { current: { file: 'images/a/a__back.png', note: 'Brushed: a <strap>' },
                        versions: [{ file: 'images/a/a__back_prev_1.png', note: 'Drawn' }] };
      const html = m.versionsList(payload, url, 7);
      console.log(JSON.stringify([
        m.backVersions(asset).includes('Back versions'), m.backVersions({ ...asset, back: null }),
        html.includes('/output/images/a/a__back.png?v=7'), html.includes('a &lt;strap&gt;'),
        (html.match(/data-use/g) || []).length, (html.match(/data-delete/g) || []).length,
        html.includes('data-file="images/a/a__back_prev_1.png"'),
        m.versionsList({ ...payload, versions: [] }, url).includes('No other versions kept')]));""")
    assert out == [True, "", True, True, 1, 1, True, True]   # the one in use has no Use or Delete


@needs_node
def test_the_brush_picture_fits_the_big_view_whole_and_never_past_its_own_size():
    """Painting happens over the big view now (2026-10-30: people reached for it, not the panel)."""
    out = _run("brush.js", """console.log(JSON.stringify([
      m.fitSize({ w: 1024, h: 1024 }, { w: 900, h: 600 }),     // tall room limit: the height
      m.fitSize({ w: 1024, h: 512 }, { w: 400, h: 900 }),      // narrow room: the width
      m.fitSize({ w: 300, h: 200 }, { w: 2000, h: 2000 })]));""")  # small picture: its own size
    assert out == [{"w": 600, "h": 600}, {"w": 400, "h": 200}, {"w": 300, "h": 200}]
    hint = _run("steps.js", """console.log(JSON.stringify(m.backBrush({ picture: 'a.png', back: 'a__back.png' },
      { pictureEngines: [{ id: 'flux', installed: true }] }).includes('Paint on the picture in the big view')));""")
    assert hint is True


@needs_node
def test_the_picture_brush_shows_only_until_a_model_is_made_and_warns_about_the_back():
    """Fix the picture before building, not after (user, 2026-10-30): a model needs its picture as it was."""
    out = _run("steps.js", """
      const ctx = { pictureEngines: [{ id: 'flux', installed: true }] };
      const fresh = { picture: 'images/a/a.png', back: null, model: null };
      const body = m.stepBody('picture', { ...fresh, prompt: 'an orc' }, { ...ctx, engines: [] });
      console.log(JSON.stringify([
        m.frontBrush(fresh, ctx).includes('Fix part of the picture'),
        m.frontBrush(fresh, ctx).includes('data-brush="front"'),
        m.frontBrush(fresh, ctx).includes('back is not changed'),
        m.frontBrush({ ...fresh, back: 'images/a/a__back.png' }, ctx).includes('back is not changed'),
        m.frontBrush({ ...fresh, model: 'x/a.glb' }, ctx),
        m.frontBrush(fresh, { pictureEngines: [] }),
        body.includes('Fix part of the picture')]));""")
    assert out == [True, True, False, True, "", "", True]


@needs_node
def test_every_back_version_thumbnail_can_be_shown_big():
    """Clicking a version did nothing; people expect to see it (user, 2026-10-30)."""
    out = _run("steps.js", """
      const html = m.versionsList({ current: { file: 'a__back.png' }, versions: [{ file: 'a__back_prev_1.png' }] }, (f) => f, 1);
      console.log(JSON.stringify([html.includes('data-show="a__back.png"'), html.includes('data-show="a__back_prev_1.png"')]));""")
    assert out == [True, True]


@needs_node
def test_the_brush_refuses_a_picture_bigger_than_the_server_takes_before_drawing_it():
    """Two full-size canvases for a huge picture froze the tab (security review 2026-10-31)."""
    out = _run("brush.js", """console.log(JSON.stringify([
      m.tooBig({ w: 4096, h: 4096 }), m.tooBig({ w: 4097, h: 10 }), m.tooBig({ w: 10, h: 20000 }), m.MAX_SIDE]));""")
    fits, wide, tall, limit = out
    assert fits == "" and "4097x10" in wide and "10x20000" in tall
    from viewer import image_api
    assert limit == image_api.MAX_PICTURE_SIDE


@needs_node
def test_the_setup_question_lists_what_comes_down_beyond_the_weights():
    url = (REPO / "viewer" / "components" / "also-fetches.js").as_uri()
    program = f"import * as m from {json.dumps(url)};\n" + """console.log(JSON.stringify([
      m.alsoFetchesLines({ also_fetches: [{ what: 'sd engine', size: '~35 MB', licence: 'MIT', from: 'https://g' }] }),
      m.alsoFetchesLines({})]));"""
    lines, none = json.loads(subprocess.run([NODE, "--input-type=module", "--eval", program], check=True,
                                            capture_output=True, text=True, encoding="utf-8").stdout)
    assert "Also downloads:" in lines and any("sd engine: ~35 MB, MIT" in x and "https://g" in x for x in lines)
    assert none == []


# --- the viewer's model switcher, and Library thumbnails for picture-less models ----------

@needs_node
def test_the_switcher_lists_every_model_the_asset_has():
    out = _run("model-switch.js", """console.log(JSON.stringify({
      full: m.modelChoices({ model: 'a.glb', finished: 'b.glb', rigged: 'c.glb' }).map((c) => [c.step, c.label, c.file]),
      ultra: m.modelChoices({
        model: 'a.glb',
        ultradetail_fast: 'uf.glb',
        ultradetail_fast_painted: 'ufp.glb',
        ultradetail_best: 'ub.glb',
        ultradetail_best_painted: 'ubp.glb',
        ultradetail_best_baked: 'ubb.glb',
        finished: 'b.glb',
      }).map((c) => [c.step, c.label, c.file]),
      rawOnly: m.modelChoices({ model: 'a.glb' }).map((c) => c.step),
      pictureOnly: m.modelChoices({ kind: 'picture', picture: 'p.png' }),
      propSet: m.modelChoices({ kind: 'prop set', model: 'a.glb' }),
      missing: m.modelChoices(null),
    }));""")
    assert out == {
        "full": [["model", "3D model", "a.glb"], ["finished", "Finished", "b.glb"], ["rigged", "Rigged", "c.glb"]],
        "ultra": [
            ["model", "3D model", "a.glb"],
            ["ultradetail_fast", "Ultra Fast", "uf.glb"],
            ["ultradetail_fast_painted", "Ultra Fast Painted", "ufp.glb"],
            ["ultradetail_best", "Ultra Best", "ub.glb"],
            ["ultradetail_best_painted", "Ultra Best Painted", "ubp.glb"],
            ["ultradetail_best_baked", "Ultra Best Baked", "ubb.glb"],
            ["finished", "Finished", "b.glb"],
        ],
        "rawOnly": ["model"],
        "pictureOnly": [],
        "propSet": [],
        "missing": [],
    }


@needs_node
def test_the_switcher_marks_the_model_on_screen():
    out = _run("model-switch.js", """const choices = m.modelChoices({ model: 'a.glb', finished: 'b.glb' });
      console.log(JSON.stringify({
        picked: m.activeChoice(choices, { step: 'model', latest: 'b.glb' }),
        latest: m.activeChoice(choices, { latest: 'b.glb' }),
        picture: m.activeChoice(choices, { latest: null }),
        stale: m.activeChoice(choices, { step: 'rigged', latest: 'b.glb' }),
      }));""")
    assert out == {"picked": "model", "latest": "finished", "picture": None, "stale": None}


@needs_node
def test_a_row_without_a_picture_asks_for_a_model_thumbnail():
    out = _run("model-thumbs.js", """console.log(JSON.stringify({
      finished: m.thumbFile({ picture: null, model: 'a.glb', finished: 'b.glb', rigged: 'c.glb' }),
      raw: m.thumbFile({ picture: null, model: 'a.glb' }),
      rigged: m.thumbFile({ picture: null, rigged: 'c.glb' }),
      pictured: m.thumbFile({ picture: 'p.png', model: 'a.glb' }),
      nothing: m.thumbFile({ picture: null }),
      key: m.thumbKey('b.glb'),
    }));""")
    assert out == {"finished": "b.glb", "raw": "a.glb", "rigged": "c.glb",
                   "pictured": None, "nothing": None, "key": "af-thumb-v1:b.glb"}


@needs_node
def test_the_thumbnail_cache_keeps_the_newest_and_survives_a_blocked_store():
    out = _run("model-thumbs.js", """const store = (() => {
        const map = new Map();
        return { getItem: (k) => map.has(k) ? map.get(k) : null,
                 setItem: (k, v) => map.set(k, v), removeItem: (k) => map.delete(k) };
      })();
      const cache = m.createThumbCache({ storage: store, limit: 2 });
      cache.set('k1', 'one'); cache.set('k2', 'two'); cache.set('k3', 'three');
      const blocked = { getItem() { throw new Error('no'); }, setItem() { throw new Error('no'); },
                        removeItem() { throw new Error('no'); } };
      const stubborn = m.createThumbCache({ storage: blocked });
      stubborn.set('k', 'kept');
      console.log(JSON.stringify({
        evicted: cache.get('k1'), kept: cache.get('k2'), newest: cache.get('k3'),
        persisted: store.getItem('k3'), stubborn: stubborn.get('k'),
      }));""")
    assert out == {"evicted": None, "kept": "two", "newest": "three",
                   "persisted": "three", "stubborn": "kept"}


@needs_node
def test_the_thumbnail_queue_renders_one_at_a_time_and_respects_its_cap():
    out = _run("model-thumbs.js", """const rendered = [], seen = [];
      const queue = m.createThumbQueue({
        cache: m.createThumbCache(), limit: 2, gap: 0, wait: () => Promise.resolve(),
        render: async (file) => { rendered.push(file); return 'data:' + file; },
        onThumb: (item, data) => seen.push([item.id, data]),
      });
      queue.enqueue({ id: 'a', file: 'a.glb' });
      queue.enqueue({ id: 'a', file: 'a.glb' });
      queue.enqueue({ id: 'b', file: 'b.glb' });
      queue.enqueue({ id: 'c', file: 'c.glb' });
      await new Promise((resolve) => setTimeout(resolve, 20));
      const renderedSeen = seen.slice();   // offer() may apply a cached copy again, by design
      const cached = queue.offer({ id: 'a', file: 'a.glb' });
      const over = queue.offer({ id: 'c', file: 'c.glb' });
      console.log(JSON.stringify({ rendered, seen: renderedSeen, cached, over, pending: queue.pending() }));""")
    assert out == {"rendered": ["a.glb", "b.glb"], "seen": [["a", "data:a.glb"], ["b", "data:b.glb"]],
                   "cached": "cached", "over": "wanted", "pending": 1}


@needs_node
def test_a_hidden_tab_renders_nothing_until_it_comes_back():
    out = _run("model-thumbs.js", """let hidden = true; const rendered = [];
      const queue = m.createThumbQueue({
        cache: m.createThumbCache(), gap: 0, wait: () => Promise.resolve(),
        render: async (file) => { rendered.push(file); return 'data:' + file; },
        isHidden: () => hidden,
      });
      queue.enqueue({ id: 'a', file: 'a.glb' });
      await new Promise((resolve) => setTimeout(resolve, 10));
      const whileHidden = rendered.slice();
      hidden = false; queue.resume();
      await new Promise((resolve) => setTimeout(resolve, 10));
      console.log(JSON.stringify({ whileHidden, after: rendered }));""")
    assert out == {"whileHidden": [], "after": ["a.glb"]}


# --- the usage statement: one sentence, in the same words, wherever a person meets it --------

STATEMENT = ("We collect anonymous data to make AssetFurnace better: which steps you run, "
             "whether they work, and what computer you use. Never your pictures, prompts, "
             "files or anything private. Turn it off any time on the About page.")


@needs_node
def test_the_statement_is_one_sentence_and_the_about_page_puts_it_before_the_payload():
    out = _run("pages.js", """
      const html = m.usageSection();
      console.log(JSON.stringify({ statement: m.USAGE_STATEMENT,
        beforePayload: html.indexOf(m.USAGE_STATEMENT.split(":")[0]) < html.indexOf("data-usage-sends"),
        see: html.includes("See exactly what's sent") }));""")
    assert out["statement"] == STATEMENT
    assert out["beforePayload"] is True and out["see"] is True


@needs_node
def test_the_first_start_card_says_the_same_when():
    out = _run("pages.js", """
      const html = m.usageNoticeHtml('https://assetfurnace.com/privacy#usage-counts');
      const text = html.replace(/<[^>]+>/g, '');
      console.log(JSON.stringify({ statement: text.includes(m.USAGE_STATEMENT),
        see: html.includes("See exactly what's sent"), off: html.includes("Turn off") }));""")
    assert out == {"statement": True, "see": True, "off": True}


def _press_on_the_first_start_card(selector: str, saving: str = "works"):
    """Show the real first-start card to a new user, press one button, and say what happened, in order:
    each choice the studio was asked to save (saving takes a moment, as it does on a real server),
    the card going away, the About page opening, and anything a button changes its words to.
    `saving`: "works", "is refused" (the server answers with an error) or "cannot reach the studio"."""
    return _run("pages.js", """
      const log = [];
      const buttons = {};
      const card = { className: '', setAttribute() {}, remove() { log.push('card gone'); }, set innerHTML(html) {},
        querySelector(selector) { return buttons[selector] ??= {
          addEventListener(type, fn) { this.press = fn; }, set textContent(words) { log.push('button says: ' + words); } }; } };
      globalThis.document = { createElement: () => card, body: { append() {} } };
      globalThis.fetch = async (url, init) => {
        if (init?.method !== 'POST') return { ok: true, json: async () => ({ noticed: false, policy: 'https://assetfurnace.com/privacy' }) };
        await new Promise((resolve) => setTimeout(resolve, 5));
        if (SAVING === 'cannot reach the studio') throw new TypeError('Failed to fetch');
        log.push((SAVING === 'works' ? 'saved ' : 'refused ') + init.body);
        return { ok: SAVING === 'works', json: async () => ({}) };
      };
      await m.usageNotice(() => log.push('about'));
      await buttons[SELECTOR].press();
      await new Promise((resolve) => setTimeout(resolve, 30));
      console.log(JSON.stringify(log));""".replace("SELECTOR", json.dumps(selector)).replace("SAVING", json.dumps(saving)))


@needs_node
def test_turn_off_on_the_first_start_card_turns_the_counts_off():
    # It saved {noticed: true}, the flag that lets the daily message go, and left the counts on.
    # About opens after the choice is saved, so its box shows what was chosen.
    assert _press_on_the_first_start_card("[data-about]") == ['saved {"share":false}', "card gone", "about"]


@needs_node
@pytest.mark.parametrize("saving, tried", [
    ("is refused", ['refused {"share":false}']),
    ("cannot reach the studio", []),
])
def test_turn_off_keeps_the_card_when_the_choice_could_not_be_saved(saving, tried):
    # The card went away before the save was known to have worked, and a failed save was
    # swallowed: the counts stayed on behind a card that had just been told to turn them off.
    assert _press_on_the_first_start_card("[data-about]", saving) == [
        *tried, "button says: Could not turn it off. Try again"]


@needs_node
def test_looking_at_what_is_sent_does_not_let_sending_start():
    assert _press_on_the_first_start_card("[data-see]") == ["card gone", "about"]


@needs_node
def test_got_it_on_the_first_start_card_is_the_yes():
    assert _press_on_the_first_start_card("[data-ok]") == ["card gone", 'saved {"noticed":true}']


def test_readme_and_both_installers_say_the_same_sentence():
    """A promise worded four ways is four promises. This one is the same string everywhere."""
    plain = " ".join(STATEMENT.split())
    for path in ("README.md", "install.sh", "install.ps1"):
        # Markdown emphasis and the print calls are layout, not words: take them out.
        text = (REPO / path).read_text(encoding="utf-8")
        flat = " ".join(text.replace("**", "").replace('say "', "").replace('Say "', "")
                        .replace('"', "").split())
        assert plain in flat, path


@needs_node
def test_roblox_lines_put_the_size_first_then_the_worst_check():
    out = _run("library.js", """console.log(JSON.stringify({
        made: m.robloxLines({size_studs: [3.571, 6.404, 1.2], checks: [
          {level: 'pass', text: 'ok'}, {level: 'note', text: 'still'}, {level: 'warn', text: 'careful'},
          {level: 'fail', text: 'no'}]}),
        sizeless: m.robloxLines({size_studs: null, checks: [{level: 'pass', text: 'ok'}]}),
        none: m.robloxLines(null),
        saved: m.robloxLines({size_studs: null, checks: [], folder: 'run/chest_roblox'}),
      }));""")
    assert out["made"] == [{"level": "info", "text": "6.4 studs tall"},
                           {"level": "fail", "text": "no"}, {"level": "warn", "text": "careful"},
                           {"level": "note", "text": "still"}, {"level": "pass", "text": "ok"}]
    assert out["sizeless"] == [{"level": "pass", "text": "ok"}]
    assert out["none"] == []
    assert out["saved"] == [{"level": "info", "text": "Saved next to the model, in chest_roblox"}]
    assert out["saved"] == [{"level": "info", "text": "Saved next to the model, in chest_roblox"}]


@needs_node
def test_the_rig_card_offers_unity_bone_names_and_the_plan_carries_the_choice():
    out = _run("steps.js", f"""
      const knight = {json.dumps({**KNIGHT, "rigged": None, "stage": "finished", "clips": []})};
      const s = {{ rigSource: 'finished' }};
      console.log(JSON.stringify({{
        unity: m.chainPlan('rigged', knight, {{ ...s, boneNames: 'unity' }}),
        numbered: m.chainPlan('rigged', knight, {{ ...s, boneNames: 'numbered' }}) }}));""")
    assert out["unity"]["rigSettings"] == {"bone_names": "unity"}
    assert "rigSettings" not in out["numbered"]


@needs_node
def test_a_plan_s_rig_settings_travel_to_the_server():
    out = _run("create.js", """
      const form = m.planForm({ description: 'k', steps: ['rigged'], rigSettings: { bone_names: 'unity' } },
        { finished: 'finish/k/k_8k.glb' });
      console.log(JSON.stringify(Object.fromEntries([...form.entries()])));""")
    assert json.loads(out["rig_settings"]) == {"bone_names": "unity"}


def test_the_rig_card_has_a_bone_names_choice():
    source = (REPO / "viewer" / "studio" / "steps.js").read_text(encoding="utf-8")
    assert 'data-k="bonenames"' in source and '<option value="unity">Unity Humanoid</option>' in source


@needs_node
def test_studio_views_parse_and_format_hash_routes():
    out = _run("views.js", """
      console.log(JSON.stringify({
        lib: m.parseRoute('#library'),
        create: m.parseRoute('#create'),
        asset: m.parseRoute('#asset=abc123def456'),
        empty: m.parseRoute(''),
        hashes: [m.routeHash('library'), m.routeHash('create'), m.routeHash('workspace', 'abc123')],
      }));""")
    assert out["lib"] == {"view": "library", "assetId": None}
    assert out["create"] == {"view": "create", "assetId": None}
    assert out["asset"] == {"view": "workspace", "assetId": "abc123def456"}
    assert out["empty"] == {"view": None, "assetId": None}
    assert out["hashes"] == ["#library", "#create", "#asset=abc123"]


@needs_node
def test_library_card_meta_summarises_progress_and_tone():
    out = _run("views.js", f"""
      const a = [...{json.dumps([KNIGHT, FOX, SHEET])}, {{ ...{json.dumps(FOX)}, model: 'm.glb', stage: 'model' }}];
      console.log(JSON.stringify(a.map(m.libraryCardMeta)));""")
    assert out[0]["tone"] == "done" and out[0]["stepSummary"] == "6 of 6 steps"
    assert out[1]["tone"] == "picture" and out[1]["stepSummary"] == "1 of 6 steps"
    assert out[2]["tone"] == "done" and out[2]["stepSummary"] == "1 prop"
    assert out[3]["tone"] == "in-progress" and out[3]["stepSummary"] == "3 of 6 steps"
    css = (REPO / "viewer" / "studio" / "studio.css").read_text(encoding="utf-8")
    assert ".status-dot.in-progress" in css and ".status-dot.progress" not in css


def test_library_preview_dialog_elements_exist():
    html = (REPO / "viewer" / "studio.html").read_text(encoding="utf-8")
    for elem_id in ("libraryPreview", "previewTitle", "previewStage", "previewCloseBtn", "previewOpenBtn"):
        assert f'id="{elem_id}"' in html, elem_id


@needs_node
def test_journey_steps_and_default_focus_match_asset_progress():
    pixal_knight = {**KNIGHT, "model": "a/k__pixal3d__.glb", "skins": [{"id": "s1"}]}
    out = _run("views.js", f"""
      const [knight, fox, sheet, pixal] = {json.dumps([KNIGHT, FOX, SHEET, pixal_knight])};
      const kSkins = m.journeySteps(knight).find(s => s.id === 'skins');
      const pSkins = m.journeySteps(pixal).find(s => s.id === 'skins');
      const fSkins = m.journeySteps(fox).find(s => s.id === 'skins');
      console.log(JSON.stringify({{
        knightSteps: m.journeySteps(knight).map(s => [s.id, s.state]),
        knightSkins: [kSkins.available, Boolean(kSkins.blockedReason)],
        pixalSkins: [pSkins.available, pSkins.state, pSkins.blockedReason],
        foxSkins: [fSkins.available, fSkins.blockedReason],
        sheetSteps: m.journeySteps(sheet).map(s => [s.id, s.label]),
        defaults: [m.defaultActiveStep(knight), m.defaultActiveStep(fox), m.defaultActiveStep(sheet)],
        hints: [m.journeyNextHint(knight), m.journeyNextHint(fox)],
      }}));""")
    assert out["knightSteps"] == [["picture", "done"], ["model", "done"], ["paint", "done"], ["finished", "done"], ["parts", "optional"], ["rigged", "done"], ["animated", "done"], ["skins", "later"]]
    assert out["knightSkins"] == [False, True]
    assert out["pixalSkins"] == [True, "done", None]
    assert out["foxSkins"] == [False, "Finish this model first to make skins."]
    assert out["sheetSteps"] == [["picture", "Picture"], ["model", "3D model"], ["finished", "Split props"]]
    assert out["defaults"] == ["animated", "picture", "finished"]
    assert out["hints"] == ["Ready to export", "Next: 3D model"]


@needs_node
def test_split_shape_and_paint_step_states_and_engine_notes():
    out = _run("steps.js", f"""
      const fox = {json.dumps(FOX)};
      const grey = {{ ...fox, model: 'run/fox__pixal3d__.glb', shape_only: true, shape_cache: 'run/fox__pixal3d__.shape.bin' }};
      const pixal = {{ id: 'pixal3d', label: 'Pixal3D', license: 'MIT', supportsSplit: true }};
      const sf3d = {{ id: 'sf3d', label: 'SF3D', license: 'MIT', supportsSplit: false }};
      console.log(JSON.stringify({{
        pixalNote: m.engineModeNote(pixal),
        sf3dNote: m.engineModeNote(sf3d),
        modelHtml: m.stepBody('model', fox, {{ engines: [pixal, sf3d], presets: [] }}),
        paintHtml: m.stepBody('paint', grey, {{ engines: [pixal], presets: [] }}),
      }}));""")
    assert "grey shape" in out["pixalNote"]
    assert "one step" in out["sf3dNote"]
    assert "data-shape-only" in out["modelHtml"]
    assert 'data-run="paint"' in out["paintHtml"] and "Paint this shape" in out["paintHtml"]


@needs_node
def test_finish_step_includes_scannable_detail_cards_and_animate_uses_dropdown():
    out = _run("steps.js", f"""
      const knight = {json.dumps(KNIGHT)};
      const fin = m.stepBody('finished', knight, {{ engines: [], presets: [], blenderReady: true }});
      const anim = m.stepBody('animated', knight, {{ engines: [], presets: [{{ id: 'walk', label: 'Walk', in_place: true, speed: 1 }}], blenderReady: true }});
      console.log(JSON.stringify({{
        hasCards: fin.includes('data-detail-card="10000"') && fin.includes('data-detail-card="20000"') && fin.includes('data-detail-card="40000"') && fin.includes('data-detail-card="full"'),
        hasDropdown: anim.includes('<select data-k="move">'),
        hasMadeMoves: anim.includes('made-moves') && anim.includes('dance'),
      }}));""")
    assert out == {"hasCards": True, "hasDropdown": True, "hasMadeMoves": True}


def test_ultra_detail_panel_lives_in_step_slot_not_export_card():
    html = (REPO / "viewer" / "studio.html").read_text(encoding="utf-8")
    slot = html.split('id="stepUltraSlot"')[1].split('id="stepNextRow"')[0]
    file_card = html.split('id="fileCard"')[1].split('</section>')[0]
    assert 'id="ultraDetailPanel"' in slot
    assert 'id="ultraSculptRow"' in slot and 'id="ultraBakeRow"' in slot
    assert 'id="ultraDetailPanel"' not in file_card
    assert "min Mac" not in html


def test_collapsible_stage_stats_hud_elements_exist():
    html = (REPO / "viewer" / "studio.html").read_text(encoding="utf-8")
    for elem_id in ("stageStats", "stageStatsList", "stageStatsHide", "stageStatsShow"):
        assert f'id="{elem_id}"' in html, elem_id


@needs_node
def test_compare_helpers_clamp_opacity_and_collect_source_pictures_and_targets():
    out = _run("compare.js", f"""
      const k = {json.dumps(KNIGHT)};
      const v2 = {{ ...k, id: 'v2', version: 2, stage: 'finished', rigged: null, finished: 'finish/k/k_10k.glb' }};
      console.log(JSON.stringify({{
        op: [m.overlayOpacity(-10), m.overlayOpacity(45), m.overlayOpacity(150)],
        wipe: [m.wipePercent(0), m.wipePercent(50), m.wipePercent(100)],
        pics: m.sourcePictures({{ ...k, back: 'images/k/k_back.png' }}),
        targets: m.compareTargets(k, [k, v2]).map(t => t.label),
      }}));""")
    assert out["op"] == [0, 0.45, 1]
    assert out["wipe"] == [5, 50, 95]
    assert out["pics"] == {"front": "images/k/k.png", "back": "images/k/k_back.png"}
    assert "3D model" in out["targets"] and "Finished" in out["targets"] and any("v2" in t for t in out["targets"])


def test_split_screen_compare_elements_exist_in_studio_html():
    html = (REPO / "viewer" / "studio.html").read_text(encoding="utf-8")
    for elem_id in ("compareStage", "wipeLayer", "wipeLine", "compareBar", "compareLeft", "compareRight", "compareClose"):
        assert f'id="{elem_id}"' in html, elem_id


def test_unified_export_dialog_elements_exist_in_studio_html():
    html = (REPO / "viewer" / "studio.html").read_text(encoding="utf-8")
    for elem_id in ("exportDialog", "exportModelSelect", "exportFilename", "exportMoveTip", "exportPrintTip", "download", "robloxBtn", "printGoBtn", "revealBtn", "copyPathBtn"):
        assert f'id="{elem_id}"' in html, elem_id


def test_create_sheet_uses_full_width_without_stale_rails():
    css = (REPO / "viewer" / "studio" / "studio.css").read_text(encoding="utf-8")
    assert "body.is-create .studio { grid-template-columns: minmax(0, 1fr); }" in css
    assert "body.is-create .journey, body.is-create .side { display: none; }" in css


def test_open_file_and_library_return_clear_compare_and_overlay_state():
    app = (REPO / "viewer" / "studio" / "app.js").read_text(encoding="utf-8")
    lib_fn = app.split("function showLibraryView()")[1].split("}")[0]
    open_fn = app.split("function openFile(file)")[1].split("if (!isModelFile")[0]
    assert "stopCompare()" in lib_fn and "clearPictureOverlay()" in lib_fn
    assert "stopCompare()" in open_fn and "clearPictureOverlay()" in open_fn
    assert "$('journeySteps').innerHTML = ''" in open_fn and "$('stageBanner').hidden = true" in open_fn


@needs_node
def test_family_version_pills_sorts_siblings_and_marks_main_and_current():
    out = _run("views.js", """
      const v2 = { id: 'b', family: 'fam', version: 2, main: true, stage: 'finished', clips: [], props: [] };
      const v1 = { id: 'a', family: 'fam', version: 1, main: false, stage: 'model', clips: [], props: [] };
      const lone = { id: 'c', family: 'other', version: 1, main: false, stage: 'model', clips: [], props: [] };
      console.log(JSON.stringify({
        pair: m.familyVersionPills(v2, [v2, v1, lone]),
        lone: m.familyVersionPills(lone, [v2, v1, lone]),
      }));""")
    assert [p["label"] for p in out["pair"]] == ["v1", "v2 ★"]
    assert [p["current"] for p in out["pair"]] == [False, True]
    assert out["lone"] == []


@needs_node
def test_create_library_picture_choices_deduplicates_and_skips_hidden():
    out = _run("create.js", """
      const items = [
        { id: '1', name: 'Knight', picture: 'images/k/k.png', hidden: false },
        { id: '2', name: 'Knight v2', picture: 'images/k/k.png', hidden: false },
        { id: '3', name: 'Hidden', picture: 'images/h/h.png', hidden: true },
        { id: '4', name: 'No pic', picture: null, hidden: false },
        { id: '5', name: 'Fox', picture: 'images/f/f.png', hidden: false },
      ];
      console.log(JSON.stringify(m.libraryPictureChoices(items).map(x => x.id)));""")
    assert out == ["1", "5"]


def test_exiting_compare_restores_active_model():
    app = (REPO / "viewer" / "studio" / "app.js").read_text(encoding="utf-8")
    assert "function stopCompare({ restore = false } = {})" in app
    assert "$('compareClose').addEventListener('click', () => stopCompare({ restore: true }))" in app


@needs_node
def test_model_step_surfaces_engine_picker_and_setup_link():
    out = _run("steps.js", f"""
      const fox = {json.dumps(FOX)};
      const html = m.stepBody('model', fox, {{ engines: [{{ id: 'pixal3d', label: 'Pixal3D', license: 'MIT' }}], presets: [] }});
      console.log(JSON.stringify({{
        directSelect: html.includes('<select data-k="engine">') && !html.includes('<details class="adv"><summary>Advanced</summary>'),
        setupLink: html.includes('./setup.html'),
      }}));""")
    assert out == {"directSelect": True, "setupLink": True}


@needs_node
def test_build_model_form_sends_back_image_only_for_pixal3d():
    out = _run("steps.js", """
      globalThis.fetch = async (u) => ({ ok: true, blob: async () => new Blob([u], { type: 'image/png' }) });
      const asset = { picture: 'images/fox/front.png', back: 'images/fox/back.png' };
      const ctx = { url: (p) => '/files/' + p };
      const pixShape = await m.buildModelForm(asset, ctx, 'pixal3d', { shapeOnly: true });
      const pixPaint = await m.buildModelForm(asset, ctx, 'pixal3d', { paintFrom: 'output/fox/fox.shape.bin' });
      const trellisShape = await m.buildModelForm(asset, ctx, 'trellis', { shapeOnly: true });
      console.log(JSON.stringify({
        pixShapeBack: pixShape.has('back'),
        pixPaintBack: pixPaint.has('back'),
        trellisBack: trellisShape.has('back'),
        pixPaintSettings: JSON.parse(pixPaint.get('settings')),
      }));""")
    assert out["pixShapeBack"] is True
    assert out["pixPaintBack"] is True
    assert out["trellisBack"] is False
    assert out["pixPaintSettings"]["paint_from"] == "output/fox/fox.shape.bin"


def test_clay_view_resets_when_leaving_3d_shape_or_reopening():
    app = (REPO / "viewer" / "studio" / "app.js").read_text(encoding="utf-8")
    show_fn = app.split("function show(asset")[1].split("function closeLibraryPreview")[0]
    show_step_fn = app.split("function showStep(asset, stepId)")[1].split("function updateExportHints")[0]
    open_fn = app.split("function openFile(file)")[1].split("if (!isModelFile")[0]
    anim_branch = app.split("if (stepId === 'animated'")[1].split("const file = stepFile")[0]
    assert "viewer.setTool('clay', activeStep === 'model')" in show_fn
    assert "viewer.setTool('clay', false)" in show_step_fn
    assert "viewer.setTool('clay', false)" in open_fn
    assert "viewer.setTool('clay', false)" in anim_branch


def test_stage_banner_flows_inside_hud_without_overlapping_title():
    html = (REPO / "viewer" / "studio.html").read_text(encoding="utf-8")
    css = (REPO / "viewer" / "studio" / "studio.css").read_text(encoding="utf-8")
    hud_block = html.split('<div class="hud tl">')[1].split('<div class="model-switch"')[0]
    assert 'id="stageBanner"' in hud_block
    banner_rule = css.split(".stage-banner {")[1].split("}")[0]
    assert "position: absolute" not in banner_rule


@needs_node
def test_clicking_previously_opened_asset_from_library_reopens_workspace():
    out = _run("views.js", """
      const a = { id: 'a' }, b = { id: 'b' };
      console.log(JSON.stringify({
        reopenFromLibrary: m.shouldOpenFromLibrary(a, { current: a, viewingMaking: false, activeView: 'library' }),
        sameInWorkspace: m.shouldOpenFromLibrary(a, { current: a, viewingMaking: false, activeView: 'workspace' }),
        otherInWorkspace: m.shouldOpenFromLibrary(b, { current: a, viewingMaking: false, activeView: 'workspace' }),
        fromMaking: m.shouldOpenFromLibrary(a, { current: a, viewingMaking: true, activeView: 'workspace' }),
      }));""")
    assert out == {
        "reopenFromLibrary": True,
        "sameInWorkspace": False,
        "otherInWorkspace": True,
        "fromMaking": True,
    }
    app = (REPO / "viewer" / "studio" / "app.js").read_text(encoding="utf-8")
    assert "let activeView =" in app
    assert "viewMode" not in app
    assert "if (shouldOpenFromLibrary(asset, { current, viewingMaking, activeView })) show(asset);" in app


@needs_node
def test_grey_shape_gates_finish_until_painted():
    views_url = (REPO / "viewer" / "studio" / "views.js").as_uri()
    out = _run("steps.js", f"""
      const views = await import({json.dumps(views_url)});
      const grey = {{ id: 'g', kind: 'character', picture: 'p.png', model: 'g__pixal3d__.glb', shape_only: true, shape_cache: 'g.shape.bin', finished: null, rigged: null, clips: [], props: [] }};
      const body = m.stepBody('finished', grey, {{ engines: [], presets: [] }});
      const steps = views.journeySteps(grey);
      const fin = steps.find((s) => s.id === 'finished');
      const paint = steps.find((s) => s.id === 'paint');
      console.log(JSON.stringify({{
        hasRunBtn: body.includes('data-run="finished"'),
        mentionsPaint: body.includes('Paint'),
        finState: fin.state,
        paintState: paint.state,
        nextHint: views.journeyNextHint(grey),
      }}));""")
    assert out == {
        "hasRunBtn": False,
        "mentionsPaint": True,
        "finState": "later",
        "paintState": "now",
        "nextHint": "Next: Paint",
    }


@needs_node
def test_rigged_grey_shape_keeps_paint_not_done_and_warns_about_re_rigging():
    views_url = (REPO / "viewer" / "studio" / "views.js").as_uri()
    out = _run("steps.js", f"""
      const views = await import({json.dumps(views_url)});
      const riggedGrey = {{ id: 'g', kind: 'character', picture: 'p.png', model: 'g__pixal3d__.glb', shape_only: true, shape_cache: 'g.shape.bin', finished: null, rigged: 'animate/g_rigged.glb', clips: [], props: [] }};
      const steps = views.journeySteps(riggedGrey);
      const paint = steps.find((s) => s.id === 'paint');
      const rig = steps.find((s) => s.id === 'rigged');
      const rigBody = m.stepBody('rigged', riggedGrey, {{ engines: [], presets: [] }});
      const paintBody = m.stepBody('paint', riggedGrey, {{ engines: [], presets: [] }});
      console.log(JSON.stringify({{
        paintState: paint.state,
        rigState: rig.state,
        rigWarns: rigBody.includes('painting it later makes a new version that will need rigging again'),
        paintWarns: paintBody.includes('will need rigging again'),
      }}));""")
    assert out == {
        "paintState": "now",
        "rigState": "done",
        "rigWarns": True,
        "paintWarns": True,
    }
