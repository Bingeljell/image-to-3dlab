"""Node tests for the Split parts Studio UI modules (parts.js, views.js, model-switch.js, library.js)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
STUDIO = REPO / "viewer" / "studio"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(not NODE, reason="node not on PATH")


def _run(module: str, code: str):
    url = (STUDIO / module).resolve().as_uri()
    script = f"const m = await import({json.dumps(url)});\n{code}"
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


@needs_node
def test_split_parts_appears_between_finished_and_rigged():
    out = _run("views.js", """
      const asset = { id: 'a1', kind: 'character', picture: 'p.png', model: 'm.glb', finished: 'f.glb' };
      const split = { ...asset, parts: { parts_glb: 'p0.glb', colored_glb: 'c0.glb', scales: [{ scale: 0.5, count: 9 }] } };
      const picOnly = { id: 'a2', kind: 'picture', picture: 'p.png' };
      const sheet = { id: 'a3', kind: 'prop set', picture: 'p.png', model: 'm.glb' };
      const ids = m.journeySteps(asset).map(s => s.id);
      const partsStep = m.journeySteps(asset).find(s => s.id === 'parts');
      const splitStep = m.journeySteps(split).find(s => s.id === 'parts');
      const picStep = m.journeySteps(picOnly).find(s => s.id === 'parts');
      const sheetIds = m.journeySteps(sheet).map(s => s.id);
      console.log(JSON.stringify({ ids, partsStep, splitStep, picStep, sheetIds }));
    """)
    ids = out["ids"]
    assert ids.index("finished") < ids.index("parts") < ids.index("rigged") < ids.index("animated")
    assert out["partsStep"]["optional"] is True
    assert out["partsStep"]["state"] == "optional"
    assert out["splitStep"]["state"] == "done"
    assert out["picStep"]["state"] == "later"
    assert "parts" not in out["sheetIds"]


@needs_node
def test_model_switch_and_step_file_include_parts():
    out = _run("model-switch.js", """
      const asset = {
        model: 'm.glb',
        finished: 'f.glb',
        parts: { parts_glb: 'f_parts/results/parts_0.5.glb', colored_glb: 'f_parts/results/mesh_0.5.glb' },
        rigged: 'r.glb',
      };
      console.log(JSON.stringify(m.modelChoices(asset).map(c => [c.step, c.label, c.file])));
    """)
    assert out == [
        ["model", "3D model", "m.glb"],
        ["finished", "Finished", "f.glb"],
        ["parts", "Parts", "f_parts/results/parts_0.5.glb"],
        ["parts_colored", "Parts (coloured)", "f_parts/results/mesh_0.5.glb"],
        ["rigged", "Rigged", "r.glb"],
    ]


@needs_node
def test_parts_step_html_handles_states():
    out = _run("parts.js", """
      const asset = { id: 'a1', kind: 'character', model: 'm.glb', finished: 'f.glb' };
      const split = {
        ...asset,
        parts: {
          source: 'f.glb',
          has_mlp: true,
          default_scale: 0.5,
          parts_glb: 'f_parts/results/parts_0.5.glb',
          colored_glb: 'f_parts/results/mesh_0.5.glb',
          scales: [
            { scale: 0.0, label: '0.0', parts_glb: 'p0.glb', colored_glb: 'm0.glb', count: 17 },
            { scale: 0.5, label: '0.5', parts_glb: 'p5.glb', colored_glb: 'm5.glb', count: 11 },
          ],
        },
      };
      console.log(JSON.stringify({
        loading: m.partsStepHtml(asset, null),
        notInstalled: m.partsStepHtml(asset, { supported: true, installed: false, ready: false }),
        ready: m.partsStepHtml(asset, { supported: true, installed: true, ready: true }),
        running: m.partsStepHtml(asset, { supported: true, installed: true, ready: true }, { status: 'running', phase: 'Learning parts (200/500)', overall_pct: 68 }),
        done: m.partsStepHtml(split, { supported: true, installed: true, ready: true }),
        summary: m.partsSummary(split),
      }));
    """)
    assert "Checking whether Split parts" in out["loading"]
    assert "setup.html" in out["notInstalled"]
    assert "Set up Split parts" in out["notInstalled"]
    assert "data-parts-start" in out["ready"]
    assert "data-parts-detail" in out["ready"]
    assert "Balanced (~8–12 parts)" in out["ready"]
    assert "Learning parts (200/500)" in out["running"]
    assert "data-parts-cancel" in out["running"]
    assert "Make Coarse (~4–8 parts)" in out["done"]
    assert "17 parts" in out["done"]
    assert out["summary"] == "11 parts"
