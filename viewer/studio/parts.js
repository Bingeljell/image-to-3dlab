// Split parts (SAMPart3D) Studio step helpers: API calls, polling, and card HTML.
// Pure helpers stay DOM-free so Node tests can import this file directly.

const esc = (text) => String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export function partsSourceChoices(asset) {
  if (!asset || asset.kind === 'prop set') return [];
  const out = [];
  if (asset.finished) out.push({ id: 'finished', label: 'The finished model', file: asset.finished });
  if (asset.model) out.push({ id: 'model', label: asset.finished ? 'The raw 3D model' : 'The 3D model', file: asset.model });
  return out;
}

export function scaleDisplayLabel(entry) {
  if (!entry) return '';
  const s = Number(entry.scale);
  const preset = Math.abs(s - 0.0) < 1e-6 ? 'Fine' : Math.abs(s - 0.5) < 1e-6 ? 'Balanced' : Math.abs(s - 1.0) < 1e-6 ? 'Coarse' : `Scale ${entry.label ?? s}`;
  const count = typeof entry.count === 'number' ? ` · ${entry.count} part${entry.count === 1 ? '' : 's'}` : '';
  return `${preset} (${entry.label ?? s})${count}`;
}

export function partsSummary(asset) {
  const scales = asset?.parts?.scales || [];
  if (!scales.length) return '';
  const preferred = scales.find((s) => Math.abs(Number(s.scale) - Number(asset.parts.default_scale)) < 1e-6) || scales[0];
  if (typeof preferred?.count === 'number') return `${preferred.count} parts`;
  return `${scales.length} split${scales.length === 1 ? '' : 's'}`;
}

export function partsStepHtml(asset, status, activeJob = null) {
  const sources = partsSourceChoices(asset);
  if (!sources.length) {
    return '<p class="hint">Build a 3D model first, then come back here to split it into separate selectable parts.</p>';
  }
  if (activeJob && !['done', 'error', 'cancelled'].includes(activeJob.status)) {
    const pct = Math.max(0, Math.min(100, Number(activeJob.overall_pct) || 0));
    const phase = activeJob.phase || 'Splitting into parts…';
    const elapsed = activeJob.elapsed_seconds ? ` · ${Math.round(activeJob.elapsed_seconds)}s` : '';
    return `<div class="parts-progress" data-parts-progress>
      <p class="hint"><b>${esc(phase)}</b> (${pct}%${esc(elapsed)})</p>
      <progress value="${pct}" max="100" style="width:100%"></progress>
      <div class="row" style="margin-top:8px"><button type="button" class="ghost small" data-parts-cancel>Cancel</button></div>
    </div>`;
  }
  if (!status) {
    return '<p class="hint">Checking whether Split parts (SAMPart3D) is installed…</p>';
  }
  if (status.supported === false) {
    return `<p class="hint">${esc(status.platform_note || 'Split parts supports Apple Silicon and NVIDIA GPUs.')}</p>`;
  }
  if (!status.installed || !status.ready) {
    const note = status.warning || 'Split parts (SAMPart3D) is not installed yet.';
    return `<p class="hint">${esc(note)} Install it once in Setup (about 3 GB of weights), then come right back here to split any model.</p>
      <div class="row" style="margin-top:8px"><a class="primary" href="./setup.html">Set up Split parts</a></div>`;
  }

  const sourcePicker = sources.length > 1
    ? `<label class="field">Split which model<select data-parts-source>${sources.map((s) => `<option value="${esc(s.file)}">${esc(s.label)}</option>`).join('')}</select></label>`
    : `<input type="hidden" data-parts-source value="${esc(sources[0].file)}">`;

  const runControls = `<p class="hint">Splits your model into separate, selectable textured parts (helmet, boots, armor, sleeves) ready for Blender, Godot, Unity, or Unreal. Takes ~3–4 minutes on Apple Silicon or ~1 minute on NVIDIA.</p>
    ${sourcePicker}
    <button type="button" class="primary" data-parts-start>${asset.parts ? 'Split again' : 'Split into parts'}</button>`;

  if (!asset.parts) return runControls;

  const scales = asset.parts.scales || [];
  const scaleButtons = scales.map((entry) => `<div class="row" style="margin:6px 0;align-items:center;justify-content:space-between">
    <span class="hint" style="margin:0">${esc(scaleDisplayLabel(entry))}</span>
    <span class="row" style="gap:6px">
      <button type="button" class="ghost small" data-parts-view="${esc(entry.parts_glb)}" data-parts-label="Parts (${esc(entry.label)})">Textured</button>
      ${entry.colored_glb ? `<button type="button" class="ghost small" data-parts-view="${esc(entry.colored_glb)}" data-parts-label="Parts coloured (${esc(entry.label)})">Coloured</button>` : ''}
    </span>
  </div>`).join('');

  const reclusterBox = asset.parts.has_mlp
    ? `<div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line,rgba(255,255,255,0.1))">
        <label class="field">Try another detail level (~20 s, no retraining)
          <div class="row" style="gap:8px;align-items:center">
            <input type="number" data-parts-scale min="0" max="2" step="0.05" value="0.25" style="width:90px">
            <button type="button" class="ghost small" data-parts-recluster>Re-split</button>
          </div>
          <span class="hint">Smaller = more fine-grained parts (0.0 finest). Larger = fewer, bigger parts (1.0–1.5 coarse).</span>
        </label>
      </div>`
    : '';

  return `<p class="hint">Textured multi-part GLBs keep your original UVs and textures so each part is selectable in Blender or your game engine.</p>
    <div data-parts-scales>${scaleButtons}</div>
    ${reclusterBox}
    <details class="adv redo" style="margin-top:12px"><summary>Split again</summary>${runControls}</details>`;
}

export async function fetchPartsStatus() {
  const res = await fetch('/api/parts/status');
  if (!res.ok) return null;
  return res.json();
}

export async function startSplitParts({ file, scales = [0.0, 0.5, 1.0], iters = 500, fast = true }) {
  const res = await fetch('/api/parts/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file, scales, iters, fast }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Split parts failed (${res.status})`);
  return data;
}

export async function startReclusterParts({ file, scale }) {
  const res = await fetch('/api/parts/recluster', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file, scale }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Re-split failed (${res.status})`);
  return data;
}

export async function cancelPartsJob(jobId) {
  const res = await fetch(`/api/parts/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
  return res.json().catch(() => ({}));
}

export async function pollPartsJob(jobId, onUpdate) {
  while (true) {
    const res = await fetch(`/api/parts/${encodeURIComponent(jobId)}/status`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Could not read Split parts status (${res.status})`);
    onUpdate?.(data);
    if (['done', 'error', 'cancelled'].includes(data.status)) return data;
    await new Promise((r) => setTimeout(r, 1200));
  }
}
