// Split parts (SAMPart3D) Studio step helpers: API calls, polling, and card HTML.
// Pure helpers stay DOM-free so Node tests can import this file directly.

const esc = (text) => String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export const PART_PRESETS = [
  { id: 'fine', scale: 0.0, label: 'Fine', approx: '~12–20 parts', hint: 'Separates small pieces like horns, gloves, pouches, and kneepads.' },
  { id: 'balanced', scale: 0.5, label: 'Balanced', approx: '~8–12 parts', hint: 'Head, torso, arms, legs, and major clothing or armor pieces.' },
  { id: 'coarse', scale: 1.0, label: 'Coarse', approx: '~4–8 parts', hint: 'Main body and outfit sections only.' },
];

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
  const preset = PART_PRESETS.find((p) => Math.abs(p.scale - s) < 1e-6);
  const name = preset ? preset.label : `Scale ${entry.label ?? s}`;
  const count = typeof entry.count === 'number' ? ` · ${entry.count} part${entry.count === 1 ? '' : 's'}` : '';
  return `${name}${count}`;
}

export function partsSummary(asset) {
  const scales = asset?.parts?.scales || [];
  if (!scales.length) return '';
  const preferred = scales.find((s) => Math.abs(Number(s.scale) - Number(asset.parts.default_scale)) < 1e-6) || scales[0];
  if (typeof preferred?.count === 'number') return `${preferred.count} parts`;
  return `${scales.length} split${scales.length === 1 ? '' : 's'}`;
}

function detailPickerHtml(selectedScale = 0.5) {
  return `<label class="field">Part detail<select data-parts-detail>${PART_PRESETS.map((p) => `<option value="${p.scale}"${Math.abs(p.scale - selectedScale) < 1e-6 ? ' selected' : ''}>${esc(p.label)} (${esc(p.approx)})</option>`).join('')}</select>
    <span class="hint">Fine separates small pieces (gloves, horns, pouches). Coarse groups into big sections. You can generate the other levels in ~25s afterwards without re-running.</span></label>`;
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

  const runControls = `<p class="hint">Splits your model into separate, selectable textured parts ready for Blender, Godot, Unity, or Unreal. Takes ~3–4 minutes on Apple Silicon or ~1 minute on NVIDIA.</p>
    ${sourcePicker}
    ${detailPickerHtml(0.5)}
    <button type="button" class="primary" data-parts-start>${asset.parts ? 'Split again' : 'Split into parts'}</button>`;

  if (!asset.parts) return runControls;

  const scales = asset.parts.scales || [];
  const scaleButtons = scales.map((entry) => `<div class="row" style="margin:6px 0;align-items:center;justify-content:space-between">
    <span class="hint" style="margin:0;color:var(--bone)">${esc(scaleDisplayLabel(entry))}</span>
    <span class="row" style="gap:6px">
      <button type="button" class="ghost small" data-parts-view="${esc(entry.parts_glb)}" data-parts-label="Parts (${esc(scaleDisplayLabel(entry))})">Textured</button>
      ${entry.colored_glb ? `<button type="button" class="ghost small" data-parts-view="${esc(entry.colored_glb)}" data-parts-label="Parts coloured (${esc(scaleDisplayLabel(entry))})">Coloured</button>` : ''}
    </span>
  </div>`).join('');

  const missingPresets = asset.parts.has_mlp
    ? PART_PRESETS.filter((p) => !scales.some((s) => Math.abs(Number(s.scale) - p.scale) < 1e-6))
    : [];

  const moreLevelsBox = missingPresets.length
    ? `<div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line,rgba(255,255,255,0.1))">
        <p class="hint" style="margin-bottom:6px">Try another detail level (~25 s, no retraining):</p>
        <div class="row" style="gap:6px">
          ${missingPresets.map((p) => `<button type="button" class="ghost small" data-parts-recluster="${p.scale}">Make ${esc(p.label)} (${esc(p.approx)})</button>`).join('')}
        </div>
      </div>`
    : '';

  return `<p class="hint">Click <b>Coloured</b> to inspect part seams here, or click <b>Export</b> to download the textured multi-part GLB and open separate objects in Blender, Godot, Unity, or Unreal.</p>
    <div data-parts-scales>${scaleButtons}</div>
    ${moreLevelsBox}
    <details class="adv redo" style="margin-top:12px"><summary>Split again</summary>${runControls}</details>`;
}

export async function fetchPartsStatus() {
  const res = await fetch('/api/parts/status');
  if (!res.ok) return null;
  return res.json();
}

export async function startSplitParts({ file, scales = [0.5], iters = 500, fast = true }) {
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
