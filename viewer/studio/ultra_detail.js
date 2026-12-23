// Studio helpers for Ultra detail refinement and 3D print export.

const esc = (text) => String(text ?? '').replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[c]));

export function printExportLines(report) {
  if (!report) return [];
  const [w, d, h] = report.dimensions_mm || [0, 0, 0];
  const sizeMb = ((report.file_bytes || 0) / 1e6).toFixed(1);
  const edges = report.edges || {};
  const open = edges.open_edges || 0;
  const pinch = edges.non_manifold_edges || 0;
  const name = (report.file || '').split('/').pop();
  const lines = [
    { level: 'info', text: `${w.toFixed(1)} × ${d.toFixed(1)} × ${h.toFixed(1)} mm · ${sizeMb} MB · ${(report.format || '').toUpperCase()}` },
    { level: open === 0 && pinch === 0 ? 'pass' : 'warn', text: open === 0 && pinch === 0 ? 'Watertight (0 open, 0 pinch edges)' : `${open} open edges, ${pinch} pinch edges` },
  ];
  if (name) lines.push({ level: 'info', text: `Saved next to the model as ${name}` });
  return lines;
}

export async function runPrintExport({ file, format = '3mf', heightMm = 150 }) {
  const response = await fetch('/api/print-export', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file, format, height_mm: Number(heightMm) || 150 }),
  }).catch(() => null);
  const payload = response ? await response.json().catch(() => null) : null;
  return { ok: Boolean(response?.ok), payload };
}

export async function fetchUltraDetailStatus() {
  const response = await fetch('/api/ultra-detail/status').catch(() => null);
  if (!response?.ok) return null;
  return response.json().catch(() => null);
}

export async function startUltraDetail({ file, image, mode = 'best', cull = true }) {
  const response = await fetch('/api/ultra-detail/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file, image, mode, cull }),
  }).catch(() => null);
  const payload = response ? await response.json().catch(() => null) : null;
  return { ok: Boolean(response?.ok), payload };
}

export async function startUltraBake({ file, ref, targetFaces = 40000, pixelMatch = true }) {
  const response = await fetch('/api/ultra-detail/bake', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file, ref, target_faces: Number(targetFaces) || 40000, pixel_match: Boolean(pixelMatch) }),
  }).catch(() => null);
  const payload = response ? await response.json().catch(() => null) : null;
  return { ok: Boolean(response?.ok), payload };
}

export async function startUltraVertexPaint({ file, ref }) {
  const response = await fetch('/api/ultra-detail/vertex-paint', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file, ref }),
  }).catch(() => null);
  const payload = response ? await response.json().catch(() => null) : null;
  return { ok: Boolean(response?.ok), payload };
}

export async function pollUltraDetail(jobId, onUpdate) {
  for (;;) {
    const response = await fetch(`/api/ultra-detail/${encodeURIComponent(jobId)}/status`).catch(() => null);
    const data = response?.ok ? await response.json().catch(() => null) : null;
    if (!data) return null;
    onUpdate?.(data);
    if (data.status === 'done' || data.status === 'error' || data.status === 'cancelled') return data;
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

export function renderUltraDetailHint(status) {
  if (!status) return '';
  if (!status.supported) return 'Ultra detail runs on Apple Silicon Macs and NVIDIA GPUs.';
  if (!status.best_ready && !status.fast_ready) return 'Install Ultra detail in <a href="./setup.html">Setup &amp; Status</a> to enable this step.';
  return esc('Sharpens the sculpt from your picture. Best captures front & back; Fast is a quick preview.');
}

export function renderUltraDetailBadge(status) {
  if (!status || !status.supported) return '';
  if (status.best_ready && status.fast_ready) return 'Ready';
  if (status.best_ready) return 'Best ready';
  if (status.fast_ready) return 'Fast ready';
  return 'Not installed';
}
