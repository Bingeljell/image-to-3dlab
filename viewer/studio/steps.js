// The Steps panel's actions: each step's settings, its start call, and its progress card.
// The job APIs live on the server; the studio sends them the asset's files. Prop sheets split here too.

import { followJob, plainError, statusUrlFor, jobEnd, copyDetails, logScroll } from './jobs.js';
import { freshSeed } from './create.js';
import { finishDetailSettings } from './library.js';
import { mountBrush, brushForm, brushStage, closeBrushStage } from './brush.js';

const esc = (text) => String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fileName = (path) => path?.split('/').pop() ?? '';

export async function fileFrom(url, name) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not read ${name} (${response.status})`);
  return new File([await response.blob()], name);
}

export async function postStart(url, body) {
  const response = await fetch(url, { method: 'POST', body, ...(typeof body === 'string' ? { headers: { 'Content-Type': 'application/json' } } : {}) });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `${response.status} ${response.statusText}`);
  return payload;
}

/** The two texture choices a Finish sends: one size for every map, and whether the surface
 *  maps go. Kept in one place so a one-step chain and a plain Finish run cannot disagree. */
export function textureSettings(settings) {
  return { texture_size: Number(settings.texture) || 2048, drop_surface_maps: settings.surface === 'drop' };
}

const SPLIT_ENGINE_IDS = new Set(['pixal3d', 'trellis', 'trellis-space', 'trellis-cuda', 'trellis-rocm']);

export function engineSupportsSplit(engine) {
  return Boolean(engine && (engine.supportsSplit ?? SPLIT_ENGINE_IDS.has(engine.id)));
}

export function engineModeNote(engine) {
  if (!engine) return '';
  return engineSupportsSplit(engine)
    ? 'Supports fast grey shape first (skip paint), or shape + paint together.'
    : 'Builds shape and paint together in one step.';
}

/** The body for the step the asset can take next. `ctx` has engines, presets, url(). */
export function stepBody(stepId, asset, ctx) {
  if (stepId === 'picture') {
    const another = asset.prompt
      ? `<details class="adv redo"><summary>Draw another picture</summary><p class="hint">Opens Create with the same description. A new picture starts a new item in the Library.</p>
          <button class="primary" data-newpicture>Open Create</button></details>` : '';
    return another + frontBrush(asset, ctx) + backRedo(asset, ctx) + backBrush(asset, ctx) + backVersions(asset);
  }
  if (stepId === 'model') {
    if (!asset.picture) return '<p class="hint">This asset has no picture on disk to build from.</p>';
    const [best, ...others] = ctx.engines;
    if (!best) return '<p class="hint">No 3D engine is installed yet. <a href="./setup.html">Install one in Setup</a>.</p>';
    const canSplit = engineSupportsSplit(best);
    const engineSelect = `<label class="field">3D engine<select data-k="engine">${[best, ...others].map((e, i) => `<option value="${esc(e.id)}" data-split="${engineSupportsSplit(e) ? '1' : '0'}">${i ? '' : 'Best quality: '}${esc(e.label)}</option>`).join('')}</select></label>
      <p class="hint" data-engine-mode>${esc(engineModeNote(best))}</p>
      <p class="hint"><span data-k="licence">${esc(best.license)}</span>${others.length ? '' : ' · <a href="./setup.html">Install more engines in Setup</a>'}</p>`;
    const actions = `<div class="row">
      <button class="primary" data-run="model" data-shape-only${canSplit ? '' : ' hidden'}>Build grey shape (faster)</button>
      <button class="${canSplit ? 'ghost' : 'primary'}" data-run="model" data-full-model>${asset.model ? 'Build shape + paint' : 'Make 3D model'}</button>
    </div>`;
    const body = `${asset.model ? '' : '<p class="hint">Builds a 3D model from your picture. Takes a few minutes.</p>'}${engineSelect}${actions}`;
    return asset.model ? redoBox('Make another 3D model', 'Builds a new 3D shape or painted model from the same picture (or with another local engine). Kept as a new version.', body) : body;
  }
  if (stepId === 'paint') {
    if (!asset.model) return '<p class="hint">Build a 3D shape first, then come back here to paint it.</p>';
    if (asset.shape_cache && asset.picture) {
      const rigNote = asset.shape_only && asset.rigged
        ? ' Painting makes a new version from the saved shape; the skeleton does not carry over, so the painted version will need rigging again.'
        : '';
      const paintBody = `<p class="hint">Paints colour and textures directly onto your saved 3D shape — skips rebuilding geometry.${rigNote}</p>
        <button class="primary" data-run="paint">${asset.shape_only ? 'Paint this shape' : 'Repaint this shape'}</button>`;
      return asset.shape_only ? paintBody : redoBox('Repaint this shape', 'Paints the saved 3D shape again and keeps the result as a new version.', paintBody);
    }
    return '<p class="hint">Painted together with the 3D shape in one step. Build a grey shape with Pixal3D or TRELLIS.2 to run Shape and Paint separately.</p>';
  }
  if ((stepId === 'finished') && ctx.blenderReady === false) {
    return `<p class="hint">${asset.kind === 'prop set' ? 'Splitting into props' : 'Finish'} needs Blender, a free app,
      and it isn't installed. <a href="https://www.blender.org/download/" target="_blank" rel="noopener">Get Blender</a>
      (drag it into Applications), then reopen this page. <a href="./setup.html">Setup</a> shows what's installed.</p>`;
  }
  if (stepId === 'finished' && asset.kind === 'prop set') {
    return `<p class="hint">Cuts the sheet into one model per prop, each cleaned up with lighter versions for far away. A few minutes.</p>
      <button class="primary" data-run="finished">Split into props</button>`;
  }
  if (stepId === 'finished') {
    if (asset.shape_only && !asset.finished) {
      return '<p class="hint">This is a grey shape with no paint yet. Run <b>Paint</b> first to texture it, then come back here to finish it for games.</p>';
    }
    const hero = heroCard(asset);
    const photo = asset.picture
      ? '<label class="check"><input type="checkbox" data-k="photo" checked><span>Pixel Match <span class="hint">keeps your picture\'s sharp details on the model</span></span></label>'
      : '<p class="hint">No picture on disk for this model, so Pixel Match is skipped: Finish cleans up the mesh and re-bakes its own texture.</p>';
    const skipped = !asset.finished && asset.rigged
      ? '<p class="hint">Skipped so far. Finishing now makes a new finished model; rig it again to use it.</p>' : '';
    const controls = `${skipped}${finishDetail(asset)}${photo}
      ${asset.kind === 'prop' ? '<label class="check"><input type="checkbox" data-k="upright" checked><span>Stand upright <span class="hint">Straightens a prop that leans because the picture was taken from above. Turn off if it is meant to lean.</span></span></label>' : ''}
      <label class="field">Height (m) <span class="hint">Leave blank to keep the model's size.</span><input type="number" data-k="height" min="0.01" max="100" step="0.01" value="${asset.kind === 'character' ? '1.8' : ''}"></label>
      <details class="adv"><summary>Advanced</summary>
        ${asset.picture ? '<label class="check"><input type="checkbox" data-k="edgefade" checked><span>Edge fade <span class="hint">Pixel Match fades out where one part sits in front of another, like an ear in front of a head. Turn it off if hair gets coloured specks or small eyes go dark, most often on Full detail.</span></span></label><label class="check"><input type="checkbox" data-k="nudge" checked><span>Nudge <span class="hint">Pixel Match first fits your picture onto the model. Turn it off if a feature shows up twice (a ghost eye) or slides off its place.</span></span></label>' : ''}
        <label class="field">Clean-up<select data-k="cleanup"><option value="auto" selected>Auto</option><option value="fast">Fast</option><option value="rebuild">Rebuild</option></select><span class="hint">How Finish cuts the model down to your face count. Rebuild keeps thin parts like fingers, rails or a lattice from tearing. Fast is quicker. Auto picks Rebuild below 10k faces.</span></label>
        <label class="field">Texture size<select data-k="texture"><option value="512">512 px</option><option value="1024">1024 px</option><option value="2048" selected>2048 px</option><option value="4096">4096 px</option></select><span class="hint">Size of the model's pictures. Smaller means smaller files; 512 suits a phone.</span></label>
        <label class="field">Surface maps<select data-k="surface"><option value="keep" selected>Keep</option><option value="drop">Drop</option></select><span class="hint">Bumps and shine. Drop them for a flat, matte look and smaller files, good for phones.</span></label>
      </details>
      <button class="primary" data-run="finished">${asset.finished ? 'Finish again' : 'Finish model'}</button>`;
    return hero + (asset.finished
      ? `<details class="adv redo"><summary>Redo Finish</summary><p class="hint">Makes a new finished model from the raw one, say at another detail level. It shows up as a new version; the current one is kept.</p>${controls}</details>`
      : controls);
  }
  if (stepId === 'rigged') {
    const both = asset.finished && asset.model;
    const greyNote = asset.shape_only && !asset.finished
      ? '<p class="hint">This is a grey shape with no paint yet. You can rig it now to test movement — painting it later makes a new version that will need rigging again.</p>'
      : '';
    const body = `${greyNote}<p class="hint">Adds a skeleton so it can move. About a minute. Works best on a character standing in an A-pose (a T-pose works too) with empty hands.</p>
      ${both ? '<label class="field">Rig which model<select data-k="rigsource"><option value="finished">The finished model</option><option value="model">The raw model (skips Finish)</option></select></label>' : ''}
      <label class="field">Bone names<select data-k="bonenames"><option value="numbered">Numbered (bone_0, bone_1, …)</option><option value="unity">Unity Humanoid</option></select></label>
      <p class="hint">Going into Unity? Pick Unity Humanoid: Unity then sets the character up by itself, ready for its animations.</p>
      <p class="ask">Is this a humanoid: two arms, two legs, standing upright?</p>
      <div class="row"><button class="primary" data-run="rigged" data-humanoid="yes">Yes, rig it</button>
      <button class="ghost" data-run="rigged" data-humanoid="no" data-tip="Four-legged and other creatures can be rigged but not animated with the preset moves, and the rig may be wonky.">No, rig it anyway</button></div>`;
    return asset.rigged ? redoBox('Re-rig', 'Makes a new rig from the model. It shows up as a new version; the current rig and its moves are kept.', body) : body;
  }
  if (stepId === 'animated' && asset.fits_moves === false) {
    return `<p class="hint">Rigged. Preset moves are for humanoids only for now: four-legged and other creatures can be rigged,
      not animated, and the rig may be wonky. Download it to animate in Blender.</p>`;
  }
  if (stepId === 'animated') return movePicker(asset, ctx, asset.clips.length ? 'Add this move' : 'Animate');
  return '';
}

/** A step that is already done, offered again: folded away, and its result is a new version. */
/** "Draw the back again" (or a first back) under the Picture step, for a front Pixal3D can build
 *  from both sides. Empty when there is nothing to draw from or nothing to draw with. */
/** A picture-engine choice for a redraw, when more than one is installed: "the same as the
 *  picture" (the server reads who drew it) or one by name. */
export function engineChoice(ctx, attr, same) {
  const installed = (ctx.pictureEngines || []).filter((e) => e.installed);
  if (installed.length < 2) return '';
  return `<label class="field">Picture engine<select ${attr}><option value="">${esc(same)}</option>${installed
    .map((e) => `<option value="${esc(e.id)}">${esc(e.label)}</option>`).join('')}</select></label>`;
}

export function backRedo(asset, ctx) {
  if (!asset.picture || asset.kind === 'prop set' || !(asset.back || ctx.frontBack?.ready)) return '';
  const title = asset.back ? 'Draw the back again' : 'Draw a back picture';
  return redoBox(title, `${asset.back ? 'A new try at the back, from the same front. The current back is kept beside it as an older copy. ' : ''}Make the 3D model again afterwards to build from it.`,
    `<label class="field">What to change <span class="hint">(optional)</span><textarea data-k="change" rows="2" maxlength="500" placeholder="A thin satchel strap and a plain, smooth coat back"></textarea></label>
     <p class="hint">Say what you want to see, not what to remove: naming a thing tends to draw it.</p>
     ${engineChoice(ctx, 'data-backengine', 'Same engine as the front')}
     <button class="primary" data-run="back">${title}</button>`);
}

const BRUSH_TIP = `Paint over the part to change, then say what goes there. Only the painted part is drawn again;
      the rest stays exactly as it is. Paint close around it: everything inside the paint is redrawn.
      Say what should be there, not the change: "a leather strap from the shoulder to the belt", not "make the strap longer".`;

function brushBox(which, ctx, { title, note = '', sameEngine }) {
  if (!(ctx.pictureEngines || []).some((e) => e.installed)) return '';
  return `<details class="adv redo" data-brush="${which}"><summary>${title}</summary>
    <p class="hint">${BRUSH_TIP}</p>${note}
    <div data-brush-canvas><p class="hint"><b>Paint on the picture in the big view.</b></p></div>
    <div class="row"><label class="field">Brush size<input type="range" data-brush-size min="12" max="160" value="48"></label>
      <button type="button" class="ghost" data-brush-clear>Clear</button></div>
    <label class="field">What goes there<textarea data-brush-text rows="2" maxlength="500" placeholder="A dark red leather satchel on a thin brown strap"></textarea></label>
    ${engineChoice(ctx, 'data-brushengine', sameEngine)}
    <p class="error" data-brush-error hidden></p>
    <button class="primary" data-brush-run>Repaint the painted part</button></details>`;
}

/** The picture's own brush: fix it before a 3D model is made from it (after that, the model needs it as it was). */
export function frontBrush(asset, ctx) {
  if (!asset.picture || asset.model) return '';
  const note = asset.back ? '<p class="hint">The back is not changed with it: check it after, and draw it again if they no longer match.</p>' : '';
  return brushBox('front', ctx, { title: 'Fix part of the picture', note, sameEngine: 'Same engine as the picture' });
}

/** The back picture's brush. */
export function backBrush(asset, ctx) {
  if (!asset.back) return '';
  return brushBox('back', ctx, { title: 'Fix part of the back', sameEngine: 'Same engine as the back' });
}

/** Make the brush boxes work. Each paints on a layer over the big view while it is open; only one is open at a time. */
export function wireBrush(card, asset, ctx) {
  const boxes = [...card.querySelectorAll('[data-brush]')];
  for (const box of boxes) {
    const file = box.dataset.brush === 'front' ? asset.picture : asset.back;
    let brush = null, layer = null;
    // built fresh each time: Back after a failed run restores this box as HTML, canvas and all
    const mount = () => {
      const stage = ctx.stage?.();
      if (!box.open) { layer?.remove(); layer = null; brush = null; return; }
      if (brush) return;
      boxes.forEach((other) => { if (other !== box) other.open = false; });
      const picture = `${ctx.url(file)}?v=${Date.now()}`;
      if (stage) brush = mountBrush((layer = brushStage(stage)), picture, { fit: true });
      else {
        const holder = box.querySelector('[data-brush-canvas]');
        holder.innerHTML = '';
        brush = mountBrush(holder, picture);
      }
    };
    box.addEventListener('toggle', mount);
    mount();
    const error = box.querySelector('[data-brush-error]');
    const fail = (message) => { error.textContent = message; error.hidden = false; };
    box.querySelector('[data-brush-size]').oninput = (e) => brush?.setSize(e.target.value);
    box.querySelector('[data-brush-clear]').onclick = () => brush?.clear();
    box.querySelector('[data-brush-run]').onclick = async () => {
      const words = box.querySelector('[data-brush-text]').value.trim();
      if (brush?.blocked()) return fail(brush.blocked());
      if (!brush?.painted()) return fail('Paint over the part to change first.');
      if (!words) return fail('Say what goes in the painted part.');
      const mask = await brush.maskBlob();
      closeBrushStage(ctx.stage?.());   // the run takes over the panel; its result shows when done
      const engine = box.querySelector('[data-brushengine]')?.value || '';
      await runInCard(card, async () => ({ kind: 'image', start: await postStart('/api/image/brush', brushForm(file, words, mask, freshSeed(), engine)) }), ctx, 'picture');
    };
  }
}

/** The back's kept versions: each redraw or brush keeps the one it replaced. Filled when opened. */
export function backVersions(asset) {
  if (!asset.back) return '';
  return `<details class="adv redo" data-versions><summary>Back versions</summary>
    <p class="hint">Every redraw or brush keeps the back it replaced. Use one again, or delete the ones you don't want.</p>
    <div data-versions-list><p class="hint">Loading…</p></div><p class="error" data-versions-error hidden></p></details>`;
}

/** The list inside Back versions, from the server's /api/image/versions. `url` makes a file's link. */
export function versionsList(payload, url, stamp = Date.now()) {
  const shot = (v) => `<img src="${esc(url(v.file))}?v=${stamp}" alt="Show it big" title="Show it big" data-show="${esc(v.file)}" loading="lazy">`;
  const note = (v) => `<span class="vnote">${esc(v.note || 'Drawn')}</span>`;
  const rows = [`<li class="current">${shot(payload.current)}<span>${note(payload.current)}<b>In use</b></span></li>`]
    .concat((payload.versions || []).map((v) => `<li data-file="${esc(v.file)}">${shot(v)}<span>${note(v)}
      <span class="row"><button type="button" class="ghost small" data-use>Use this one</button>
      <button type="button" class="ghost small" data-delete>Delete</button></span></span></li>`));
  return `<ul class="versions">${rows.join('')}</ul>${(payload.versions || []).length ? '' : '<p class="hint">No other versions kept.</p>'}`;
}

/** Make Back versions work: list on open, Use swaps it in, Delete asks first. */
export function wireVersions(card, asset, ctx) {
  const box = card.querySelector('[data-versions]');
  if (!box) return;
  const list = box.querySelector('[data-versions-list]'), error = box.querySelector('[data-versions-error]');
  const fail = (message) => { error.textContent = message; error.hidden = false; };
  const render = (payload) => { error.hidden = true; list.innerHTML = versionsList(payload, ctx.url); };
  const load = async () => {
    if (!box.open) return;
    const response = await fetch(`/api/image/versions?back=${encodeURIComponent(asset.back)}`);
    const payload = await response.json().catch(() => ({}));
    if (response.ok) render(payload); else fail(payload.error || 'Could not list the versions.');
  };
  const change = async (action, file) => {
    const response = await fetch(`/api/image/versions/${action}`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ back: asset.back, version: file }) });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) return fail(payload.error || `Could not ${action} it.`);
    if (action !== 'use') return render(payload);
    // a new back: the page is drawn again, so open this box again there and show the back in use
    await ctx.onDone?.('picture');
    const again = document.querySelector('[data-step="picture"] [data-versions]');
    if (again) again.open = true;
    ctx.showBack?.(asset.back);
  };
  box.addEventListener('toggle', load);
  list.addEventListener('click', (event) => {
    if (event.target.matches('[data-show]')) return ctx.showBack?.(event.target.dataset.show);
    const row = event.target.closest('li[data-file]');
    if (!row) return;
    if (event.target.matches('[data-use]')) change('use', row.dataset.file);
    if (event.target.matches('[data-delete]')) {
      event.target.closest('.row').innerHTML = `<span class="hint">Delete for good?</span>
        <button type="button" class="ghost small" data-keep>Keep</button><button type="button" class="danger small" data-sure>Delete</button>`;
    }
    if (event.target.matches('[data-keep]')) load();
    if (event.target.matches('[data-sure]')) { event.target.disabled = true; change('delete', row.dataset.file); }
  });
  load();
}

function redoBox(title, note, body) {
  return `<details class="adv redo"><summary>${title}</summary><p class="hint">${note}</p>${body}</details>`;
}

// Detail: three tested triangle counts, or a custom one (the server takes 500 to 200,000). Tested on
// five very different models: 10k and 20k stay clean, 40k adds rough patches on some, 5k breaks.
/** Why Hero face cannot run on this model, or null when it can. Hero rebuilds the head from the
 *  picture through the model's saved Pixal3D camera, so it needs both. */
export function heroBlocked(asset) {
  if (!asset.picture) return 'Hero face needs the picture this model was made from, and none is saved with it.';
  if (!/__pixal3d__/.test(asset.model || '')) return 'Hero face works on models made with Pixal3D. Make the 3D model again with Pixal3D (Advanced: 3D model).';
  return null;
}

/** A clear way to make a Hero face for a character: shown even once the character is finished,
 *  and greyed out with the reason when this model cannot have one, so it never just vanishes. */
export function heroCard(asset) {
  // a built model is 'model' until it is rigged ('character'); props and prop sheets never get one
  if (!['model', 'character'].includes(asset.kind) || !asset.model) return '';
  if (/_hero\.glb$/.test(asset.finished || '')) return '';
  const blocked = heroBlocked(asset);
  if (blocked) {
    return `<div class="hero-card off"><p><b>Hero face</b> · not available for this model. ${esc(blocked)}</p></div>`;
  }
  return `<div class="hero-card"><p><b>Hero face</b> · builds the head again from a close, sharper crop of your picture and
      joins it on: real eyelids instead of goggle eyes. Takes longer than a normal Finish. ${asset.finished ? 'Makes a new version; the current one is kept.' : ''}</p>
      <button class="primary" data-run="finished" data-hero>${asset.finished ? 'Make a Hero version' : 'Finish as a Hero'}</button></div>`;
}

function finishDetail(asset) {
  const heroOff = heroBlocked(asset);
  return `<div class="detail-cards" role="group" aria-label="Detail presets">
      <button type="button" class="detail-card" data-detail-card="10000" aria-pressed="false"><b>Light</b><span>10,000</span><small>Phones &amp; crowds</small></button>
      <button type="button" class="detail-card" data-detail-card="20000" aria-pressed="true"><b>Game-ready</b><span>20,000</span><small>Most games</small></button>
      <button type="button" class="detail-card" data-detail-card="40000" aria-pressed="false"><b>More detail</b><span>40,000</span><small>PC &amp; close-ups</small></button>
      <button type="button" class="detail-card" data-detail-card="full" aria-pressed="false"><b>Full detail</b><span>Raw + match</span><small>Renders &amp; stills</small></button>
    </div>
    <label class="field">All presets (incl. High 50k, Hero, Custom)<select data-k="faces">
      <option value="10000">10,000 triangles · light</option>
      <option value="20000" selected>20,000 triangles · game-ready</option>
      <option value="40000">40,000 triangles · more detail</option>
      <option value="high">High · 50,000 triangles, cleaner faces from the side (best for realistic people)</option>
      <option value="hero"${heroOff ? ' disabled' : ''}>Hero face · 32,000 triangles and a sharper head built on its own (takes longer)${heroOff ? ' · not for this model' : ''}</option>
      <option value="full">Full detail · the raw model as it is, plus Pixel Match (for renders, not games)</option>
      <option value="custom">Custom… (unexpected results)</option></select></label>
    <p class="hint" data-full hidden>Pixel Match on the raw model: keeps the 3D model's own mesh, untouched (often
      near a million triangles), and paints your picture's pixels on. The sharpest look, in under a minute. Too heavy
      for a game; rig and animate a lighter version.</p>
    <p class="hint" data-hero-hint hidden>For characters whose face matters. The body is finished as usual, then the head
      is built again from a close, upscaled crop of your picture and joined on: real eyelids instead of goggle eyes.
      Needs a model made from a picture, plus Auto-rig and the Hero face upscaler (67 MB), both in Setup.</p>
    <div data-custom hidden>
      <label class="field">Triangles<input type="number" data-k="customFaces" min="500" max="200000" value="30000"></label>
      <p class="hint">Unexpected results: very low counts break up shapes and very high ones add rough patches. Try 10,000 to 40,000 first.</p>
    </div>`;
}

function movePicker(asset, ctx, cta) {
  const presets = ctx.presets.filter((p) => !p.take);
  if (!presets.length) return '<p class="hint">No preset moves are installed.</p>';
  const have = new Set(asset.clips.map((c) => c.name));
  const stays = !!presets[0].in_place;
  const pace = (p) => Number(p.speed) || 1;   // strikes ship faster: Hook and Jab 1.3x, One-two 1.5x
  const madeList = asset.clips.length
    ? `<div class="made-moves"><span class="meta">Added (${asset.clips.length}):</span> ${asset.clips.map((c) => `<span class="made-pill">${esc(c.name.replace(/_/g, ' '))}</span>`).join('')}</div>`
    : '';
  return `${madeList}<label class="field">Choose a move to add<select data-k="move">${presets.map((p) => `<option value="${esc(p.id)}" data-preset="${esc(p.id)}" data-in-place="${p.in_place ? 1 : 0}" data-speed="${pace(p)}">${esc(p.label)}${have.has(p.id) ? ' ✓ (replaces existing)' : ''}</option>`).join('')}</select></label>
    <details class="adv"><summary>Advanced</summary>
      <label class="field">Speed <output data-o="speed">${pace(presets[0]).toFixed(2)}×</output><input type="range" data-k="speed" min="0.5" max="2" step="0.05" value="${pace(presets[0])}"></label>
      <label class="field" data-tip="Bulky characters (armour, big shoulders) can hide their hands in their hips. This moves hanging arms outward a little; raised arms are left alone.">Arms away from body <output data-o="spread">0°</output><input type="range" data-k="spread" min="0" max="25" step="1" value="0"></label>
      <label class="check" data-tip="Loops (walk, run, sneak, strafe, idle) play on the spot, as a game's locomotion does; one-offs (jump, roll, kicks) keep their travel. Flip it if a loop slides away or a one-off should stay put."><input type="checkbox" data-k="inplace" ${stays ? 'checked' : ''}><span>In place <span class="hint">stays on the spot instead of moving forward. Each move picks its own default.</span></span></label>
    </details>
    <button class="primary" data-run="animated">${cta}</button>`;
}

/** Wire a step card's controls. `ctx.onDone(asset)` reloads the Library afterwards. */
export function wireStep(card, stepId, asset, ctx) {
  const k = (key) => card.querySelector(`[data-k="${key}"]`);
  const placed = k('inplace');
  const moveSelect = k('move');
  if (moveSelect) {
    moveSelect.onchange = () => {
      const opt = moveSelect.selectedOptions?.[0];
      if (placed && opt) placed.checked = opt.dataset.inPlace === '1';
      const s = k('speed');
      if (s && opt?.dataset.speed) {
        s.value = opt.dataset.speed;
        card.querySelector('[data-o="speed"]').textContent = `${Number(s.value).toFixed(2)}×`;
      }
    };
  }
  const speed = k('speed'), spread = k('spread'), engine = k('engine');
  if (speed) speed.oninput = () => { card.querySelector('[data-o="speed"]').textContent = `${Number(speed.value).toFixed(2)}×`; };
  if (spread) spread.oninput = () => { card.querySelector('[data-o="spread"]').textContent = `${spread.value}°`; };
  const faces = k('faces');
  const syncDetailCards = () => {
    if (!faces) return;
    card.querySelectorAll('[data-detail-card]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.detailCard === faces.value));
    });
    card.querySelector('[data-custom]').hidden = faces.value !== 'custom';
    card.querySelector('[data-full]').hidden = faces.value !== 'full';
    card.querySelector('[data-hero-hint]').hidden = faces.value !== 'hero';
  };
  if (faces) {
    faces.onchange = syncDetailCards;
    card.querySelectorAll('[data-detail-card]').forEach((btn) => {
      btn.onclick = () => { faces.value = btn.dataset.detailCard; syncDetailCards(); };
    });
  }
  if (engine) engine.onchange = () => {
    const chosen = ctx.engines.find((e) => e.id === engine.value);
    card.querySelector('[data-k="licence"]').textContent = chosen?.license || '';
    const modeNote = card.querySelector('[data-engine-mode]');
    if (modeNote) modeNote.textContent = engineModeNote(chosen);
    const split = engineSupportsSplit(chosen);
    const shapeBtn = card.querySelector('[data-shape-only]');
    const fullBtn = card.querySelector('[data-full-model]');
    if (shapeBtn) shapeBtn.hidden = !split;
    if (fullBtn) fullBtn.className = split ? 'ghost' : 'primary';
  };

  card.querySelectorAll('[data-run]').forEach((button) => button.onclick = async () => {
    // read every setting now: the progress card replaces these controls as soon as it starts
    const shapeOnly = button.dataset.shapeOnly !== undefined;
    const isPaint = button.dataset.run === 'paint';
    const settings = {
      backend: engine?.value || ctx.engines[0]?.id,
      shapeOnly,
      upright: k('upright')?.checked,
      detail: finishDetailSettings(faces?.value, k('customFaces')?.value), photo: !!k('photo')?.checked, edgeFade: k('edgefade')?.checked !== false, nudge: k('nudge')?.checked !== false, texture: Number(k('texture')?.value), surface: k('surface')?.value || 'keep', cleanup: k('cleanup')?.value || 'auto',
      height: k('height')?.value ? Number(k('height').value) : null,
      preset: moveSelect?.value || card.querySelector('[data-preset][aria-pressed="true"]')?.dataset.preset,
      speed: Number(speed?.value || 1), spread: Number(spread?.value || 0), inPlace: !!placed?.checked,
      rigSource: k('rigsource')?.value || 'finished',
      boneNames: k('bonenames')?.value || 'numbered',
      change: k('change')?.value?.trim() || '',
      backEngine: card.querySelector('[data-backengine]')?.value || '',
    };
    if (button.dataset.hero !== undefined) settings.detail = finishDetailSettings('hero');
    card.dataset.lastPreset = settings.preset || '';
    if (isPaint && asset.shape_cache) {
      const paintBackend = asset.shape_cache.endsWith('.pt') ? 'trellis' : 'pixal3d';
      await runInCard(card, () => startModel(asset, ctx, paintBackend, { paintFrom: asset.shape_cache }), ctx, 'model');
      return;
    }
    if (shapeOnly) {
      await runInCard(card, () => startModel(asset, ctx, settings.backend, { shapeOnly: true }), ctx, 'model');
      return;
    }
    // the Picture step also carries "Draw the back again": its button names the step it runs
    const plan = chainPlan(button.dataset.run === 'back' ? 'back' : stepId, asset, settings);
    if (plan && ctx.startChain) { ctx.startChain(plan); return; }
    const run = { model: () => startModel(asset, ctx, settings.backend),
      finished: () => (asset.kind === 'prop set' ? startSplit(asset)
        : startFinish(asset, ctx, { ...settings.detail, skip_photo: !settings.photo, skip_edge_fade: !settings.edgeFade, skip_nudge: !settings.nudge, ...textureSettings(settings), cleanup: settings.cleanup, height_m: settings.height, upright: !!settings.upright })),
      rigged: () => startRig(asset, settings.rigSource, settings.boneNames),
      animated: () => startAnimate(asset, settings.preset, settings.speed, settings.spread, settings.inPlace) }[stepId];
    const note = button.dataset.humanoid === 'no'
      ? 'Rigging anyway. Preset moves only fit humanoids, so this one can be downloaded and animated in Blender. The rig may be wonky.' : '';
    await runInCard(card, run, ctx, stepId, note);
  });
}

/** The step as a one-step chain from the asset's own files, or null when it cannot be one.
 *  A chain is what a reopened studio picks back up, so long runs (Finish, Hero) survive a reload. */
export function chainPlan(stepId, asset, settings) {
  const made = Object.fromEntries(['picture', 'back', 'model', 'finished', 'rigged']
    .filter((k) => asset[k]).map((k) => [k, asset[k]]));
  const base = { description: asset.name || 'Asset', want: asset.kind === 'prop set' ? 'set' : asset.kind === 'prop' ? 'prop' : 'character' };
  if (stepId === 'back') {
    if (!asset.picture) return null;
    return { ...base, steps: ['back'], made: { picture: asset.picture },
      backSettings: { seed: freshSeed(), ...(settings.change ? { instruction: settings.change } : {}),
        ...(settings.backEngine ? { engine: settings.backEngine } : {}) } };
  }
  if (stepId === 'model') {
    if (!asset.picture) return null;
    return { ...base, steps: ['model'], made: { picture: asset.picture, ...(asset.back ? { back: asset.back } : {}) },
      engine: settings.backend, modelSeed: freshSeed() };
  }
  if (stepId === 'finished') {
    if (asset.kind === 'prop set') return asset.model ? { ...base, steps: ['split'], made } : null;
    if (!asset.model || !asset.picture) return null;   // the chain's Finish needs both; the card handles the rest
    return { ...base, steps: ['finished'], made: { picture: asset.picture, model: asset.model },
      finishSettings: { ...settings.detail, skip_photo: !settings.photo, skip_edge_fade: !settings.edgeFade,
        skip_nudge: !settings.nudge, ...textureSettings(settings), cleanup: settings.cleanup,
        ...(settings.height != null ? { height_m: settings.height } : {}),
        ...(settings.upright !== undefined ? { upright: settings.upright } : {}) } };
  }
  if (stepId === 'rigged') {
    const source = (settings.rigSource === 'model' ? asset.model : null) || asset.finished || asset.model;
    if (!source) return null;
    const key = source === asset.finished ? 'finished' : 'model';
    return { ...base, steps: ['rigged'], made: { ...(asset.picture ? { picture: asset.picture } : {}), [key]: source },
      ...(settings.boneNames && settings.boneNames !== 'numbered' ? { rigSettings: { bone_names: settings.boneNames } } : {}) };
  }
  if (stepId === 'animated') {
    if (!asset.rigged || !settings.preset) return null;
    return { ...base, steps: ['animated'], made, firstMove: settings.preset,
      moveSettings: { speed: settings.speed, arm_spread: settings.spread, in_place: !!settings.inPlace } };
  }
  return null;
}

export async function buildModelForm(asset, ctx, backend, { shapeOnly = false, paintFrom = null } = {}) {
  const form = new FormData();
  form.append('image', await fileFrom(ctx.url(asset.picture), fileName(asset.picture)));
  if (asset.back && backend === 'pixal3d') {
    form.append('back', await fileFrom(ctx.url(asset.back), fileName(asset.back)));
  }
  const settings = { backend, seed: freshSeed() };
  if (shapeOnly) settings.shape_only = true;
  if (paintFrom) settings.paint_from = paintFrom;
  form.append('settings', JSON.stringify(settings));
  return form;
}

async function startModel(asset, ctx, backend, opts = {}) {
  const form = await buildModelForm(asset, ctx, backend, opts);
  return { kind: 'generate', start: await postStart('/api/generate', form) };
}

async function startFinish(asset, ctx, settings) {
  const model = asset.model || asset.finished;
  const form = new FormData();
  form.append('asset', await fileFrom(ctx.url(model), fileName(model)));
  // no picture: the server skips Pixel Match and finishes the mesh alone
  if (asset.picture) form.append('image', await fileFrom(ctx.url(asset.picture), fileName(asset.picture)));
  form.append('settings', JSON.stringify(settings));
  return { kind: 'finish', start: await postStart('/api/finish', form) };
}

async function startSplit(asset) {
  const form = new FormData();
  form.append('generated', asset.model);
  form.append('settings', JSON.stringify({}));
  return { kind: 'props', start: await postStart('/api/props', form) };
}

async function startRig(asset, source = 'finished', boneNames = 'numbered') {
  const form = new FormData();
  form.append('model', (source === 'model' ? asset.model : null) || asset.finished || asset.model);
  if (boneNames && boneNames !== 'numbered') form.append('bone_names', boneNames);
  return { kind: 'animate', start: await postStart('/api/animate/rig', form) };
}

async function startAnimate(asset, preset, speed, arm_spread, in_place) {
  if (!preset) throw new Error('Pick a move first.');
  return { kind: 'animate', start: await postStart('/api/animate/play', JSON.stringify({ model: asset.rigged, preset, speed, arm_spread, in_place })) };
}

const settingsOf = (card) => card.dataset.lastPreset || null;

async function runInCard(card, starter, ctx, stepId, note) {
  const body = card.querySelector('.body');
  const keep = body.innerHTML;
  const show = (html) => { body.innerHTML = html; };
  show(`<div class="job"><div class="bigbar"><span></span></div><p class="job-msg">Starting…</p>${note ? `<p class="hint">${esc(note)}</p>` : ''}
    <pre class="log" aria-label="Live log"></pre><div class="row end"><button class="ghost" data-cancel>Cancel</button></div></div>`);
  ctx.onBusy?.(true);
  let started;
  try {
    started = await starter();
  } catch (error) {
    ctx.onBusy?.(false);
    show(`<div class="job failed"><p class="job-msg">${esc(plainError(error.message))}</p><div class="row end"><button class="ghost" data-back>Back</button></div></div>`);
    body.querySelector('[data-back]').onclick = () => { body.innerHTML = keep; wireStep(card, stepId, ctx.asset(), ctx); wireBrush(card, ctx.asset(), ctx); wireVersions(card, ctx.asset(), ctx); };
    return;
  }
  const { kind, start } = started;
  const statusUrl = statusUrlFor(kind, start);
  const bar = body.querySelector('.bigbar span'), msg = body.querySelector('.job-msg'), log = body.querySelector('.log');
  const startedAt = Date.now();
  body.querySelector('[data-cancel]').onclick = async (event) => {
    event.target.disabled = true;
    await fetch(`/api/${kind}/${start.job_id}/cancel`, { method: 'POST' }).catch(() => {});
  };
  const job = followJob(statusUrl, {
    onUpdate: ({ event, percent, log: tail, stalled }) => {
      const minutes = Math.floor((Date.now() - startedAt) / 60000), seconds = Math.floor((Date.now() - startedAt) / 1000) % 60;
      msg.textContent = `${event.message || event.phase || 'Working…'} · ${minutes}:${String(seconds).padStart(2, '0')}`;
      if (percent != null) bar.style.width = `${percent}%`;
      else bar.classList.add('busy');
      const kept = { scrollTop: log.scrollTop, clientHeight: log.clientHeight, scrollHeight: log.scrollHeight };
      log.textContent = tail.split('\n').slice(-5).join('\n');
      log.scrollTop = logScroll(kept, log.scrollHeight);
      card.classList.toggle('stalled', stalled);
      if (stalled && !body.querySelector('.stallnote')) msg.insertAdjacentHTML('afterend', '<p class="stallnote">No news from this step for a few minutes. It may be stuck: you can keep waiting or cancel.</p>');
    },
  });
  const final = await job.done;
  ctx.onBusy?.(false);
  if (final.status === 'done') { ctx.onDone?.(stepId, { preset: stepId === 'animated' ? settingsOf(card) : null }); return; }
  const { cancelled, why, log: tail } = jobEnd(final);
  show(cancelled
    ? `<div class="job"><p class="job-msg">${esc(why)}</p><div class="row end"><button class="ghost" data-back>Back</button></div></div>`
    : `<div class="job failed"><p class="job-msg">${esc(why)}</p>
    <details><summary class="hint">Show log</summary><pre class="log">${esc(tail.split('\n').slice(-30).join('\n'))}</pre></details>
    <div class="row end"><button class="ghost" data-copy>Copy details</button><button class="ghost" data-back>Back</button></div></div>`);
  body.querySelector('[data-back]').onclick = () => { body.innerHTML = keep; wireStep(card, stepId, ctx.asset(), ctx); wireBrush(card, ctx.asset(), ctx); wireVersions(card, ctx.asset(), ctx); };
  body.querySelector('[data-copy]')?.addEventListener('click', () => copyDetails(why, tail));
}
