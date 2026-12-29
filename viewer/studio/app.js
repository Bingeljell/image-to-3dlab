// AssetFurnace studio: Library | one viewer | Steps.
// Steps run here through the server's job APIs, prop-sheet splitting included.

import { STEPS, stepCount, stepDone, stepState, statusText, displayModel, stepFile, canViewStep, canFixShown, fixBlockedNote, servedUrl, visibleFamilies, madeVersion, engineOf, engineChoices, openingView, isModelFile, duration, canViewPictures, sizeText, deletionWords, linkedAssetId, statsRows, canReveal, robloxLines } from './library.js';
import { createStudioViewer } from './viewer.js';
import { readyEngines, readableLog, copyDetails, logScroll, moveBox, resizeBox } from './jobs.js';
import { stepBody, wireStep, wireBrush, wireVersions } from './steps.js';
import { retryWant } from './plan.js';
import { closeBrushStage } from './brush.js';
import { openCreate, runChain } from './create.js';
import { openActivity, openAbout, openGuide, openReport, closeSheet, usageNotice, openNews, refreshNews } from './pages.js';
import { openAddons } from './addons_sheet.js';
import { STEP_LABELS, stoppedLine, stoppedStep } from './plan.js';
import { mountSkins } from './skins.js';
import { installTooltips } from './tooltips.js';
import { setLibraryLoading, showLibraryError, showLibraryLoadError, runLibraryLoad } from './library-loading.js';
import { createLibraryPictureLoader } from './library-picture.js';
import { libraryRowSelection, libraryFamilyOpen } from './library-selection.js';
import { modelChoices, activeChoice } from './model-switch.js';
import { thumbFile, createThumbCache, createThumbQueue } from './model-thumbs.js';
import { createThumbnailRenderer } from './model-thumb-renderer.js';
import { printExportLines, runPrintExport, fetchUltraDetailStatus, startUltraDetail, startUltraBake, startUltraVertexPaint, pollUltraDetail, renderUltraDetailHint, renderUltraDetailBadge } from './ultra_detail.js';
import { fetchPartsStatus, partsStepHtml, partsSummary, scaleDisplayLabel, startSplitParts, startReclusterParts, cancelPartsJob, pollPartsJob } from './parts.js';
import { parseRoute, routeHash, libraryCardMeta, journeySteps, defaultActiveStep, journeyNextHint, familyVersionPills, shouldOpenFromLibrary } from './views.js';
import { overlayOpacity, sourcePictures, compareTargets, wipePercent } from './compare.js';

const $ = (id) => document.getElementById(id);
const LOGO = './studio/mark.svg';
installTooltips();
const libraryRoot = $('libraryView');
let activeView = 'library';
let activeStep = null;
let returnToLibraryOnClose = false;

function setView(view, { hash = null, isCreate = false } = {}) {
  activeView = view;
  document.body.dataset.view = view;
  document.body.classList.toggle('is-create', isCreate);
  $('libraryView').hidden = view !== 'library';
  $('workspaceView').hidden = view !== 'workspace';
  $('navLibrary').setAttribute('aria-current', view === 'library' ? 'page' : 'false');
  $('navCreate').setAttribute('aria-current', view === 'workspace' && isCreate ? 'page' : 'false');
  if (hash && location.hash !== hash) history.replaceState(null, '', hash);
  if (view === 'workspace') {
    requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
  }
}

function openStageSheet(openFn, { isCreate = false, hash = null } = {}) {
  returnToLibraryOnClose = activeView === 'library' || (!current && !viewingMaking);
  setView('workspace', { hash, isCreate });
  openFn();
}

$('stage').addEventListener('click', (event) => {
  if (!event.target.closest('.sheet [data-close]')) return;
  // Let the sheet's own click handler remove it first, then restore the view behind it.
  queueMicrotask(() => {
    if ($('stage').querySelector('.sheet')) return;
    document.body.classList.remove('is-create');
    $('navCreate').setAttribute('aria-current', 'false');
    if (returnToLibraryOnClose || (!current && !viewingMaking)) {
      returnToLibraryOnClose = false;
      showLibraryView();
    } else {
      requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
    }
  });
});

// Rows with no picture get a thumbnail rendered from their model: one at a time, only when
// the row is on screen, cached afterwards. A hidden tab renders nothing.
const thumbRenderer = createThumbnailRenderer();
const thumbCache = createThumbCache({ storage: (() => { try { return window.localStorage; } catch { return null; } })() });
const thumbQueue = createThumbQueue({
  render: (file) => thumbRenderer.render(url(file)),
  cache: thumbCache,
  onThumb: ({ id }, data) => {
    const image = $('assetList').querySelector(`[data-thumb-id="${id}"]`);
    if (!image) return;   // the row was re-rendered or filtered away
    image.src = data;
    image.classList.remove('mark');   // the logo's size and dimming belong to the logo
  },
  isHidden: () => document.hidden,
});
document.addEventListener('visibilitychange', () => { if (!document.hidden) thumbQueue.resume(); });
const thumbItems = new WeakMap();
let thumbObserver = null;

function watchThumb(image, asset) {
  const item = { id: asset.id, file: thumbFile(asset) };
  if (!item.file) return;
  if (thumbQueue.offer(item) === 'cached') return;
  if (typeof IntersectionObserver === 'undefined') { thumbQueue.enqueue(item); return; }
  if (!thumbObserver) {
    thumbObserver = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        thumbObserver.unobserve(entry.target);
        thumbQueue.enqueue(thumbItems.get(entry.target));
      }
    }, { root: libraryRoot, rootMargin: '120px' });
  }
  thumbItems.set(image, item);
  thumbObserver.observe(image);
}

let base = '/output/';
let assets = [];
let filter = 'all', query = '', showHidden = false, limit = 30;
let stageFilter = 'all', engineFilter = 'all', starredOnly = false, sortBy = 'newest';
let current = null;
let engines = [], presets = [], recipes = null, frontBack = null, pictureEngines = [], busy = false, playNext = null;
let libraryReady = false;
let libraryLoadToken = 0;
let blenderReady = true;  // Finish and Split need Blender; the Finish step says so before anyone clicks
let making = null, viewingMaking = false;  // the asset Create is making right now
let createHandle = null;
let libraryInputId = null;
let cardPlace = null;  // where the user dragged or resized the progress card; null keeps it centred
let viewingPictures = false;  // the viewer shows the asset's pictures instead of its model
let partsStatusCache = null;
let activePartsJob = null;
let viewingStep = null;       // a step id when the viewer shows that step's own model (the raw one, say)
let viewingSkin = null;       // a skin id when the viewer shows one of the model's skins
const openFamilies = new Set();  // families whose versions are listed under their row

const viewer = createStudioViewer({ stage: $('stage'), logoUrl: LOGO, onClipChange: (clip) => setDownload(clip.file), onCameraChange: (state) => { if (comparing) compareViewer?.syncCamera(state); }, fixSession: {
  // only a finished model on screen (not a rigged one, a move or the raw model)
  canFix: () => canFixShown(current, { step: viewingStep, pictures: viewingPictures }),
  blockedNote: () => fixBlockedNote(current),
  patch: async (spots, base) => {
    const body = await postFix('preview', { from: current.finished, base, spots });
    return { preview: body.preview, url: url(body.preview) };
  },
  keep: async (preview) => {
    const before = assets, family = current.family || current.id;
    const body = await postFix('keep', { from: current.finished, preview });
    await loadLibrary(null, { pick: false });
    show(madeVersion(before, assets, family) ?? assets.find((a) => a.finished === body.file) ?? current);
  },
  discard: (preview) => postFix('discard', { preview }).catch(() => {}),
} });

async function postFix(action, payload) {
  const response = await fetch(`/api/fix-spot/${action}`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload) });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || 'That did not work.');
  return body;
}

const escape = (text) => String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const url = (relative) => servedUrl(base, relative);
const fileName = (relative) => relative?.split('/').pop() ?? '';

function assetButton(asset, { sub = false } = {}) {
  const pips = journeySteps(asset).filter((s) => !s.optional).map((s) => `<i class="${s.state === 'done' ? 'done' : ''}"></i>`).join('');
  // a small server-made copy, not the full picture (often a megabyte each); a model with no
  // picture gets one rendered in the browser, so the row is not just the logo
  const thumb = asset.picture
    ? `<img src="/api/thumb?path=${encodeURIComponent(asset.picture)}" alt="" loading="lazy">`
    : `<img class="mark" data-thumb-id="${escape(asset.id)}" src="${LOGO}" alt="">`;
  const when = new Date(asset.updated * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
  const shortDate = new Date(asset.updated * 1000).toLocaleDateString([], { day: 'numeric', month: 'short', year: 'numeric' });
  if (sub) {
    const name = `v${asset.version} · ${statusText(asset)}`;
    return `<button class="asset sub${asset.hidden ? ' is-hidden' : ''}" data-id="${escape(asset.id)}" title="${escape(when)}" aria-current="${libraryRowSelection(asset, { current, inputId: libraryInputId, viewingMaking })}">
      <span class="thumb">${thumb}</span>
      <span style="min-width:0"><span class="nm">${asset.main ? '<b class="star" title="Main version">★</b> ' : ''}${escape(name)}</span><span class="meta">${escape(shortDate)}</span></span>
    </button>`;
  }
  const meta = libraryCardMeta(asset);
  const metaParts = [meta.stepSummary, meta.engine, shortDate].filter(Boolean).join(' · ');
  return `<button class="asset${asset.hidden ? ' is-hidden' : ''}" data-id="${escape(asset.id)}" title="${escape(when)}" aria-current="${libraryRowSelection(asset, { current, inputId: libraryInputId, viewingMaking })}">
      <span class="thumb">${thumb}</span>
      <span class="card-body">
        <span class="nm">${asset.main ? '<b class="star" title="Main version">★</b> ' : ''}${escape(asset.name)}</span>
        <span class="card-meta"><span class="pips" aria-hidden="true">${pips}</span><span>${escape(metaParts)}</span></span>
        <span class="card-status"><span class="status-dot ${meta.tone}" aria-hidden="true"></span>${escape(meta.status)}</span>
      </span>
    </button>`;
}

function renderEngineChoices() {
  const select = $('engineFilter'), choices = engineChoices(assets);
  if (engineFilter !== 'all' && !choices.includes(engineFilter)) engineFilter = 'all';
  select.innerHTML = `<option value="all">Any engine</option>${choices.map((c) => `<option value="${escape(c)}">${escape(c)}</option>`).join('')}`;
  select.value = engineFilter;
}

function renderLibrary() {
  if (!libraryReady) return;
  renderEngineChoices();
  const { rows: list, more, hiddenCount } = visibleFamilies(assets, { filter, query, showHidden, limit, stage: stageFilter, engine: engineFilter, starred: starredOnly, sort: sortBy });
  const previewBtn = (asset) => (displayModel(asset) || asset.picture)
    ? `<button type="button" class="card-preview-btn" data-preview="${escape(asset.id)}">Preview</button>` : '';
  $('assetList').innerHTML = makingRow() + (list.length ? list.map(({ key, shown, members }) => {
    if (members.length < 2) return `<li class="asset-card${shown.hidden ? ' is-hidden' : ''}">${previewBtn(shown)}${assetButton(shown)}</li>`;
    const open = libraryFamilyOpen(members, { key, openFamilies, current, inputId: libraryInputId });
    return `<li class="asset-card family${shown.hidden ? ' is-hidden' : ''}">${previewBtn(shown)}${assetButton(shown)}
      <button type="button" class="vers" data-family="${escape(key)}" aria-expanded="${open}"><span>${members.length} versions</span><span aria-hidden="true">${open ? '▾' : '▸'}</span></button>
      ${open ? `<ul class="versions">${members.map((m) => `<li>${assetButton(m, { sub: true })}</li>`).join('')}</ul>` : ''}</li>`;
  }).join('') : `<li class="empty-lib">${assets.length ? 'Nothing matches your filters.' : 'No assets yet. Click + Create to make your first character or prop.'}</li>`)
    + (more ? `<li class="grid-span"><button class="ghost more" id="showMore">Show ${Math.min(more, 30)} more of ${more}</button></li>` : '');
  thumbObserver?.disconnect();   // every row is a new node, so old observations are stale
  $('assetList').querySelectorAll('[data-thumb-id]').forEach((image) => {
    const asset = assets.find((a) => a.id === image.dataset.thumbId);
    if (asset) watchThumb(image, asset);
  });
  const shown = assets.filter((a) => !a.hidden).length;
  $('libFoot').textContent = `${shown} asset${shown === 1 ? '' : 's'} · saved in output/ on this machine`;
  document.querySelector('.hidden-toggle').hidden = !hiddenCount && !showHidden;
  $('hiddenLabel').textContent = `Show hidden (${assets.filter((a) => a.hidden).length})`;
  $('showMore')?.addEventListener('click', () => { limit += 30; renderLibrary(); });
}

function summaries(asset) {
  const faces = fileName(asset.finished).match(/_(\d+k)\.glb$/)?.[1];
  const out = {
    picture: asset.picture ? 'Done' : 'No picture kept (model uploaded or older run)',
    model: asset.model ? (asset.shape_only ? `${engineOf(asset.model)} · grey shape` : engineOf(asset.model)) : asset.finished ? 'Made outside the app' : '',
    paint: asset.model && !asset.shape_only ? 'Painted' : asset.shape_only ? 'Grey shape only' : '',
    finished: asset.kind === 'prop set' ? `${asset.props.length} props cut out, each with detail levels` : faces ? `${faces.replace('k', ',000')} triangles` : /_full\.glb$/.test(fileName(asset.finished)) ? 'Full detail · every triangle, for renders' : /_hero\.glb$/.test(fileName(asset.finished)) ? 'Hero · sharper face, built on its own' : 'Done',
    rigged: 'Auto-rig',
    animated: asset.clips.map((c) => c.name.replace(/_/g, ' ')).join(', '),
  };
  if (asset.pixel_match && asset.kind !== 'prop set') out.finished += ` · Pixel Match: ${asset.pixel_match}`;
  return out;
}

function renderSteps(asset) {
  closeBrushStage($('stage'));   // a brush layer belongs to the panel being replaced
  $('sideKind').textContent = { 'prop set': 'Prop set', prop: 'Prop', character: 'Character', model: '3D model', picture: 'Picture' }[asset.kind] || '';
  const list = journeySteps(asset);
  const sum = summaries(asset);
  if (!activeStep || !list.some((s) => s.id === activeStep)) activeStep = defaultActiveStep(asset);
  const currentMeta = list.find((s) => s.id === activeStep) || list[0];

  // Left journey rail
  $('journeySteps').innerHTML = list.map((step) => {
    const isCurrent = step.id === currentMeta.id;
    const dot = step.state === 'done' ? '✓' : (step.number ?? '○');
    const sub = step.id === 'skins'
      ? ((asset.skins || []).length ? `${asset.skins.length} skin${asset.skins.length === 1 ? '' : 's'}` : 'Optional')
      : step.id === 'parts'
        ? (asset.parts ? (partsSummary(asset) || 'Split') : step.available ? 'Optional' : 'Waiting')
        : step.state === 'done'
          ? (sum[step.id] || 'Done')
          : step.state === 'now' ? 'Ready' : 'Waiting';
    return `<li><button type="button" class="j-step ${step.state}" data-jstep="${escape(step.id)}" aria-current="${isCurrent ? 'step' : 'false'}">
      <span class="j-num" aria-hidden="true">${dot}</span>
      <span class="j-text"><span class="j-label">${escape(step.label)}</span><span class="j-sub">${escape(sub)}</span></span>
    </button></li>`;
  }).join('');
  const nextHint = journeyNextHint(asset);
  $('journeyNext').textContent = nextHint;
  $('journeyNext').hidden = !nextHint;

  // Sibling version switcher when this asset has multiple versions in its family
  const pills = familyVersionPills(asset, assets);
  const verHost = $('versionSwitch');
  verHost.hidden = !pills.length;
  verHost.innerHTML = pills.length
    ? `<span class="ver-label">Versions</span>${pills.map((p) => `<button type="button" class="chip" data-ver-id="${escape(p.id)}" title="${escape(p.title)}" aria-pressed="${p.current}">${escape(p.label)}</button>`).join('')}`
    : '';

  // Stage step banner
  $('stageBannerTitle').textContent = currentMeta.label;
  $('stageBannerSub').textContent = currentMeta.optional ? 'Optional' : `Step ${currentMeta.number} of ${currentMeta.total}`;
  $('stageBanner').hidden = false;

  // Right detail rail: focused on ONLY the selected step
  $('stepHeading').textContent = currentMeta.label;
  $('stepWhy').textContent = currentMeta.why || '';
  $('stepWhy').hidden = !currentMeta.why;

  if (currentMeta.id === 'skins') {
    if (currentMeta.available) {
      $('steps').innerHTML = '<li class="step skins" data-step="skins"><div class="body"><p class="hint">Loading skins…</p></div></li>';
      mountSkins($('steps'), asset, skinCtx);
    } else {
      $('steps').innerHTML = `<li class="step later" data-step="skins"><header><span class="dot">◐</span><span><h3>Skins</h3><div class="sum">Not ready yet</div></span></header><div class="body"><p class="hint">${escape(currentMeta.blockedReason)}</p></div></li>`;
    }
    $('stepNextRow').hidden = true;
  } else if (currentMeta.id === 'parts') {
    mountPartsStep(asset, currentMeta, list);
  } else {
    const step = currentMeta;
    const state = step.state;
    const dot = state === 'done' ? '✓' : step.number;
    const redo = state === 'done' && ({
      picture: !!asset.prompt || (!!asset.picture && (!asset.model || !!asset.back || !!frontBack?.ready)),
      model: !!asset.picture && !!engines.length,
      paint: !!asset.model,
      finished: asset.kind !== 'prop set',
      rigged: asset.kind !== 'prop set',
      animated: true,
    }[step.id]);
    const body = state === 'now' || redo
      ? `<div class="body">${stepBody(step.id, asset, ctx)}</div>`
      : state === 'later'
        ? '<div class="body"><p class="hint">Finish the earlier step first, then come back here.</p></div>'
        : '';
    $('steps').innerHTML = `<li class="step ${state}" data-step="${step.id}"><header><span class="dot">${dot}</span><span style="min-width:0"><h3>${escape(step.label)}</h3>${state === 'done' ? `<div class="sum">${escape(sum[step.id])}${stepLink(asset, step.id)}</div>` : `<div class="sum">${state === 'now' ? 'Ready to run' : 'Waiting on earlier step'}</div>`}</span>${state === 'done' && asset.timings?.[step.id] ? `<span class="time">${duration(asset.timings[step.id])}</span>` : ''}</header>${body}</li>`;
    const card = $('steps').querySelector('.step');
    if (card) {
      if (card.querySelector('.body [data-run]')) wireStep(card, card.dataset.step, asset, ctx);
      wireBrush(card, asset, ctx);
      wireVersions(card, asset, ctx);
      card.querySelector('[data-newpicture]')?.addEventListener('click', () => openCreateSheet({
        text: asset.prompt, want: retryWant(asset.picture_want, asset.kind),
        pictureSettings: asset.picture_settings,
      }));
    }
    $('steps').querySelector('[data-pictures]')?.addEventListener('click', () => {
      if (viewingPictures) { show(asset, { keepStep: true }); return; }
      viewingPictures = true;
      viewingStep = null;
      viewer.setClips([]);
      viewer.showImage(fresh(asset.picture), 'What the model was made from.', freshBack(asset),
        undefined, freshSides(asset));
      renderSteps(asset);
    });
    $('steps').querySelectorAll('[data-viewstep]').forEach((button) => button.addEventListener('click', () => {
      showStep(asset, button.dataset.viewstep);
    }));

    // Next step CTA button in right rail when current step is done
    const nextInList = list[list.findIndex((s) => s.id === step.id) + 1];
    if (state === 'done' && nextInList) {
      $('stepNextBtn').textContent = `Next: ${nextInList.label}`;
      $('stepNextBtn').dataset.nextStep = nextInList.id;
      $('stepNextRow').hidden = false;
    } else {
      $('stepNextRow').hidden = true;
    }
  }

  const skin = viewingSkin && (asset.skins || []).find((k) => k.id === viewingSkin);
  // a character wearing a skin: the move picker points the download at the dressed move
  if (!(skin && asset.rigged && asset.clips.length)) {
    setDownload(skin ? skin.file : viewingStep ? stepFile(asset, viewingStep) : displayModel(asset));
  }
  renderModelSwitch(asset);
  renderSourcePictures(asset);
  renderStageStats();
}

let overlaySide = null;

function clearPictureOverlay() {
  overlaySide = null;
  $('pictureOverlay').hidden = true;
  $('overlayControls').hidden = true;
  $('sourceFrontBtn').setAttribute('aria-pressed', 'false');
  $('sourceBackBtn').setAttribute('aria-pressed', 'false');
}

function renderSourcePictures(asset) {
  const pics = sourcePictures(asset);
  const canShow = Boolean(pics.front) && !viewingPictures && !viewingMaking && Boolean(displayModel(asset));
  $('sourcePics').hidden = !canShow;
  if (!canShow) {
    clearPictureOverlay();
    $('originalInset').hidden = true;
    $('originalToggle').setAttribute('aria-pressed', 'false');
    return;
  }
  $('sourceFrontBtn').hidden = !pics.front;
  if (pics.front) {
    const src = `/api/thumb?path=${encodeURIComponent(pics.front)}`;
    $('sourceFrontImg').src = src;
    $('originalInsetImg').src = fresh(pics.front);
  }
  $('sourceBackBtn').hidden = !pics.back;
  if (pics.back) $('sourceBackImg').src = `/api/thumb?path=${encodeURIComponent(pics.back)}`;
  if (overlaySide && !pics[overlaySide]) clearPictureOverlay();
}

function togglePictureOverlay(side) {
  if (!current) return;
  const pics = sourcePictures(current);
  if (!pics[side] || overlaySide === side) { clearPictureOverlay(); return; }
  overlaySide = side;
  $('pictureOverlay').src = fresh(pics[side]);
  $('pictureOverlay').style.opacity = String(overlayOpacity($('overlayRange').value));
  $('pictureOverlay').hidden = false;
  $('overlayTitle').textContent = side === 'back' ? 'Back picture over model' : 'Front picture over model';
  $('overlayControls').hidden = false;
  $('sourceFrontBtn').setAttribute('aria-pressed', String(side === 'front'));
  $('sourceBackBtn').setAttribute('aria-pressed', String(side === 'back'));
}

$('sourceFrontBtn').addEventListener('click', () => togglePictureOverlay('front'));
$('sourceBackBtn').addEventListener('click', () => togglePictureOverlay('back'));
$('overlayRange').addEventListener('input', (event) => {
  $('pictureOverlay').style.opacity = String(overlayOpacity(event.target.value));
});
$('overlayClose').addEventListener('click', clearPictureOverlay);
$('originalToggle').addEventListener('click', () => {
  const open = $('originalInset').hidden;
  $('originalInset').hidden = !open;
  $('originalToggle').setAttribute('aria-pressed', String(open));
});
$('originalHide').addEventListener('click', () => {
  $('originalInset').hidden = true;
  $('originalToggle').setAttribute('aria-pressed', 'false');
});
$('originalInsetHead').addEventListener('pointerdown', (event) => {
  if (event.button !== 0 || event.target.closest('button')) return;
  const inset = $('originalInset');
  const stage = $('stage');
  const start = { x: event.clientX, y: event.clientY, box: cardBox(inset, stage) };
  inset.style.right = 'auto';
  inset.style.bottom = 'auto';
  inset.style.left = `${start.box.x}px`;
  inset.style.top = `${start.box.y}px`;
  trackPointer(inset, event, (e) => {
    const moved = moveBox(start.box, e.clientX - start.x, e.clientY - start.y, cardBounds(stage));
    inset.style.left = `${moved.x}px`;
    inset.style.top = `${moved.y}px`;
  });
});

function selectWorkspaceStep(stepId) {
  if (!current || viewingMaking) return;
  activeStep = stepId;
  const keepCamera = !viewingPictures && !viewingMaking;
  if (stepId === 'picture' && canViewPictures(current)) {
    viewingPictures = true;
    viewingStep = null;
    viewingSkin = null;
    viewer.setClips([]);
    viewer.showImage(fresh(current.picture), 'What the model was made from.', freshBack(current), undefined, freshSides(current));
    renderSteps(current);
    return;
  }
  viewingPictures = false;
  if (stepId === 'animated' && current.kind === 'character' && current.clips.length) {
    viewingStep = null;
    viewingSkin = null;
    viewer.setTool('bones', false);
    viewer.setTool('clay', false);
    viewer.setFacing(current.facing);
    const prefer = [playNext, 'idle', 'walk'].map((name) => current.clips.findIndex((c) => c.name === name)).find((i) => i >= 0);
    viewer.setClips(current.clips.map((c) => ({ name: c.name.replace(/_/g, ' '), url: url(c.file), file: c.file })), { restUrl: url(current.rigged), index: prefer ?? 0, keepCamera });
    renderSteps(current);
    return;
  }
  const file = stepFile(current, stepId === 'paint' ? 'model' : stepId);
  if (file) {
    viewingStep = file === displayModel(current) ? null : (stepId === 'paint' ? 'model' : stepId);
    viewingSkin = null;
    viewer.setFacing(stepId === 'rigged' ? current.facing : null);
    viewer.setClips([]);
    viewer.load(url(file), { label: `${current.name} · ${stepId}`, keepCamera });
    viewer.setTool('bones', stepId === 'rigged');
    viewer.setTool('clay', stepId === 'model');
    renderSteps(current);
    setDownload(file);
    return;
  }
  viewer.setTool('bones', stepId === 'rigged');
  viewer.setTool('clay', stepId === 'model');
  renderSteps(current);
}

$('journeySteps').addEventListener('click', (event) => {
  const btn = event.target.closest('[data-jstep]');
  if (btn) selectWorkspaceStep(btn.dataset.jstep);
});
$('versionSwitch').addEventListener('click', (event) => {
  const btn = event.target.closest('[data-ver-id]');
  if (!btn) return;
  const target = assets.find((a) => a.id === btn.dataset.verId);
  if (target && target !== current) show(target, { keepCamera: true, keepStep: true });
});
$('stepNextBtn').addEventListener('click', () => {
  const nextId = $('stepNextBtn').dataset.nextStep;
  if (nextId) selectWorkspaceStep(nextId);
});
$('journeyExport').addEventListener('click', () => openExportDialog());
$('openExportBtn').addEventListener('click', () => openExportDialog());
$('exportCloseBtn').addEventListener('click', () => $('exportDialog').close());
$('exportDoneBtn').addEventListener('click', () => $('exportDialog').close());
$('exportDialog').addEventListener('click', (event) => { if (event.target === $('exportDialog')) $('exportDialog').close(); });

function setExportFormat(fmt) {
  document.querySelectorAll('[data-export-fmt]').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.exportFmt === fmt));
  });
  document.querySelectorAll('[data-export-pane]').forEach((pane) => {
    pane.hidden = pane.dataset.exportPane !== fmt;
  });
}
document.querySelectorAll('[data-export-fmt]').forEach((btn) => {
  btn.addEventListener('click', () => setExportFormat(btn.dataset.exportFmt));
});

function openExportDialog() {
  const dlg = $('exportDialog');
  if (!dlg) return;
  let currentFile = $('fileActions').dataset.file || displayModel(current);
  if (!currentFile) return;
  // Never export the colour-coded part preview by accident: swap to its textured multi-part GLB.
  const coloredMatch = current?.parts?.scales?.find((s) => s.colored_glb === currentFile);
  if (coloredMatch?.parts_glb) {
    currentFile = coloredMatch.parts_glb;
    setDownload(currentFile);
  }
  $('exportDialogSub').textContent = current ? current.name : fileName(currentFile);
  const baseChoices = current ? modelChoices(current).filter((c) => c.step !== 'parts_colored') : [];
  const choices = [];
  for (const c of baseChoices) {
    if (c.step === 'parts' && current?.parts?.scales?.length) {
      for (const entry of current.parts.scales) {
        choices.push({ step: 'parts', label: `Parts (${scaleDisplayLabel(entry)})`, file: entry.parts_glb });
      }
    } else {
      choices.push(c);
    }
  }
  const wrap = $('exportModelPickerWrap');
  if (choices.length >= 2) {
    wrap.hidden = false;
    $('exportModelSelect').innerHTML = choices.map((c) => `<option value="${escape(c.file)}">${escape(c.label)}</option>`).join('');
    if (choices.some((c) => c.file === currentFile)) $('exportModelSelect').value = currentFile;
    else {
      $('exportModelSelect').insertAdjacentHTML('afterbegin', `<option value="${escape(currentFile)}" selected>${escape(fileName(currentFile))}</option>`);
    }
  } else {
    wrap.hidden = true;
  }
  setExportFormat('glb');
  if (!dlg.open) dlg.showModal();
}

$('exportModelSelect').addEventListener('change', (event) => {
  const file = event.target.value;
  if (file) setDownload(file);
});

// what the Skins card needs from the page (viewer/studio/skins.js)
const skinCtx = {
  url: (relative) => url(relative),
  asset: () => current,
  viewing: () => viewingSkin,
  view: async (skin) => {
    if (!skin) { show(current); return; }
    const asset = current;
    viewingSkin = skin.id;
    viewingStep = null;
    viewingPictures = false;
    viewer.setTool('clay', false);
    viewer.setTool('bones', false);
    if (asset.rigged && asset.clips.length) {
      // a character: its rest pose and every move, each wearing the skin (made once, then kept)
      const dress = async (file) => (await (await fetch(`/api/skins/${skin.id}/dressed?file=${encodeURIComponent(file)}`)).json()).file;
      try {
        const rest = await dress(asset.rigged);
        const clips = [];
        for (const clip of asset.clips) clips.push({ name: clip.name.replace(/_/g, ' '), file: await dress(clip.file) });
        if (current !== asset || viewingSkin !== skin.id) return;   // moved on while dressing
        viewer.setFacing(asset.facing);
        viewer.setClips(clips.map((c) => ({ ...c, url: url(c.file) })), { restUrl: url(rest) });
      } catch { viewer.showEmpty('Could not put this skin on the rigged model.'); }
    } else {
      viewer.setFacing(null);
      viewer.setClips([]);
      viewer.load(url(skin.file), { label: `${asset.name} · ${skin.name}` });
    }
    renderSteps(asset);   // the card offers to delete the skin on show; the download follows it
  },
  onBusy: (on) => ctx.onBusy(on),
  // a skin's original and new picture, full size where the model usually is
  compare: (original, fresh, caption, version) => {
    viewingSkin = null;
    viewingStep = null;
    viewingPictures = true;
    viewer.setFacing(null);
    viewer.setClips([]);
    viewer.showImage(url(original), escape(caption), `${url(fresh)}?v=${version}`, ['Original', 'New']);
  },
  // a finished skin: reload the Library and show the model wearing it
  onDone: async (skin) => {
    const keepId = current?.id;
    await loadLibrary(null, { pick: false });
    const asset = assets.find((a) => a.id === keepId) ?? current;
    show(asset);
    const made = skin && (asset?.skins || []).find((k) => k.id === skin.id);
    if (made) { skinCtx.view(made); renderSteps(asset); }
  },
};

function stepLink(asset, stepId) {
  if (stepId === 'picture' && canViewPictures(asset)) {
    return ` · <button type="button" class="linkish" data-pictures>${viewingPictures ? 'Show model' : `View picture${asset.back || asset.sides ? 's' : ''}`}</button>`;
  }
  const file = stepFile(asset, stepId);
  const view = canViewStep(asset, stepId)
    ? ` · <button type="button" class="linkish" data-viewstep="${stepId}">${viewingStep === stepId ? 'Show latest' : 'View'}</button>` : '';
  return file ? `${view} · <a class="step-dl" href="${escape(url(file))}" download="${escape(fileName(file))}">Download GLB</a>` : '';
}

/** The chips above the model: every version of it this asset has, plus Compare when 2+ models exist. */
function renderModelSwitch(asset) {
  const host = $('modelSwitch');
  const choices = asset ? modelChoices(asset) : [];
  const family = asset ? assets.filter((a) => (a.family || a.id) === (asset.family || asset.id)) : [];
  const targets = asset ? compareTargets(asset, family) : [];
  host.hidden = choices.length < 2 && targets.length < 2;
  if (host.hidden) { host.innerHTML = ''; return; }
  const active = activeChoice(choices, { step: viewingStep, latest: viewingPictures ? null : displayModel(asset) });
  const pills = choices.length >= 2
    ? choices.map((choice) => `<button type="button" class="chip" data-model-step="${escape(choice.step)}" aria-pressed="${choice.step === active}">${escape(choice.label)}</button>`).join('')
    : '';
  const compareBtn = targets.length >= 2 && !viewingPictures && !viewingMaking
    ? `<button type="button" class="chip compare-trigger" data-compare-toggle aria-pressed="${comparing}">⇄ Compare</button>`
    : '';
  host.innerHTML = pills + compareBtn;
  host.querySelectorAll('[data-model-step]').forEach((button) => {
    button.addEventListener('click', () => { stopCompare(); showStep(asset, button.dataset.modelStep); });
  });
  host.querySelector('[data-compare-toggle]')?.addEventListener('click', () => {
    if (comparing) stopCompare({ restore: true }); else startCompare(asset);
  });
}

let comparing = false;
let compareViewer = null;
let compareList = [];
let currentWipe = 50;

function setWipe(pct) {
  currentWipe = wipePercent(pct);
  $('stage').style.setProperty('--wipe', `${currentWipe}%`);
  $('wipeLine').setAttribute('aria-valuenow', String(currentWipe));
}

function stopCompare({ restore = false } = {}) {
  if (!comparing) return;
  comparing = false;
  $('compareStage').hidden = true;
  $('wipeLayer').hidden = true;
  $('compareBar').hidden = true;
  compareViewer?.showEmpty('');
  if (restore && current) {
    const file = activeStep ? stepFile(current, activeStep) : null;
    if (activeStep && (file || activeStep === 'picture' || (activeStep === 'animated' && current.clips.length))) {
      selectWorkspaceStep(activeStep);
    } else {
      show(current, { keepCamera: true, keepStep: true });
    }
    return;
  }
  if (current) renderModelSwitch(current);
}

function loadComparePair() {
  if (!comparing || !compareList.length) return;
  const left = compareList.find((t) => t.id === $('compareLeft').value) || compareList[0];
  const right = compareList.find((t) => t.id === $('compareRight').value) || compareList[1] || left;
  $('wipeLeftTag').textContent = left.label;
  $('wipeRightTag').textContent = right.label;
  const cam = viewer.getCameraState();
  viewer.setClips([]);
  viewer.load(url(left.file), { label: left.label, keepCamera: Boolean(cam) });
  if (!compareViewer) {
    compareViewer = createStudioViewer({ stage: $('compareStage'), logoUrl: LOGO, interactive: false });
  }
  compareViewer.load(url(right.file), { label: right.label });
  requestAnimationFrame(() => {
    window.dispatchEvent(new Event('resize'));
    const state = viewer.getCameraState();
    if (state) compareViewer.syncCamera(state);
  });
}

function startCompare(asset) {
  const family = assets.filter((a) => (a.family || a.id) === (asset.family || asset.id));
  compareList = compareTargets(asset, family);
  if (compareList.length < 2) return;
  comparing = true;
  const opts = compareList.map((t) => `<option value="${escape(t.id)}">${escape(t.label)}</option>`).join('');
  $('compareLeft').innerHTML = opts;
  $('compareRight').innerHTML = opts;
  $('compareLeft').value = compareList[0].id;
  $('compareRight').value = compareList[compareList.length - 1].id;
  $('compareStage').hidden = false;
  $('wipeLayer').hidden = false;
  $('compareBar').hidden = false;
  setWipe(50);
  renderModelSwitch(asset);
  loadComparePair();
}

$('compareLeft').addEventListener('change', loadComparePair);
$('compareRight').addEventListener('change', loadComparePair);
$('compareClose').addEventListener('click', () => stopCompare({ restore: true }));
$('wipeLine').addEventListener('pointerdown', (event) => {
  if (event.button !== 0) return;
  const stage = $('stage');
  trackPointer($('wipeLine'), event, (e) => {
    const rect = stage.getBoundingClientRect();
    if (rect.width > 0) setWipe(((e.clientX - rect.left) / rect.width) * 100);
  });
});
$('wipeLine').addEventListener('keydown', (event) => {
  if (event.key === 'ArrowLeft') { event.preventDefault(); setWipe(currentWipe - 5); }
  if (event.key === 'ArrowRight') { event.preventDefault(); setWipe(currentWipe + 5); }
  if (event.key === 'Escape') stopCompare({ restore: true });
});

/** Show one step's own model. The file the asset opens on goes through show(), so a rigged
 *  character keeps its moves. Switching pills on the same asset keeps the camera orbit. */
function showPartsFile(asset, file, label) {
  if (!file) return;
  const keepCamera = asset === current && !viewingPictures && !viewingMaking;
  viewingStep = file === asset.parts?.colored_glb ? 'parts_colored' : 'parts';
  viewingPictures = false;
  viewer.setTool('clay', false);
  viewer.setTool('bones', false);
  viewer.setFacing(null);
  viewer.setClips([]);
  viewer.load(url(file), { label: `${asset.name} · ${label}`, keepCamera });
  setDownload(file);
  $('vMeta').textContent = label;
}

function mountPartsStep(asset, stepMeta, list) {
  const renderCard = () => {
    const jobForAsset = activePartsJob && [asset.finished, asset.model].includes(activePartsJob.source_file)
      ? activePartsJob
      : null;
    const dot = stepMeta.state === 'done' ? '✓' : '○';
    const sub = asset.parts ? (partsSummary(asset) || 'Split') : stepMeta.available ? 'Optional' : 'Waiting on 3D model';
    $('steps').innerHTML = `<li class="step ${stepMeta.state}" data-step="parts"><header><span class="dot">${dot}</span><span style="min-width:0"><h3>Split parts</h3><div class="sum">${escape(sub)}</div></span></header><div class="body">${partsStepHtml(asset, partsStatusCache, jobForAsset)}<p class="error" data-parts-error hidden></p></div></li>`;
    const card = $('steps').querySelector('[data-step="parts"]');
    if (!card) return;
    const errEl = card.querySelector('[data-parts-error]');
    const showErr = (msg) => { if (errEl) { errEl.textContent = msg; errEl.hidden = false; } };

    card.querySelectorAll('[data-parts-view]').forEach((btn) => {
      btn.addEventListener('click', () => showPartsFile(asset, btn.dataset.partsView, btn.dataset.partsLabel || 'Parts'));
    });

    const followExisting = async (job) => {
      if (!job?.job_id) return;
      activePartsJob = job;
      if (current === asset && activeStep === 'parts') renderCard();
      try {
        const done = await pollPartsJob(job.job_id, (update) => {
          activePartsJob = update;
          if (current === asset && activeStep === 'parts') renderCard();
        });
        activePartsJob = null;
        if (done.status === 'done') {
          await loadLibrary({ keepCurrent: true });
          activeStep = 'parts';
          const refreshed = assets.find((a) => a.id === asset.id) || current;
          if (refreshed?.parts?.parts_glb) showPartsFile(refreshed, refreshed.parts.parts_glb, 'Parts');
          if (refreshed) renderSteps(refreshed);
        } else if (done.status === 'error') {
          if (current === asset && activeStep === 'parts') { renderCard(); showErr(done.error || 'Split parts failed.'); }
        } else if (current === asset && activeStep === 'parts') {
          renderCard();
        }
      } catch (err) {
        activePartsJob = null;
        if (current === asset && activeStep === 'parts') { renderCard(); showErr(err.message || String(err)); }
      }
    };

    const runAndFollow = async (starter) => {
      try {
        const started = await starter();
        await followExisting(started);
      } catch (err) {
        activePartsJob = null;
        if (current === asset && activeStep === 'parts') { renderCard(); showErr(err.message || String(err)); }
      }
    };

    card.querySelector('[data-parts-start]')?.addEventListener('click', () => {
      const file = card.querySelector('[data-parts-source]')?.value || asset.finished || asset.model;
      const scaleVal = Number(card.querySelector('[data-parts-detail]')?.value ?? 0.5);
      runAndFollow(() => startSplitParts({ file, scales: [scaleVal] }));
    });
    card.querySelectorAll('[data-parts-recluster]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const scaleVal = Number(btn.dataset.partsRecluster);
        const file = asset.parts?.source || asset.finished || asset.model;
        runAndFollow(() => startReclusterParts({ file, scale: scaleVal }));
      });
    });
    card.querySelector('[data-parts-cancel]')?.addEventListener('click', async () => {
      if (activePartsJob?.job_id) await cancelPartsJob(activePartsJob.job_id);
    });
    return followExisting;
  };

  const followExisting = renderCard();
  // Always check /api/parts/status so a refreshed browser tab reattaches to an in-flight job.
  fetchPartsStatus().then((st) => {
    if (!st) return;
    partsStatusCache = st;
    if (st.active_job && (!activePartsJob || activePartsJob.job_id !== st.active_job.job_id)) {
      if ([asset.finished, asset.model].includes(st.active_job.source_file)) {
        followExisting?.(st.active_job);
        return;
      }
    }
    if (current === asset && activeStep === 'parts') renderCard();
  }).catch(() => {});

  const nextInList = list[list.findIndex((s) => s.id === 'parts') + 1];
  if (nextInList) {
    $('stepNextBtn').textContent = `Next: ${nextInList.label}`;
    $('stepNextBtn').dataset.nextStep = nextInList.id;
    $('stepNextRow').hidden = false;
  } else {
    $('stepNextRow').hidden = true;
  }
}

function showStep(asset, stepId) {
  const keepCamera = asset === current && !viewingPictures && !viewingMaking;
  const file = stepFile(asset, stepId);
  if (!file || file === displayModel(asset) || viewingStep === stepId) { show(asset, { keepCamera }); return; }
  viewingStep = stepId;
  viewingPictures = false;
  viewer.setTool('clay', false);
  viewer.setTool('bones', stepId === 'rigged');
  viewer.setFacing(null);
  viewer.setClips([]);
  const label = STEPS.find((step) => step.id === stepId)?.label
    ?? modelChoices(asset).find((choice) => choice.step === stepId)?.label
    ?? stepId;
  viewer.load(url(file), { label: `${asset.name} · ${label}`, keepCamera });
  renderSteps(asset);
  setDownload(file);
  // the subtitle follows the file on screen, not the asset's furthest stage
  $('vMeta').textContent = label;
}

function updateExportHints(file) {
  const nameEl = $('exportFilename');
  nameEl.textContent = file ? `File: ${fileName(file)}` : '';
  nameEl.hidden = !file;

  const moveTip = $('exportMoveTip');
  const isClip = Boolean(current?.clips?.some((c) => c.file === file));
  if (isClip) {
    moveTip.textContent = 'Includes this animation clip.';
    moveTip.hidden = false;
  } else if (current?.clips?.length) {
    moveTip.textContent = `This file is the rest pose. To download one of your ${current.clips.length} move${current.clips.length === 1 ? '' : 's'}, pick it in the Animate step first.`;
    moveTip.hidden = false;
  } else {
    moveTip.hidden = true;
  }

  const printTip = $('exportPrintTip');
  const hasHighRes = Boolean(current?.ultradetail_best || current?.ultradetail_fast || current?.model);
  const isLowPoly = Boolean(file) && (file === current?.finished || file === current?.rigged || isClip);
  if (hasHighRes && isLowPoly) {
    printTip.textContent = 'Tip: pick 3D model or Ultra detail above for a sharper 3D print.';
    printTip.hidden = false;
  } else {
    printTip.hidden = true;
  }
}

function setDownload(file) {
  const download = $('download');
  download.hidden = !file;
  $('journeyExport').disabled = !file;
  $('exportSummary').hidden = !file;
  if (file) {
    download.href = url(file);
    download.setAttribute('download', fileName(file));
    $('exportSummaryText').textContent = fileName(file);
  }
  updateExportHints(file);
  showModelInfo(file);
}

// The stats and path of the file the panel's Download button points at. A newer file wins a
// race: the answer for one the user has already moved on from is dropped.
let infoFor = null;
let stageStatsHidden = false;
let lastStatsRows = [];

function renderStageStats() {
  const canShow = lastStatsRows.length > 0 && !viewingPictures && !viewingMaking;
  $('stageStats').hidden = !canShow || stageStatsHidden;
  $('stageStatsShow').hidden = !canShow || !stageStatsHidden;
}

$('stageStatsHide').addEventListener('click', () => { stageStatsHidden = true; renderStageStats(); });
$('stageStatsShow').addEventListener('click', () => { stageStatsHidden = false; renderStageStats(); });

async function showModelInfo(file) {
  infoFor = file;
  const stats = $('modelStats');
  const actions = $('fileActions');
  $('fileCard').hidden = true;
  $('robloxResult').hidden = true;
  $('printResult').hidden = true;
  $('ultraDetailPanel').hidden = true;
  if (!file) {
    lastStatsRows = [];
    renderStageStats();
    return;
  }
  const response = await fetch(`/api/model-info?file=${encodeURIComponent(file)}`).catch(() => null);
  const info = response?.ok ? await response.json() : null;
  if (infoFor !== file || !info) return;
  const tips = { Triangles: 'GLB files store triangles only, so there is no quad count.' };
  const rows = statsRows(info.stats);
  lastStatsRows = rows;
  const rowsHtml = rows.map(([label, value]) => {
    const classes = [tips[label] && 'tip-left', label === 'Textures' && 'wide'].filter(Boolean).join(' ');
    return `<div${classes ? ` class="${classes}"` : ''}${tips[label] ? ` data-tip="${escape(tips[label])}"` : ''}><dt>${escape(label)}</dt><dd>${escape(value)}</dd></div>`;
  }).join('');
  stats.innerHTML = rowsHtml;
  stats.hidden = !info.stats;
  $('stageStatsList').innerHTML = rowsHtml;
  renderStageStats();
  const summaryBits = rows
    .filter(([label]) => label === 'Triangles' || label === 'File size')
    .map(([label, v]) => (label === 'Triangles' ? `${v} triangles` : v));
  if (summaryBits.length) $('exportSummaryText').textContent = summaryBits.join(' · ');
  $('revealBtn').hidden = !canReveal(location.hostname);
  $('fileCard').hidden = false;
  actions.dataset.file = info.file;
  actions.dataset.path = info.path;
  actions.dataset.image = current?.picture || '';
  actions.dataset.sourceModel = current?.model || '';
  const hasUltra = Boolean(current?.ultradetail_best || current?.ultradetail_fast);
  const onShapeStep = activeStep === 'model';
  const onPaintStep = activeStep === 'paint';
  const showUltraForStep = Boolean(current?.picture) && (onShapeStep || (onPaintStep && hasUltra) || Boolean(activeUltraDetailJob));
  $('ultraSculptRow').hidden = onPaintStep && !activeUltraDetailJob;
  $('ultraBakeRow').hidden = !hasUltra || onShapeStep;
  $('ultraDetailTitle').textContent = onPaintStep ? 'Paint Ultra sculpt' : 'Ultra detail sculpt';
  if (showUltraForStep) {
    $('ultraDetailPanel').hidden = false;
    if (activeUltraDetailJob) $('ultraDetailPanel').open = true;
    fetchUltraDetailStatus().then((st) => {
      if (infoFor !== file || !st) return;
      $('ultraDetailHint').innerHTML = renderUltraDetailHint(st);
      $('ultraDetailBadge').textContent = renderUltraDetailBadge(st);
      const ready = st.supported && (st.best_ready || st.fast_ready);
      $('ultraDetailBtn').disabled = !ready;
      const fastOpt = $('ultraDetailMode').querySelector('option[value="fast"]');
      if (fastOpt) fastOpt.disabled = !st.fast_ready;
      const bestOpt = $('ultraDetailMode').querySelector('option[value="best"]');
      if (bestOpt) bestOpt.disabled = !st.best_ready;
      if (!st.best_ready && st.fast_ready) $('ultraDetailMode').value = 'fast';
    });
  }
}

$('revealBtn').addEventListener('click', () => {
  fetch('/api/reveal', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file: $('fileActions').dataset.file }) });
});

$('robloxBtn').addEventListener('click', async (event) => {
  const button = event.currentTarget;
  const file = $('fileActions').dataset.file;
  const list = $('robloxResult');
  button.disabled = true;
  button.textContent = 'Exporting…';
  const response = await fetch('/api/roblox-export', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file }) }).catch(() => null);
  const made = response ? await response.json().catch(() => null) : null;
  button.disabled = false;
  button.textContent = 'Export for Roblox';
  if ($('fileActions').dataset.file !== file) return;  // the panel has moved on
  const lines = response?.ok ? robloxLines(made)
    : [{ level: 'fail', text: made?.error || 'The export did not run. Is the studio still running?' }];
  list.innerHTML = lines.map((line) => `<li class="${escape(line.level)}">${escape(line.text)}</li>`).join('');
  list.hidden = false;
  if (response?.ok && canReveal(location.hostname)) {
    fetch('/api/reveal', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ file: made.file }) });
  }
});

$('printGoBtn').addEventListener('click', async () => {
  const file = $('fileActions').dataset.file;
  const format = $('printFormat').value;
  const heightMm = $('printHeightMm').value;
  const list = $('printResult');
  const goBtn = $('printGoBtn');
  goBtn.disabled = true;
  goBtn.textContent = 'Saving…';
  const { ok, payload } = await runPrintExport({ file, format, heightMm });
  goBtn.disabled = false;
  goBtn.textContent = 'Save 3D print file';
  if ($('fileActions').dataset.file !== file) return;
  const lines = ok ? printExportLines(payload)
    : [{ level: 'fail', text: payload?.error || 'Could not export for 3D printing.' }];
  list.innerHTML = lines.map((line) => `<li class="${escape(line.level)}">${escape(line.text)}</li>`).join('');
  list.hidden = false;
  if (ok && canReveal(location.hostname)) {
    fetch('/api/reveal', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ file: payload.file }) });
  }
});

let activeUltraDetailJob = null;
$('ultraDetailBtn').addEventListener('click', async () => {
  const file = $('fileActions').dataset.sourceModel || $('fileActions').dataset.file;
  const image = $('fileActions').dataset.image;
  const mode = $('ultraDetailMode').value;
  const statusEl = $('ultraDetailStatus');
  const runBtn = $('ultraDetailBtn');
  const cancelBtn = $('ultraDetailCancelBtn');
  if (!image) {
    statusEl.textContent = 'This model has no front picture on disk.';
    statusEl.hidden = false;
    return;
  }
  $('ultraDetailPanel').open = true;
  runBtn.disabled = true;
  statusEl.textContent = 'Starting…';
  statusEl.hidden = false;
  const { ok, payload } = await startUltraDetail({ file, image, mode, cull: true });
  if (!ok || !payload?.job_id) {
    statusEl.textContent = payload?.error || 'Could not start Ultra detail.';
    runBtn.disabled = false;
    return;
  }
  activeUltraDetailJob = payload.job_id;
  cancelBtn.hidden = false;
  const final = await pollUltraDetail(payload.job_id, (st) => {
    statusEl.textContent = `${st.phase} (${st.overall_pct}%)`;
  });
  activeUltraDetailJob = null;
  cancelBtn.hidden = true;
  runBtn.disabled = false;
  if (final?.status === 'done') {
    statusEl.textContent = `Done: saved ${final.output_file.split('/').pop()}`;
    const stepKey = `ultradetail_${mode}`;
    if (current && current.model === file) {
      current[stepKey] = final.output_file;
      $('ultraBakeRow').hidden = false;
      viewingStep = null;
      showStep(current, stepKey);
    }
    if (canReveal(location.hostname)) {
      fetch('/api/reveal', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ file: final.output_file }) });
    }
  } else if (final) {
    statusEl.textContent = final.error || final.phase;
  }
});

$('ultraPaintBtn').addEventListener('click', async () => {
  const ref = $('fileActions').dataset.sourceModel || $('fileActions').dataset.file;
  const activeMode = viewingStep?.startsWith('ultradetail_fast') ? 'fast'
    : viewingStep?.startsWith('ultradetail_best') ? 'best'
      : (current?.ultradetail_best ? 'best' : 'fast');
  const activeSculpt = current?.[`ultradetail_${activeMode}`];
  const statusEl = $('ultraDetailStatus');
  const runBtn = $('ultraDetailBtn');
  const paintBtn = $('ultraPaintBtn');
  const bakeBtn = $('ultraBakeBtn');
  const cancelBtn = $('ultraDetailCancelBtn');
  if (!activeSculpt || !ref) {
    statusEl.textContent = 'Run Ultra detail first to create a sculpt.';
    statusEl.hidden = false;
    return;
  }
  $('ultraDetailPanel').open = true;
  runBtn.disabled = true;
  paintBtn.disabled = true;
  bakeBtn.disabled = true;
  statusEl.textContent = 'Painting vertex colours…';
  statusEl.hidden = false;
  const { ok, payload } = await startUltraVertexPaint({ file: activeSculpt, ref });
  if (!ok || !payload?.job_id) {
    statusEl.textContent = payload?.error || 'Could not start Vertex paint.';
    runBtn.disabled = false;
    paintBtn.disabled = false;
    bakeBtn.disabled = false;
    return;
  }
  activeUltraDetailJob = payload.job_id;
  cancelBtn.hidden = false;
  const final = await pollUltraDetail(payload.job_id, (st) => {
    statusEl.textContent = `${st.phase} (${st.overall_pct}%)`;
  });
  activeUltraDetailJob = null;
  cancelBtn.hidden = true;
  runBtn.disabled = false;
  paintBtn.disabled = false;
  bakeBtn.disabled = false;
  if (final?.status === 'done') {
    statusEl.textContent = `Done: saved ${final.output_file.split('/').pop()}`;
    const paintedKey = `ultradetail_${activeMode}_painted`;
    if (current && current.model === ref) {
      current[paintedKey] = final.output_file;
      viewingStep = null;
      showStep(current, paintedKey);
    }
    if (canReveal(location.hostname)) {
      fetch('/api/reveal', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ file: final.output_file }) });
    }
  } else if (final) {
    statusEl.textContent = final.error || final.phase;
  }
});

$('ultraBakeBtn').addEventListener('click', async () => {
  const ref = $('fileActions').dataset.sourceModel || $('fileActions').dataset.file;
  const activeMode = viewingStep?.startsWith('ultradetail_fast') ? 'fast'
    : viewingStep?.startsWith('ultradetail_best') ? 'best'
      : (current?.ultradetail_best ? 'best' : 'fast');
  const activeSculpt = current?.[`ultradetail_${activeMode}`];
  const statusEl = $('ultraDetailStatus');
  const runBtn = $('ultraDetailBtn');
  const paintBtn = $('ultraPaintBtn');
  const bakeBtn = $('ultraBakeBtn');
  const cancelBtn = $('ultraDetailCancelBtn');
  if (!activeSculpt || !ref) {
    statusEl.textContent = 'Run Ultra detail first to create a sculpt.';
    statusEl.hidden = false;
    return;
  }
  $('ultraDetailPanel').open = true;
  runBtn.disabled = true;
  paintBtn.disabled = true;
  bakeBtn.disabled = true;
  statusEl.textContent = 'Starting bake…';
  statusEl.hidden = false;
  const { ok, payload } = await startUltraBake({
    file: activeSculpt,
    ref,
    targetFaces: Number($('ultraBakeFaces').value) || 40000,
    pixelMatch: true,
  });
  if (!ok || !payload?.job_id) {
    statusEl.textContent = payload?.error || 'Could not start Bake & Paint.';
    runBtn.disabled = false;
    paintBtn.disabled = false;
    bakeBtn.disabled = false;
    return;
  }
  activeUltraDetailJob = payload.job_id;
  cancelBtn.hidden = false;
  const final = await pollUltraDetail(payload.job_id, (st) => {
    statusEl.textContent = `${st.phase} (${st.overall_pct}%)`;
  });
  activeUltraDetailJob = null;
  cancelBtn.hidden = true;
  runBtn.disabled = false;
  paintBtn.disabled = false;
  bakeBtn.disabled = false;
  if (final?.status === 'done') {
    statusEl.textContent = `Done: saved ${final.output_file.split('/').pop()}`;
    const bakedKey = `ultradetail_${activeMode}_baked`;
    if (current && current.model === ref) {
      current[bakedKey] = final.output_file;
      viewingStep = null;
      showStep(current, bakedKey);
    }
    if (canReveal(location.hostname)) {
      fetch('/api/reveal', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ file: final.output_file }) });
    }
  } else if (final) {
    statusEl.textContent = final.error || final.phase;
  }
});

$('ultraDetailCancelBtn').addEventListener('click', async () => {
  if (!activeUltraDetailJob) return;
  await fetch(`/api/ultra-detail/${encodeURIComponent(activeUltraDetailJob)}/cancel`, { method: 'POST' }).catch(() => null);
});

$('copyPathBtn').addEventListener('click', async (event) => {
  const button = event.currentTarget;
  try {
    await navigator.clipboard.writeText($('fileActions').dataset.path);
    button.textContent = 'Copied';
  } catch {
    button.textContent = 'Copy failed';
  }
  setTimeout(() => { button.textContent = 'Copy path'; }, 1500);
});

// A picture redrawn, brushed or swapped keeps its file name: ask past the browser's copy
const fresh = (relative) => `${url(relative)}?v=${Date.now()}`;
// a four-view build's right and left pictures, when the asset has them
const freshSides = (asset) => (asset.sides ? { right: fresh(asset.sides.right), left: fresh(asset.sides.left) } : null);
// the back to show: the one beside the front, else (a four-view build made outside the studio) the build's own
const freshBack = (asset) => (asset.back ? fresh(asset.back) : asset.sides?.back ? fresh(asset.sides.back) : null);
const libraryPictureLoader = createLibraryPictureLoader({
  fetchPicture: (picture) => fetch(picture),
  freshUrl: fresh,
  getTarget: () => createHandle,
  makeFile: (parts, name, options) => new File(parts, name, options),
  onUsed: (asset) => { libraryInputId = asset.id; renderLibrary(); },
});

// what the step actions need from the page
const ctx = {
  get engines() { return engines; },
  get presets() { return presets; },
  get blenderReady() { return blenderReady; },
  get frontBack() { return frontBack; },
  get pictureEngines() { return pictureEngines; },
  url: (relative) => url(relative),
  stage: () => $('stage'),
  // one back (a kept version, or the one in use) full size, beside the front
  showBack: (file) => {
    if (!current?.picture) return;
    viewingPictures = true;
    viewingStep = null;
    viewer.setClips([]);
    viewer.showImage(fresh(current.picture), file === current.back ? 'The back in use.' : 'A kept version of the back.', fresh(file));
    const toggle = $('steps').querySelector('[data-pictures]');
    if (toggle) toggle.textContent = 'Show model';
  },
  asset: () => current,
  // a Steps-panel run goes through the same chain as Create: a reopened studio picks it back
  // up, and the server runs one big job at a time whoever starts it
  startChain: (plan) => startChain(plan),
  onBusy: (on) => { busy = on; document.body.classList.toggle('busy', on); },
  // after a new move, open the asset on that move
  onDone: async (stepId, { preset } = {}) => {
    playNext = preset;
    const before = assets, keepId = current?.id, family = current?.family || keepId;
    await loadLibrary(null, { pick: false });
    // a redo makes a new version: open that one, not the one it branched from
    show(madeVersion(before, assets, family) ?? assets.find((a) => a.id === keepId) ?? assets[0] ?? null);
  },
};

function show(asset, { keepCamera = false, keepStep = false } = {}) {
  stopCompare();
  closeSheet($('stage'));   // Create/Activity/How to use/About cover the viewer; get them out of the way
  const sameAsset = asset && asset === current;
  current = asset;
  viewingMaking = false;
  viewingPictures = false;
  viewingStep = null;
  viewingSkin = null;
  if (!sameAsset || !keepStep) activeStep = defaultActiveStep(asset);
  viewer.setTool('clay', activeStep === 'model');
  viewer.setTool('bones', activeStep === 'rigged');
  if (!sameAsset) $('ultraDetailPanel').open = Boolean(activeUltraDetailJob);
  $('progress').hidden = true;
  if (asset) setView('workspace', { hash: routeHash('workspace', asset.id) });
  renderLibrary();
  $('vTitle').textContent = asset?.name ?? '';
  $('vTitle').classList.toggle('long', (asset?.name ?? '').length > 60);
  $('vMeta').textContent = asset ? statusText(asset) : '';
  if (!asset) {
    viewer.showEmpty('Nothing to show yet. Pick an asset from your Library.');
    $('journeySteps').innerHTML = '';
    $('stageBanner').hidden = true;
    $('steps').innerHTML = '';
    $('stepNextRow').hidden = true;
    renderModelSwitch(null);
    return;
  }
  renderSteps(asset);
  renderHideButton();
  // only rigged files are turned: the skeleton is what says which way the feet point
  viewer.setFacing(asset.rigged && (asset.clips.length || displayModel(asset) === asset.rigged) ? asset.facing : null);
  if (asset.kind === 'character' && asset.clips.length) {
    // open on the move just made, else a calm one (idle, then walk), never alphabetically first ("death")
    const prefer = [playNext, 'idle', 'walk'].map((name) => asset.clips.findIndex((c) => c.name === name)).find((i) => i >= 0);
    const index = prefer ?? 0;
    playNext = null;
    viewer.setClips(asset.clips.map((c) => ({ name: c.name.replace(/_/g, ' '), url: url(c.file), file: c.file })), { restUrl: url(asset.rigged), index, keepCamera });
  } else if (asset.kind === 'prop set' && asset.props.length) {
    viewer.setClips(asset.props.map((p) => ({ name: p.name.replace(/[_-]/g, ' '), url: url(p.file), file: p.file })), { still: true, keepCamera });
  } else {
    viewer.setClips([]);
    const model = displayModel(asset);
    if (model) viewer.load(url(model), { label: asset.name, keepCamera });
    else if (asset.picture) {
      const inRun = making && !making.finished && !making.failed && making.made?.picture === asset.picture;
      viewer.showImage(fresh(asset.picture), inRun ? 'Being made into 3D now. Its progress is above.'
        : 'A picture so far. Click 3D shape on the left to build it.', freshBack(asset), undefined, freshSides(asset));
    }
    else viewer.showEmpty('Nothing to show for this asset yet.');
  }
}

// Quick Preview modal on Library cards (lazy-mounted viewer so it costs nothing until opened)
let previewViewer = null;
let previewAsset = null;

function closeLibraryPreview() {
  const dlg = $('libraryPreview');
  if (dlg?.open) dlg.close();
  previewAsset = null;
  previewViewer?.setClips([]);
  previewViewer?.showEmpty('');
}

function openLibraryPreview(asset) {
  if (!asset) return;
  previewAsset = asset;
  const dlg = $('libraryPreview');
  $('previewTitle').textContent = asset.name;
  $('previewMeta').textContent = statusText(asset);
  if (!previewViewer) {
    previewViewer = createStudioViewer({ stage: $('previewStage'), logoUrl: LOGO });
  }
  if (!dlg.open) dlg.showModal();
  requestAnimationFrame(() => {
    window.dispatchEvent(new Event('resize'));
    previewViewer.setFacing(asset.rigged && (asset.clips.length || displayModel(asset) === asset.rigged) ? asset.facing : null);
    if (asset.kind === 'character' && asset.clips.length) {
      const prefer = ['idle', 'walk'].map((name) => asset.clips.findIndex((c) => c.name === name)).find((i) => i >= 0);
      previewViewer.setClips(asset.clips.map((c) => ({ name: c.name.replace(/_/g, ' '), url: url(c.file), file: c.file })), { restUrl: url(asset.rigged), index: prefer ?? 0 });
    } else if (asset.kind === 'prop set' && asset.props.length) {
      previewViewer.setClips(asset.props.map((p) => ({ name: p.name.replace(/[_-]/g, ' '), url: url(p.file), file: p.file })), { still: true });
    } else {
      previewViewer.setClips([]);
      const model = displayModel(asset);
      if (model) previewViewer.load(url(model), { label: asset.name });
      else if (asset.picture) previewViewer.showImage(fresh(asset.picture), 'Picture preview', freshBack(asset), undefined, freshSides(asset));
      else previewViewer.showEmpty('Nothing to preview yet.');
    }
  });
}

$('previewCloseBtn').addEventListener('click', closeLibraryPreview);
$('libraryPreview').addEventListener('cancel', (event) => { event.preventDefault(); closeLibraryPreview(); });
$('libraryPreview').addEventListener('click', (event) => { if (event.target === $('libraryPreview')) closeLibraryPreview(); });
$('previewOpenBtn').addEventListener('click', () => {
  const target = previewAsset;
  closeLibraryPreview();
  if (target) show(target);
});

$('assetList').addEventListener('click', (event) => {
  const previewBtn = event.target.closest('[data-preview]');
  if (previewBtn) {
    event.stopPropagation();
    const asset = assets.find((a) => a.id === previewBtn.dataset.preview);
    if (asset) openLibraryPreview(asset);
    return;
  }
  const toggle = event.target.closest('[data-family]');
  if (toggle) {
    const key = toggle.dataset.family;
    if (openFamilies.has(key)) openFamilies.delete(key); else openFamilies.add(key);
    renderLibrary();
    return;
  }
  const button = event.target.closest('.asset');
  if (!button) return;  // the "Show more" row has its own handler
  if (button.dataset.making != null) { showMaking(); return; }
  const asset = assets.find((a) => a.id === button.dataset.id);
  if (asset?.picture && createHandle?.canUseLibraryPicture()) { useLibraryPicture(asset); return; }
  if (shouldOpenFromLibrary(asset, { current, viewingMaking, activeView })) show(asset);
});

$('search').addEventListener('input', (event) => { query = event.target.value; limit = 30; renderLibrary(); });
$('stageFilter').addEventListener('change', (event) => { stageFilter = event.target.value; limit = 30; renderLibrary(); });
$('engineFilter').addEventListener('change', (event) => { engineFilter = event.target.value; limit = 30; renderLibrary(); });
$('sortBy').addEventListener('change', (event) => { sortBy = event.target.value; renderLibrary(); });
$('starredOnly').addEventListener('change', (event) => { starredOnly = event.target.checked; limit = 30; renderLibrary(); });
$('showHidden').addEventListener('change', (event) => { showHidden = event.target.checked; renderLibrary(); });
$('hideBtn').addEventListener('click', async () => {
  if (!current) return;
  const hidden = !current.hidden;
  const response = await fetch(`/api/assets/${current.id}/hidden`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ hidden }) });
  if (!response.ok) return;
  current.hidden = hidden;
  renderLibrary();
  renderHideButton();
});

$('mainBtn').addEventListener('click', async () => {
  if (!current) return;
  const main = !current.main;
  const response = await fetch(`/api/assets/${current.id}/main`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ main }) });
  if (!response.ok) return;
  await refreshAssets();
  renderHideButton();
});

$('deleteBtn').addEventListener('click', async () => {
  if (!current) return;
  const bar = $('deleteBar');
  const response = await fetch(`/api/assets/${current.id}/delete-plan`);
  const plan = await response.json().catch(() => ({}));
  const close = () => { bar.hidden = true; bar.innerHTML = ''; };
  bar.hidden = false;
  if (!response.ok || plan.refused) {
    bar.innerHTML = `<p>${escape(plan.refused || plan.error || 'This could not be checked.')}</p><div class="row end"><button class="ghost small" data-close>OK</button></div>`;
    bar.querySelector('[data-close]').onclick = close;
    return;
  }
  bar.innerHTML = `<p><b>Delete this version?</b> This removes ${escape(deletionWords(plan))} from your disk and frees ${escape(sizeText(plan.bytes))}. It cannot be undone.</p>
    <div class="row end"><button class="ghost small" data-close>Keep it</button><button class="danger small" data-delete>Delete</button></div>`;
  bar.querySelector('[data-close]').onclick = close;
  bar.querySelector('[data-delete]').onclick = async (event) => {
    event.target.disabled = true;
    const family = current.family;
    const done = await fetch(`/api/assets/${current.id}/delete`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ confirm: true }) });
    if (!done.ok) { bar.innerHTML = `<p>${escape((await done.json().catch(() => ({}))).error || 'Could not delete.')}</p><div class="row end"><button class="ghost small" data-close>OK</button></div>`; bar.querySelector('[data-close]').onclick = close; return; }
    close();
    await loadLibrary(null, { pick: false });
    show(assets.find((x) => x.family === family) ?? assets[0] ?? null);
  };
});

function renderHideButton() {
  $('deleteBtn').hidden = !current;
  $('deleteBar').hidden = true;
  const star = $('mainBtn');
  star.hidden = !current || (current.versions || 1) < 2;   // a lone version needs no star
  star.textContent = current?.main ? '★ Main' : '☆ Main';
  star.dataset.tip = current?.main ? 'This is the main version. Click to clear it.' : 'Mark this version as the main one: the one to export and use in your game.';

  const button = $('hideBtn');
  button.hidden = !current;
  button.textContent = current?.hidden ? 'Unhide' : 'Hide';
}

document.querySelectorAll('.seg [data-filter]').forEach((button) => {
  button.onclick = () => {
    filter = button.dataset.filter;
    document.querySelectorAll('.seg [data-filter]').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
    renderLibrary();
  };
});

async function loadLibrary(keepId = null, { pick = true } = {}) {
  const requestId = ++libraryLoadToken;
  if (!libraryReady) setLibraryLoading(libraryRoot, true);
  await runLibraryLoad({
    requestId,
    isCurrent: () => requestId === libraryLoadToken,
    fetchAssets: async () => {
      const response = await fetch('/api/assets');
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || response.statusText);
      return payload;
    },
    onSuccess: (payload) => {
    base = payload.base;
    assets = payload.assets;
    libraryReady = true;
    setLibraryLoading(libraryRoot, false);
    show(pick ? assets.find((a) => a.id === keepId) ?? assets[0] ?? null : null);
    },
    onError: (error) => {
    if (libraryReady) {
      showLibraryError(libraryRoot, error.message, () => {
        $('libFoot').textContent = 'Trying again…';
        loadLibrary(null, { pick: false });
      });
    } else {
      showLibraryLoadError(libraryRoot, error.message, () => loadLibrary(null, { pick: false }));
    }
    viewer.showEmpty('The Library did not load. Is the viewer server running?');
    },
  });
}

async function refreshAssets() {
  const response = await fetch('/api/assets');
  const payload = await response.json();
  if (!response.ok) return;
  base = payload.base;
  assets = payload.assets;
  if (current) current = assets.find((a) => a.id === current.id) ?? current;
  renderLibrary();
}

async function loadTools() {
  const [catalog, animate, finishCaps] = await Promise.all([
    fetch('/api/catalog').then((r) => r.json()).catch(() => null),
    fetch('/api/animate/models').then((r) => r.json()).catch(() => null),
    fetch('/api/finish/capabilities').then((r) => r.json()).catch(() => null),
  ]);
  blenderReady = finishCaps ? !!finishCaps.ready : true;   // unknown: let the server say
  engines = readyEngines(catalog);
  frontBack = catalog?.front_back || null;
  pictureEngines = catalog?.picture_engines || [];
  presets = animate?.installed ? animate.presets : [];
  recipes = await fetch('/api/recipes').then((r) => r.json()).catch(() => null);
}

// ------------------------------------------------------------------ Create
function openCreateSheet(prefill = null) {
  openStageSheet(() => {
    closeSheet($('stage'));
    createHandle = openCreate({ stage: $('stage'), recipes, engines, presets, frontBack, pictureEngines, prefill,
      libraryPictures: assets, onPickLibraryPicture: (asset) => useLibraryPicture(asset),
      onSourceChange: () => { libraryInputId = null; renderLibrary(); }, onStart: (plan) => startChain(plan) });
  }, { isCreate: true, hash: routeHash('create') });
}

function showLibraryView() {
  stopCompare();
  clearPictureOverlay();
  viewer.setTool('clay', false);
  viewer.setTool('bones', false);
  $('originalInset').hidden = true;
  $('originalToggle').setAttribute('aria-pressed', 'false');
  closeSheet($('stage'));
  setView('library', { hash: routeHash('library') });
  renderLibrary();
}

$('navLibrary').addEventListener('click', () => showLibraryView());
$('brandLink').addEventListener('click', (event) => { event.preventDefault(); showLibraryView(); });
$('backToLibrary').addEventListener('click', () => showLibraryView());
$('navCreate').addEventListener('click', () => {
  if (making && !making.failed && !making.finished) { showMaking(); return; }
  openCreateSheet();
});

async function useLibraryPicture(asset) {
  return libraryPictureLoader.load(asset);
}

$('createBtn').addEventListener('click', () => {
  if (making && !making.failed && !making.finished) { showMaking(); return; }
  openCreateSheet();
});

const clock = (ms) => { const s = Math.floor(ms / 1000); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };

function makingRow() {
  if (!making) return '';
  const n = making.plan.steps.length, done = making.done.length;
  const pips = making.plan.steps.map((s) => `<i class="${making.done.includes(s) ? 'done' : s === making.current && !making.cancelled ? (making.failed ? 'stop' : 'run') : ''}"></i>`).join('');
  const thumb = making.made.picture ? `<img src="${url(making.made.picture)}" alt="">` : `<img class="mark glow" src="${LOGO}" alt="">`;
  const status = making.cancelled ? 'Cancelled' : making.failed ? stoppedLine(making.current) : making.finished ? 'Done' : `${STEP_LABELS[making.current] || 'Starting'}… step ${Math.min(done + 1, n)} of ${n}`;
  return `<li class="asset-card"><button class="asset making" data-making aria-current="${viewingMaking}">
    <span class="thumb">${thumb}</span>
    <span class="card-body"><span class="nm">${escape(making.title)}</span><span class="card-meta"><span class="pips" aria-hidden="true">${pips}</span></span><span class="card-status"><span class="status-dot in-progress" aria-hidden="true"></span>${escape(status)}</span></span>
  </button></li>`;
}

/** The viewer, Steps and Library while Create is making something. */
function showMaking() {
  if (!making) return;
  setView('workspace');
  closeSheet($('stage'));
  viewingMaking = true;
  renderModelSwitch(null);
  renderLibrary();
  $('vTitle').textContent = making.title;
  $('vTitle').classList.toggle('long', making.title.length > 60);
  $('vMeta').textContent = making.cancelled ? 'Cancelled' : making.failed ? 'Stopped' : making.finished ? 'Done' : 'Making…';
  $('hideBtn').hidden = true;
  viewer.setFacing(null);  // a run in progress shows its files as they come
  setDownload(null);
  $('sideKind').textContent = { character: 'Character', prop: 'Prop', set: 'Prop set', picture: 'Picture' }[making.plan.want] || '';
  $('stepHeading').textContent = 'Building…';
  $('stepWhy').hidden = true;
  $('stepNextRow').hidden = true;
  $('stageBannerTitle').textContent = STEP_LABELS[making.current] || 'Starting';
  $('stageBannerSub').textContent = `Step ${Math.min(making.done.length + 1, making.plan.steps.length)} of ${making.plan.steps.length}`;
  $('stageBanner').hidden = false;
  $('journeySteps').innerHTML = making.plan.steps.map((step, i) => {
    const state = making.done.includes(step) ? 'done' : step === making.current ? 'now' : 'later';
    const dot = state === 'done' ? '✓' : making.cancelled && step === making.current ? '–' : making.failed && step === making.current ? '■' : i + 1;
    const sum = state === 'done' ? (duration(making.seconds?.[step]) || 'Done') : state === 'now' ? (making.cancelled ? 'Cancelled' : making.failed ? 'Stopped' : 'Running…') : 'Waiting';
    return `<li><div class="j-step ${state}" aria-current="${step === making.current ? 'step' : 'false'}"><span class="j-num">${dot}</span><span class="j-text"><span class="j-label">${STEP_LABELS[step]}</span><span class="j-sub">${sum}</span></span></div></li>`;
  }).join('');
  $('steps').innerHTML = making.plan.steps.map((step, i) => {
    const state = making.done.includes(step) ? 'done' : step === making.current ? 'now' : 'later';
    const dot = state === 'done' ? '✓' : making.cancelled && step === making.current ? '–' : making.failed && step === making.current ? '■' : i + 1;
    const sum = state === 'done' ? 'Done' : state === 'now' ? (making.cancelled ? 'Cancelled' : making.failed ? 'Stopped. The reason is in the viewer.' : 'Running now') : making.cancelled ? 'Not run' : 'Waiting';
    const took = state === 'done' ? duration(making.seconds?.[step]) : '';
    return `<li class="step ${state}"><header><span class="dot">${dot}</span><span><h3>${STEP_LABELS[step]}</h3><div class="sum">${sum}</div></span>${took ? `<span class="time">${took}</span>` : ''}</header></li>`;
  }).join('');
  // show the newest result while the next step runs
  const m = making.made;
  viewer.setClips([]);
  const shown = m.rigged || m.finished || m.model;
  if (shown && making.shown !== shown) { viewer.load(url(shown), { label: making.title }); making.shown = shown; }
  else if (!shown && m.picture && making.shown !== `${m.picture}|${m.back || ''}`) {
    viewer.showImage(url(m.picture), '', m.back ? url(m.back) : null);   // front + back side by side
    making.shown = `${m.picture}|${m.back || ''}`;
  }
  else if (!shown && !m.picture && making.shown !== 'empty') { viewer.showEmpty(''); making.shown = 'empty'; }
  drawProgress();
}

function cardBounds(root) {
  return { w: root.clientWidth, h: root.clientHeight };
}

function cardBox(card, root) {
  const cardRect = card.getBoundingClientRect();
  const rootRect = root.getBoundingClientRect();
  return { x: cardRect.left - rootRect.left, y: cardRect.top - rootRect.top, w: cardRect.width, h: cardRect.height };
}

function applyCardPlace(card) {
  if (!card || !cardPlace) return;
  card.classList.add('placed');
  card.style.left = `${cardPlace.x}px`;
  card.style.top = `${cardPlace.y}px`;
  card.style.width = `${cardPlace.w}px`;
  card.style.height = `${cardPlace.h}px`;
}

function trackPointer(target, event, onMove) {
  event.preventDefault();
  event.stopPropagation();
  const pointer = event.pointerId;
  target.setPointerCapture(pointer);
  const move = (e) => { if (e.pointerId === pointer) onMove(e); };
  const end = (e) => {
    if (e.pointerId !== pointer) return;
    target.removeEventListener('pointermove', move);
    target.removeEventListener('pointerup', end);
    target.removeEventListener('pointercancel', end);
  };
  target.addEventListener('pointermove', move);
  target.addEventListener('pointerup', end);
  target.addEventListener('pointercancel', end);
}

function wireCard(card) {
  if (!card || card.dataset.wired) return;
  card.dataset.wired = '1';
  const root = card.parentElement;
  card.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || event.target.closest('.log, button, a, input, textarea')) return;
    const start = { x: event.clientX, y: event.clientY, box: cardBox(card, root) };
    cardPlace = start.box;
    applyCardPlace(card);
    trackPointer(card, event, (e) => {
      cardPlace = moveBox(start.box, e.clientX - start.x, e.clientY - start.y, cardBounds(root));
      applyCardPlace(card);
    });
  });
  card.querySelector('.grip')?.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    const start = { x: event.clientX, y: event.clientY, box: cardPlace || cardBox(card, root) };
    cardPlace = start.box;
    applyCardPlace(card);
    trackPointer(card, event, (e) => {
      cardPlace = resizeBox(start.box, e.clientX - start.x, e.clientY - start.y, cardBounds(root));
      applyCardPlace(card);
    });
  });
}

function updateRunCard(card, { list, width, message, stall }) {
  card.querySelector('.chain-steps').innerHTML = list;
  const bar = card.querySelector('.bigbar span');
  bar.style.width = `${width}%`;
  bar.classList.toggle('busy', making.percent == null);
  card.querySelector('.job-msg').textContent = message;
  const note = card.querySelector('.stallnote');
  if (stall) { if (!note) card.querySelector('.job-msg').insertAdjacentHTML('afterend', stall); }
  else note?.remove();
  let log = card.querySelector('.log');
  if (making.log) {
    if (!log) {
      card.querySelector('.row.end').insertAdjacentHTML('beforebegin', '<pre class="log" aria-label="Live log"></pre>');
      log = card.querySelector('.log');
    }
    if (log.textContent !== making.log) {
      const kept = { scrollTop: log.scrollTop, clientHeight: log.clientHeight, scrollHeight: log.scrollHeight };
      log.textContent = making.log;
      log.scrollTop = logScroll(kept, log.scrollHeight);
    }
  } else log?.remove();
}

function drawProgress() {
  const box = $('progress');
  if (!making || !viewingMaking) { box.hidden = true; return; }
  const compact = !!(making.made.picture || making.made.model) && !making.failed && !making.finished;
  box.hidden = false;
  box.className = `progress${compact ? ' compact' : ''}${making.stalled ? ' stalled' : ''}${making.failed && !making.cancelled ? ' failed' : ''}`;
  const kind = compact ? 'compact' : making.cancelled ? 'cancelled' : making.failed ? 'failed' : making.finished ? 'finished' : 'run';
  const list = making.plan.steps.map((s) => `<li class="${making.done.includes(s) ? 'done' : s === making.current && !making.cancelled ? (making.failed ? 'bad' : 'cur') : ''}"><b>${making.done.includes(s) ? '✓' : s === making.current ? (making.cancelled ? '–' : making.failed ? '■' : '●') : '○'}</b>${STEP_LABELS[s]}</li>`).join('');
  const width = making.finished ? 100 : making.percent ?? 0;
  const message = making.failed ? making.why : making.finished ? 'All done. It is in your Library.'
    : `${making.message || 'Starting…'} · ${clock(Date.now() - making.stepStarted)}`;
  const stall = making.stalled && !making.failed ? '<p class="stallnote">No news from this step for a few minutes. It may be stuck: keep waiting, or cancel.</p>' : '';
  const sameRun = kind === 'run' && box.dataset.kind === 'run' && box.querySelector('.pcard');
  if (sameRun) { updateRunCard(box.querySelector('.pcard'), { list, width, message, stall }); return; }
  const previous = box.querySelector('.log');
  box.dataset.kind = kind;
  const buttons = making.cancelled ? '<button class="ghost" data-close>Close</button>'
    : making.failed ? '<button class="ghost" data-report>Report this</button><button class="ghost" data-copy>Copy details</button><button class="ghost" data-close>Close</button>'
    : making.finished ? '<button class="ghost" data-close>Close</button>' : '<button class="ghost" data-x>Cancel</button>';
  box.innerHTML = compact
    ? `<div class="pc"><span class="meta">${escape(STEP_LABELS[making.current] || '')}</span><div class="bigbar"><span class="${making.percent == null ? 'busy' : ''}" style="width:${width}%"></span></div><span class="job-msg">${escape(message)}</span>${buttons}</div>${stall}`
    : `<div class="pcard">${making.failed || making.finished ? '' : `<img class="glow" src="${LOGO}" alt="">`}
        <ol class="chain-steps">${list}</ol>
        <div class="bigbar"><span class="${making.percent == null && !making.finished ? 'busy' : ''}" style="width:${width}%"></span></div>
        <p class="job-msg">${escape(message)}</p>${stall}
        ${making.log ? `<pre class="log" aria-label="Live log">${escape(making.log)}</pre>` : ''}
        <div class="row end">${buttons}</div>
        <button type="button" class="grip" aria-label="Resize"></button></div>`;
  const card = box.querySelector('.pcard');
  if (card) { applyCardPlace(card); wireCard(card); }
  const log = box.querySelector('.log');
  if (log) log.scrollTop = logScroll(previous, log.scrollHeight);
  box.querySelector('[data-x]')?.addEventListener('click', (e) => { e.target.disabled = true; making.cancel?.(); });
  box.querySelector('[data-report]')?.addEventListener('click', () => openReport($('stage')));   // the newest failure is this one
  box.querySelector('[data-copy]')?.addEventListener('click', () => copyDetails(making.why, making.fullLog));
  box.querySelector('[data-close]')?.addEventListener('click', () => { const keep = making.result; making = null; show(keep ?? current ?? assets[0] ?? null); });
}

async function startChain(plan, attach = null) {
  making = { plan, title: plan.description || plan.file?.name || 'New asset', done: [], current: null, made: {},
    percent: null, message: '', log: '', stepStarted: Date.now(), failed: false, finished: false, why: '', shown: null };
  ctx.onBusy(true);
  showMaking();
  const timer = setInterval(() => { if (viewingMaking && !making?.failed && !making?.finished) drawProgress(); }, 1000);
  const ui = {
    begin: () => {},
    step: (step) => { Object.assign(making, { current: step, percent: null, message: '', log: '', stepStarted: Date.now(), stalled: false }); renderLibrary(); if (viewingMaking) showMaking(); },
    cancelWith: (fn) => { making.cancel = fn; },
    progress: ({ event, percent, log, stalled }) => {
      Object.assign(making, { percent, message: event.message || event.phase || 'Working…', log: readableLog(log, 80), fullLog: log, stalled });
      if (viewingMaking) drawProgress();
    },
    done: (step, made, seconds) => { making.done.push(step); making.made = made; making.seconds = seconds || {}; renderLibrary(); if (viewingMaking) showMaking(); },
    cancelled: (step) => {
      Object.assign(making, { current: stoppedStep(making.current, step, making.plan.steps), failed: true, cancelled: true, why: 'Cancelled. Everything finished before this step is kept.', log: '', fullLog: '' });
      renderLibrary(); if (viewingMaking) showMaking();
    },
    fail: (step, why, log) => {
      Object.assign(making, { current: stoppedStep(making.current, step, making.plan.steps), failed: true, why, log: readableLog(log, 80), fullLog: log });
      renderLibrary(); if (viewingMaking) showMaking();
    },
    finish: (mine) => {
      making.finished = true;
      making.result = assets.find(mine) ?? null;
      // land on the finished asset, playing its first move if it has one
      if (viewingMaking && making.result) { playNext = making.plan.firstMove; const result = making.result; making = null; show(result); }
      else renderLibrary();
    },
  };
  try {
    await runChain(plan, { ui, attach, ctx: { url, reload: async () => { await refreshAssets(); } } });
  } finally {
    clearInterval(timer);
    ctx.onBusy(false);
  }
}

// a run keeps going on the server after its tab closes: a reopened studio picks it back up
async function runningChain() {
  try { return (await (await fetch('/api/chains')).json()).running ?? null; }
  catch { return null; }  // an older server without runs: nothing to resume
}

// open on a run still going, else the hashed route, else Library (or Create when empty)
async function boot() {
  usageNotice(() => openAbout($('stage')));   // also sends the daily count, unless sharing is off
  await loadTools();
  await loadLibrary(null, { pick: false });
  const running = await runningChain();
  if (openingView(running) === 'running') {
    if (!making) startChain({ steps: running.steps, description: running.title, firstMove: running.first_move, want: running.want }, running.id);
    return;
  }
  const route = parseRoute(location.hash);
  if (route.view === 'workspace' && route.assetId && showLinked()) return;
  if (route.view === 'create' || !assets.length) { openCreateSheet(); return; }
  showLibraryView();
}

// an agent's "open in the studio" link: studio.html#asset=<id>
function showLinked() {
  const id = linkedAssetId(location.hash);
  const asset = id && assets.find((a) => a.id === id);
  if (!asset) return false;
  show(asset);
  return true;
}
window.addEventListener('hashchange', async () => {
  const route = parseRoute(location.hash);
  if (route.view === 'library') { showLibraryView(); return; }
  if (route.view === 'create') { openCreateSheet(); return; }
  if (route.assetId && !assets.some((a) => a.id === route.assetId)) await refreshAssets();
  showLinked();
});

// rename: click the title, type, Enter (Escape keeps the old name). Only the Library's label
// changes; files keep their names.
$('vTitle').title = 'Click to rename';
$('vTitle').addEventListener('click', () => {
  if (!current || viewingMaking || $('vTitle').querySelector('input')) return;
  const asset = current;
  const input = document.createElement('input');
  input.className = 'rename';
  input.value = asset.name;
  input.maxLength = 80;
  input.setAttribute('aria-label', 'Name');
  $('vTitle').replaceChildren(input);
  input.focus();
  input.select();
  let done = false;
  const finish = async (save) => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    $('vTitle').textContent = asset.name;
    if (!save || name === asset.name) return;
    try {
      const response = await fetch(`/api/assets/${asset.id}/name`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) });
      if (!response.ok) throw new Error((await response.json()).error);
      await refreshAssets();
      if (current?.id === asset.id) $('vTitle').textContent = current.name;
    } catch { $('vTitle').textContent = asset.name; }
  };
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); });
  input.addEventListener('blur', () => finish(true));
});

// ------------------------------------------------------------------ Open a GLB
// look at any GLB from this computer: view only, nothing is copied into the Library
let openedUrl = null;

function openFile(file) {
  if (!file) return;
  stopCompare();
  clearPictureOverlay();
  viewer.setTool('clay', false);
  viewer.setTool('bones', false);
  $('originalInset').hidden = true;
  $('originalToggle').setAttribute('aria-pressed', 'false');
  setView('workspace');
  closeSheet($('stage'));
  current = null;
  viewingMaking = false;
  $('progress').hidden = true;
  renderLibrary();
  $('hideBtn').hidden = true;
  $('deleteBtn').hidden = true;
  $('mainBtn').hidden = true;
  $('stageBanner').hidden = true;
  $('sourcePics').hidden = true;
  $('stepNextRow').hidden = true;
  $('stepWhy').hidden = true;
  $('ultraDetailPanel').hidden = true;
  $('journeySteps').innerHTML = '';
  $('versionSwitch').hidden = true;
  $('journeyNext').hidden = true;
  $('stepHeading').textContent = 'Local GLB';
  renderModelSwitch(null);
  setDownload(null);
  $('sideKind').textContent = '';
  $('vTitle').textContent = file.name;
  if (!isModelFile(file.name)) {
    $('vMeta').textContent = '';
    $('steps').innerHTML = '';
    viewer.setClips([]);
    viewer.showEmpty('Only GLB files open here. To make a picture into 3D, use + Create.');
    return;
  }
  $('vMeta').textContent = 'Opened from your computer · not in your Library';
  $('steps').innerHTML = '<li class="hint opened-note">Just looking. To rig, animate or finish this model, use + Create and start from "3D model".</li>';
  if (openedUrl) URL.revokeObjectURL(openedUrl);
  openedUrl = URL.createObjectURL(file);
  viewer.setFacing(null);
  viewer.setClips([]);
  viewer.load(openedUrl, { label: file.name, autoplay: true });
}

$('openBtn').addEventListener('click', () => $('openFile').click());
$('openFile').addEventListener('change', (event) => { openFile(event.target.files[0]); event.target.value = ''; });
// a file dropped anywhere opens in the viewer, instead of the browser downloading it.
// Create's sheet takes its own drops first (and marks them handled).
window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => {
  if (event.defaultPrevented) return;
  event.preventDefault();
  openFile(event.dataTransfer?.files?.[0]);
});

$('guideBtn').addEventListener('click', () => openStageSheet(() => openGuide($('stage'))));
$('activityBtn').addEventListener('click', () => openStageSheet(() => openActivity($('stage'))));
$('addonsBtn').addEventListener('click', () => openStageSheet(() => openAddons($('stage'))));
$('newsBtn').addEventListener('click', () => openStageSheet(() => openNews($('stage'), $('newsBtn'))));
refreshNews($('newsBtn'));   // the count only: the list opens when the person asks
$('aboutBtn').addEventListener('click', () => openStageSheet(() => openAbout($('stage'))));
$('reportBtn').addEventListener('click', () => openStageSheet(() => openReport($('stage'))));

boot();
