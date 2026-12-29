// Pure view-routing and Library card metadata helpers for the Studio.
// No DOM here, so Node tests import this exact file.

import { engineOf, linkedAssetId, nextStep, statusText, stepCount, stepState, STEPS } from './library.js';
import { canSkin } from './skins.js';

const STEP_WHY = {
  picture: 'The front and back pictures your 3D model is built from.',
  model: 'Turns your picture into a 3D sculpt. Pixal3D and TRELLIS.2 can build a fast grey shape first; other engines build shape and paint together.',
  paint: 'Paints colour and textures onto your saved 3D shape (without rebuilding the geometry).',
  finished: 'Cleans up the mesh, sets the triangle budget, and bakes sharp textures.',
  parts: 'Splits your 3D model into separate, selectable textured parts (helmet, armor, boots) before rigging or export.',
  rigged: 'Places a skeleton inside your character so it can bend and move.',
  animated: 'Adds preset animations you can preview and export.',
  skins: 'Repaints your finished model with a brand-new outfit or look.',
};

/** Ordered journey steps for the left rail of the Asset Workspace. */
export function journeySteps(asset) {
  const isPropSet = asset.kind === 'prop set';
  const baseSteps = isPropSet
    ? STEPS.slice(0, stepCount(asset))
    : [
        STEPS[0],
        { id: 'model', label: '3D shape' },
        { id: 'paint', label: 'Paint' },
        STEPS[2],
        STEPS[3],
        STEPS[4],
      ];
  const total = baseSteps.length;
  const paintDone = Boolean(!asset.shape_only && (asset.model || asset.finished || asset.rigged));
  const paintReady = Boolean(asset.shape_only && asset.shape_cache && asset.picture);

  const core = baseSteps.map((step, i) => {
    const state = step.id === 'paint'
      ? (paintDone ? 'done' : paintReady ? 'now' : 'later')
      : stepState(asset, step.id);
    return {
      id: step.id,
      label: step.id === 'finished' && isPropSet ? 'Split props' : step.label,
      why: step.id === 'finished' && isPropSet
        ? 'Cuts the prop sheet into separate game-ready models.'
        : STEP_WHY[step.id],
      state,
      number: i + 1,
      total,
      optional: false,
    };
  });
  if (!isPropSet) {
    const hasModel = Boolean(asset.finished || asset.model);
    const finIdx = core.findIndex((s) => s.id === 'finished');
    if (finIdx !== -1) {
      core.splice(finIdx + 1, 0, {
        id: 'parts',
        label: 'Split parts',
        why: STEP_WHY.parts,
        state: asset.parts ? 'done' : hasModel ? 'optional' : 'later',
        number: null,
        total,
        optional: true,
        available: hasModel,
      });
    }
    const available = canSkin(asset);
    const count = (asset.skins || []).length;
    const blockedReason = available
      ? null
      : !asset.finished
        ? 'Finish this model first to make skins.'
        : 'Skins work on models built with Pixal3D. Make the 3D model with Pixal3D and finish it to paint new outfits on the same mesh.';
    core.push({
      id: 'skins',
      label: 'Skins',
      why: STEP_WHY.skins,
      state: count ? 'done' : available ? 'optional' : 'later',
      number: total + 1,
      total,
      optional: true,
      available,
      blockedReason,
    });
  }
  return core;
}

/** Which step to focus when opening an asset: the furthest completed step, or the first ready step. */
export function defaultActiveStep(asset) {
  if (!asset) return 'picture';
  const list = journeySteps(asset).filter((s) => !s.optional);
  const done = list.filter((s) => s.state === 'done');
  if (done.length) return done[done.length - 1].id;
  return list.find((s) => s.state === 'now')?.id || list[0]?.id || 'picture';
}

/** Next actionable step after the current asset state, or null when finished. */
export function journeyNextHint(asset) {
  if (!asset) return '';
  if (asset.shape_only && !asset.finished) return 'Next: Paint';
  const nxt = nextStep(asset);
  if (!nxt) return 'Ready to export';
  const label = nxt.id === 'finished' && asset.kind === 'prop set' ? 'Split props' : nxt.label;
  return `Next: ${label}`;
}

/** Sibling versions in the same asset family for the workspace version switcher. */
export function familyVersionPills(asset, assets = []) {
  if (!asset) return [];
  const key = asset.family || asset.id;
  const members = assets.filter((a) => (a.family || a.id) === key && (!a.hidden || a.id === asset.id));
  if (members.length < 2) return [];
  return [...members]
    .sort((a, b) => (a.version || 0) - (b.version || 0))
    .map((m) => ({
      id: m.id,
      label: `v${m.version || 1}${m.main ? ' ★' : ''}`,
      title: statusText(m),
      current: m.id === asset.id,
    }));
}

/** Parse the URL hash into a Studio route. Supports existing `#asset=<id>` links. */
export function parseRoute(hash = '') {
  const raw = String(hash || '').trim();
  const assetId = linkedAssetId(raw);
  if (assetId) return { view: 'workspace', assetId };
  if (raw === '#create') return { view: 'create', assetId: null };
  if (raw === '#library') return { view: 'library', assetId: null };
  return { view: null, assetId: null };
}

/** Build the URL hash for a Studio view. */
export function routeHash(view, assetId = null) {
  if (view === 'workspace' && assetId) return `#asset=${encodeURIComponent(assetId)}`;
  if (view === 'create') return '#create';
  return '#library';
}

/** Whether clicking an asset card in the Library should open its workspace. */
export function shouldOpenFromLibrary(asset, { current = null, viewingMaking = false, activeView = 'library' } = {}) {
  return Boolean(asset && (asset !== current || viewingMaking || activeView !== 'workspace'));
}

/** Plain-language badge, tone and metadata for a Library grid card. */
export function libraryCardMeta(asset) {
  const core = journeySteps(asset).filter((s) => !s.optional);
  const done = core.filter((s) => s.state === 'done').length;
  const total = core.length;
  const status = statusText(asset);
  const isDone = done >= total;
  const tone = isDone ? 'done' : asset.model || asset.finished || asset.rigged ? 'in-progress' : 'picture';
  const engine = asset.made_with || (asset.model ? engineOf(asset.model) : '');
  const stepSummary = asset.kind === 'prop set'
    ? (asset.props?.length ? `${asset.props.length} prop${asset.props.length === 1 ? '' : 's'}` : `${done} of ${total} steps`)
    : `${done} of ${total} steps`;
  return {
    status,
    tone,
    stepSummary,
    engine,
  };
}
