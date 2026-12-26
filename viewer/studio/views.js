// Pure view-routing and Library card metadata helpers for the Studio.
// No DOM here, so Node tests import this exact file.

import { doneCount, engineOf, linkedAssetId, statusText, stepCount } from './library.js';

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

/** Plain-language badge, tone and metadata for a Library grid card. */
export function libraryCardMeta(asset) {
  const done = doneCount(asset);
  const total = stepCount(asset);
  const status = statusText(asset);
  const isDone = done >= total;
  const tone = isDone ? 'done' : asset.model || asset.finished || asset.rigged ? 'progress' : 'picture';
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
