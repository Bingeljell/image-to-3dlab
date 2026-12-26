// Pure helpers for Studio compare tools (picture overlay, Original inset, split-screen wipe).
// No DOM here, so Node tests import this exact file.

import { modelChoices } from './model-switch.js';
import { displayModel } from './library.js';

/** Clamp an opacity slider value (0..100) to CSS opacity (0..1). */
export function overlayOpacity(percent) {
  const n = Number(percent);
  if (!Number.isFinite(n)) return 0.45;
  return Math.max(0, Math.min(100, n)) / 100;
}

/** Clamp a wipe slider position (5..95) so both sides remain visible. */
export function wipePercent(percent) {
  const n = Number(percent);
  if (!Number.isFinite(n)) return 50;
  return Math.max(5, Math.min(95, Math.round(n)));
}

/** Which source pictures an asset can show in the overlay / Original inset. */
export function sourcePictures(asset) {
  if (!asset) return { front: null, back: null };
  return {
    front: asset.picture || null,
    back: asset.back || asset.sides?.back || null,
  };
}

/** Build the list of models available for split-screen 3D comparison on an asset. */
export function compareTargets(asset, familyMembers = []) {
  if (!asset) return [];
  const items = [];
  const seen = new Set();
  for (const choice of modelChoices(asset)) {
    if (!choice.file || seen.has(choice.file)) continue;
    seen.add(choice.file);
    items.push({ id: `step:${choice.step}`, label: choice.label, file: choice.file });
  }
  for (const member of familyMembers) {
    if (!member || member.id === asset.id) continue;
    const file = displayModel(member);
    if (!file || seen.has(file)) continue;
    seen.add(file);
    items.push({ id: `ver:${member.id}`, label: `v${member.version} (${member.stage || 'version'})`, file });
  }
  return items;
}
