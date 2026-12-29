// Which of an asset's models the viewer can show, for the switcher above it.
//
// The Steps panel's "View" links do the same job, but they sit in a crowded column and only
// appear when a step's file differs from the latest one. So after opening the raw 3D model
// there is no obvious way back to Finished: the Finished row offers nothing, because it is
// what the viewer would show by default. This lists every model the asset actually has.

const MODELS = [
  { step: 'model', label: '3D model' },
  { step: 'ultradetail_fast', label: 'Ultra Fast' },
  { step: 'ultradetail_fast_painted', label: 'Ultra Fast Painted' },
  { step: 'ultradetail_fast_baked', label: 'Ultra Fast Baked' },
  { step: 'ultradetail_best', label: 'Ultra Best' },
  { step: 'ultradetail_best_painted', label: 'Ultra Best Painted' },
  { step: 'ultradetail_best_baked', label: 'Ultra Best Baked' },
  { step: 'finished', label: 'Finished' },
  { step: 'parts', label: 'Parts' },
  { step: 'parts_colored', label: 'Parts (coloured)' },
  { step: 'rigged', label: 'Rigged' },
];

/** The models this asset has, in the order they were made. Empty for a picture or a prop set. */
export function modelChoices(asset) {
  if (!asset || asset.kind === 'prop set') return [];
  const files = {
    model: asset.model,
    ultradetail_fast: asset.ultradetail_fast,
    ultradetail_fast_painted: asset.ultradetail_fast_painted,
    ultradetail_fast_baked: asset.ultradetail_fast_baked,
    ultradetail_best: asset.ultradetail_best,
    ultradetail_best_painted: asset.ultradetail_best_painted,
    ultradetail_best_baked: asset.ultradetail_best_baked,
    finished: asset.finished,
    parts: asset.parts?.parts_glb,
    parts_colored: asset.parts?.colored_glb,
    rigged: asset.rigged,
  };
  return MODELS
    .map(({ step, label }) => ({ step, label, file: files[step] }))
    .filter((choice) => Boolean(choice.file));
}

/** Which chip is showing: the step picked by hand, else the step whose file the viewer shows
 *  by default (`latest`). Null when a picture is on screen instead of a model. */
export function activeChoice(choices, { step = null, latest = null } = {}) {
  if (step) return choices.find((choice) => choice.step === step)?.step ?? null;
  if (!latest) return null;
  return choices.find((choice) => choice.file === latest)?.step ?? null;
}
