import {conditionDensityPainter, withSegmentFootprints} from './condition-geometry.js?v=29';
import {conditionControls, conditionMeasure} from './conditions.js?v=32';
import {unpackSweep} from './sweep.js?v=23';
import {makeScoreQuery, unpackConditionModel} from './math.js?v=23';
import {makeDiversity} from './diversity.js?v=27';
import {arrow, autoSamplingView, chart, cleanContours, clip, connectScoreTips, colorbar, densityOutlineTest, densityFieldMask, drawFieldGrid, drawTrees,
  fieldColors, fieldGrid, grid, heatmap, marker, number, samplingDensityAt, scoreHead, surface} from './plots.js?v=29';

const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const dataURL = name => new URL('../data/' + name, import.meta.url);
const cache = new Map();

async function request(name) {
  // Generated assets and their metadata share stable URLs across data revisions.
  const url = dataURL(name);
  const options = {cache: 'no-cache'};
  let result;
  try {
    result = await fetch(url, options);
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
    // A local static server can drop a connection during a burst of trajectory requests.
    await new Promise(resolve => setTimeout(resolve, 200));
    result = await fetch(url, options);
  }
  if (!result.ok) throw new Error(`${name} · HTTP ${result.status}`);
  return result;
}

function binary(name, length) {
  if (!cache.has(name)) {
    const pending = request(name).then(async response => {
      const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
      const buffer = await new Response(stream).arrayBuffer();
      if (buffer.byteLength !== length * 4) throw new Error('Unexpected data shape in ' + name);
      return new Float32Array(buffer);
    }).catch(error => {
      cache.delete(name);
      throw error;
    });
    cache.set(name, pending);
    // Retain recent assets, while in-flight calls keep their own references.
    if (cache.size > 12) cache.delete(cache.keys().next().value);
  }
  return cache.get(name);
}

const state = {
  target: 'A', condition: 'A', w: 8, targetSigma: 0.01, step: 68, playing: false,
  overlays: new Set(['cfg']),
  fieldView: 'density', scoreDetailOpen: false,
  sample: {id: null, point: null}, fpPoint: [0, 0], residual: 'normalized',
  allTrajectories: true, autoZoom: false, magnification: 1, region: null,
};

const sampleCanvas = $('guided');
const cohortColors = {'A left': '#2866a5', 'A right': '#ae4585', 'B left': '#128574', 'B right': '#ad8016'};
const activeStyle = {color: '#193f53', dash: []};
const pathStyles = {
  0: {color: '#79534a', dash: [3, 3]}, 0.5: {color: '#aa741d', dash: []},
  1: {color: fieldColors.conditional, dash: [5, 4]}, 2: {color: '#107d88', dash: []},
  4: {color: '#8156a1', dash: []}, 8: {color: '#245995', dash: []}, 16: {color: '#923b66', dash: []},
};
const scoreFields = Object.keys(fieldColors);
const maskLagFrames = 3;
const msPerSavedFrame = 80;
const msPerGuidanceUnit = 880;
const plotUnitsPerScore = 0.004;
const scoreLabels = {unconditional: 'Unconditional', conditional: 'Conditional', cfg: 'CFG'};
const fpPlots = [];
const plotsBySection = {
  sampling: [sampleCanvas],
  distribution: [$('tilt'), $('actual'), $('difference')],
  consistency: [$('magnitude'), $('residual')],
};
let manifest, targetProfiles, query, trees, selection, comparison, diversity, pending = 0, samplingTicket = 0, activePlotFrame = -1;
let samplingDensityFrames, conditions, conditionUI;
const targetDensities = new Map();
const samplingContourCache = new Map();
let compareRequested = false;
const scoreCache = new Map();
let resizeRequest, playbackRequest, fullSamplingView, samplePlot;
let regionDrag, sweepRequest;
const sweepCache = new Map();
const branchData = new Map();
let referenceCohorts;
const spatialModels = new Map();

async function loadConditionModel(event) {
  if (!event.model) return;
  const {file, counts} = event.model;
  if (spatialModels.has(file + '/0')) return;
  const values = await binary(file, 6 * d3.sum(counts));
  unpackConditionModel(spatialModels, event.model, values);
}

function conditionProfile() {
  return conditions.events[state.condition].profiles?.[state.targetSigma] ?? targetProfiles[state.targetSigma];
}

function chooseCondition(id) {
  if (state.condition === id && selection) return;
  setPlaying(false);
  state.condition = id;
  const url = new URL(location.href);
  if (url.searchParams.has('condition')) {
    url.searchParams.set('condition', id);
    history.replaceState(null, '', url);
  }
  conditionUI.select(id);
  refreshComparison();
  loadSampling();
}

function tag(w = state.w) {
  return state.target + '-' + w;
}

function closest(frames, step) {
  let i = 0;
  while (i + 1 < frames.length && Math.abs(frames[i + 1] - step) < Math.abs(frames[i] - step)) i++;
  return i;
}

// Map the continuous playhead onto the saved solver schedule in either direction.
function valueAt(values, index) {
  const lo = Math.floor(index), fraction = index - lo;
  return fraction ? values[lo] + fraction * (values[lo + 1] - values[lo]) : values[lo];
}

function samplingFrame() {
  const frames = manifest.displayFrames;
  const lo = d3.bisectRight(frames, state.step) - 1;
  return lo === frames.length - 1 ? lo : lo + (state.step - frames[lo]) / (frames[lo + 1] - frames[lo]);
}

function nearestNoiseStep(sigma) {
  return manifest.displayFrames.reduce((best, step) =>
    Math.abs(manifest.noise[step] - sigma) < Math.abs(manifest.noise[best] - sigma) ? step : best);
}

function pressed(selector, value, key) {
  all(selector).forEach(button => button.setAttribute('aria-pressed', button.dataset[key] === String(value)));
}

function status(section, message, busy) {
  $(section + '-status').textContent = message;
  $(section + '-explorer').setAttribute('aria-busy', String(busy));
}

function updateControls() {
  const measurements = conditionProfile().weights;
  const branchW = measurements[closest(measurements, state.w)];
  const diagnosticIndex = closest(manifest.presets, state.w);
  for (const name of ['sampling', 'diversity', 'distribution', 'consistency']) {
    $(name + '-strength').value = state.w;
    $(name + '-strength').setAttribute('aria-valuetext', 'w = ' + state.w);
    $(name + '-weight').value = state.w;
    if (name === 'diversity') {
      $('diversity-measurement').textContent = `Branch counts at w = ${branchW} · target σ = ${state.targetSigma}`;
    } else if (name !== 'sampling') {
      $(name + '-measurement').textContent = `Nearest measured w = ${manifest.presets[diagnosticIndex]} · target σ = 0 · Tree ${state.target} (all branches)`;
    }
  }
  $('guided-label').textContent = `w = ${state.w}`;
  $('guided-title').textContent = state.w === 0 ? 'Unconditional flow'
    : state.w === 1 ? 'Conditional flow' : 'CFG flow';
  $('guided-subtitle').textContent = state.w === 1 ? (conditions.events[state.condition].model ? 'Conditional score · Gaussian start' : 'Exact conditional score · Gaussian start')
    : state.w === 0 ? 'Unconditional score · Gaussian start' : state.w < 1 ? 'Interpolated score · Gaussian start' : 'Extrapolated score · Gaussian start';
  const i = samplingFrame();
  const j = closest(manifest.comparisonFrames, state.step);
  $('sampling-frame').value = i;
  const saved = number(state.step);
  const sigma = valueAt(manifest.noise, state.step), time = number(sigma ** 2);
  $('sampling-frame').setAttribute('aria-valuetext', `Time ${time}, sampling step ${saved} of ${manifest.solver.steps}`);
  $('sampling-noise').value = `t = ${time} · step ${saved}/${manifest.solver.steps}`;
  const event = conditions.events[state.condition];
  const band = event.family === 'band';
  const bandRegions = band && $('band-shading').value === 'regions';
  $('band-shading-control').hidden = !band;
  $('clean-geometry-key').hidden = !event.family;
  $('band-noise-key').hidden = !bandRegions;
  const noisyCondition = event.family === 'subtree' || event.family === 'path' || band;
  $('condition-area-label').textContent = bandRegions ? (event.positive ? 'Centerlines' : 'Edges')
    : noisyCondition ? 'Conditional density' : 'Selected branch area';
  $('condition-other-label').textContent = bandRegions ? (event.positive ? 'Excluded edges' : 'Excluded centerlines')
    : 'Complement density';
  const effectiveSigma = number(Math.hypot(sigma, state.targetSigma));
  $('sampling-density-guide').textContent = bandRegions
    ? `At effective σ = ${effectiveSigma}, the shaded contours follow the current densities. Each center band spans the middle half of its branch’s noisy cross-section. The dashed line encloses 95% of the selected density.`
    : noisyCondition
    ? `Orange contours enclose 95%, 80% and 50% of the conditional density at the current effective σ = ${effectiveSigma}. `
      + (band ? 'Noise lets the centerline and edge densities overlap.' : 'The condition card shows the density at the endpoint.')
    : event.family ? 'Orange fills the selected branches across their full width. The shading includes the current conditional density and each selected segment’s clean 95% contour. The three contour levels enclose 95%, 80% and 50% of the current conditional density.'
    : i === 0
    ? 'All strengths share these Gaussian starting points. Orange outlines show the noisy density of the selected condition.'
    : sigma === 0 ? 'Orange outlines show the density of the selected condition at the chosen target noise. Sampling ends here. The arrows show the endpoint scores.'
      : 'Orange outlines show the density of the selected condition at the current noise level.';
  for (const name of ['distribution', 'consistency']) {
    $(name + '-frame').value = j;
    $(name + '-frame').setAttribute('aria-valuetext', 'Noise sigma ' + number(manifest.noise[manifest.comparisonFrames[j]]));
    $(name + '-noise').value = `σ = ${number(manifest.noise[manifest.comparisonFrames[j]])}`;
  }
}

function showWeight() {
  updateControls();
  if (!selection?.samplePath) return;
  const {byWeight, scratch, weights, stats} = selection;
  selection.trajectory = byWeight.get(state.w) ?? selection.samplePath(state.w, scratch);
  const measured = weights[closest(weights, state.w)];
  const event = conditions.events[state.condition], profile = stats.classes[state.condition].profiles[measured];
  const measure = conditionMeasure(event, profile, stats.particles, stats.classes[state.condition].targetGroups);
  $('sweep-readout').textContent = `${event.title} · ${measure || (profile.effective?.toFixed(2) ?? '—') + ' effective groups within the condition'} at w = ${measured}`;
  diversity.update(stats, weights, state.condition, measured, state.targetSigma, conditions.events[state.condition]);
  conditionUI.compare(state.targetSigma, state.w);
  renderSampling();
}

function selectWeight(w) {
  stopSweep();
  setPlaying(false);
  state.w = w;
  showWeight();
  refreshComparison();
}

function updatePlayButton(id, axis, active) {
  const button = $(id);
  const icon = active ? 'Ⅱ' : '▶';
  button.innerHTML = `<span aria-hidden="true">${icon}</span> ${active ? 'Pause' : 'Play'} ${axis}`;
  button.setAttribute('aria-pressed', String(active));
}

function stopSweep() {
  cancelAnimationFrame(sweepRequest);
  sweepRequest = null;
  updatePlayButton('play-weight', 'w', false);
}

function toggleSweep() {
  if (sweepRequest != null) {
    stopSweep();
    return;
  }
  if (!selection?.samplePath) return;
  setPlaying(false);
  setAllTrajectories(true);
  if (state.autoZoom && samplePlot) {
    state.autoZoom = $('zoom').checked = false;
    state.region = {center: samplePlot.center, bound: fullSamplingView.bound};
    setMagnification(fullSamplingView.bound / samplePlot.bound);
  }
  const maximum = selection.weights.at(-1);
  const from = state.w >= maximum ? 0 : state.w;
  const start = performance.now();
  updatePlayButton('play-weight', 'w', true);
  function tick(now) {
    const w = Math.min(maximum, from + Math.max(0, now - start) / msPerGuidanceUnit);
    state.w = Math.round(w * 1000) / 1000;
    showWeight();
    refreshComparison();
    if (w < maximum) sweepRequest = requestAnimationFrame(tick);
    else stopSweep();
  }
  tick(start);
}

function loadMaps(ready, ticket) {
  const compareSections = ['distribution', 'consistency'];
  const length = manifest.comparisonFrames.length * manifest.grid ** 2;
  for (const name of compareSections) {
    status(name, `Loading class ${ready.target} · w = ${ready.w}…`, true);
  }
  return Promise.all([binary(ready.chosen.density, 3 * length),
    binary(manifest.common[ready.target].magnitude, length)])
    .then(([density, magnitude]) => {
      if (ticket !== pending) return;
      Object.assign(ready, {density, magnitude});
      for (const name of compareSections) status(name, '', false);
      renderComparison(true);
    }).catch(error => {
      if (ticket !== pending) return;
      ready.failed = true;
      for (const name of compareSections) {
        status(name, `Could not load data. Select the preset again to retry. ${error.message}`, false);
      }
    });
}

function refreshComparison() {
  const target = state.target, w = manifest.presets[closest(manifest.presets, state.w)];
  if (comparison?.target === target && comparison.w === w && !comparison.failed) return;
  const ticket = ++pending;
  const ready = {chosen: manifest.datasets[tag(w)], target, w};
  comparison = ready;
  updateControls();
  activePlotFrame = -1;

  fpPlots.length = 0;
  for (const name of ['distribution', 'consistency']) {
    for (const canvas of plotsBySection[name]) surface(canvas, 1);
  }
  for (const id of ['js-chart', 'fp-chart', 'fp-values', 'fp-point', 'condition', 'baseline-note', 'tilt-color', 'actual-color',
    'difference-color', 'magnitude-color', 'residual-color']) $(id).replaceChildren();
  $('js-value').value = $('fp-value').value = '—';
  if (compareRequested) loadMaps(ready, ticket);
}

function sweepPaths(profile, target) {
  const {file, scale, offset, weights = profile.weights} = profile.sweeps[target];
  if (!sweepCache.has(file)) {
    const pending = request(file).then(async response => {
      const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
      return unpackSweep(await new Response(stream).arrayBuffer(), weights, manifest.displayFrames.length,
        manifest.particles, scale, offset);
    }).catch(error => {
      if (sweepCache.get(file) === pending) sweepCache.delete(file);
      throw error;
    });
    sweepCache.set(file, pending);
    if (sweepCache.size > 2) sweepCache.delete(sweepCache.keys().next().value);
  }
  return sweepCache.get(file);
}

function branchStats(file) {
  if (!branchData.has(file)) {
    branchData.set(file, request(file).then(response => response.json()).catch(error => {
      branchData.delete(file);
      throw error;
    }));
  }
  return branchData.get(file);
}

async function wholeTreeCohorts() {
  if (referenceCohorts) return referenceCohorts;
  const profile = conditions.events.all.profiles[0.01];
  const [stats, referencePath] = await Promise.all([branchStats(profile.diversity), sweepPaths(profile, 'all')]);
  const {branches, referenceGroups} = stats.classes.all;
  const labels = referenceGroups.map(group => {
    const {label, cohort} = branches[group];
    return label[0] + ' ' + cohort.toLowerCase();
  });
  const cohorts = Object.fromEntries(Object.keys(cohortColors).map(label => [label, []]));
  const starts = referencePath(0).subarray(0, 2 * manifest.particles);
  for (const tree of ['A', 'B']) {
    const ids = d3.range(labels.length).filter(id => labels[id][0] === tree);
    const trunk = tree + ' trunk';
    // Extend each first-fork color into its own tree's trunk using shared Gaussian starts.
    const neighbors = d3.quadtree(ids.filter(id => labels[id] !== trunk),
      id => starts[2 * id], id => starts[2 * id + 1]);
    for (const id of ids) {
      const source = labels[id] === trunk ? neighbors.find(starts[2 * id], starts[2 * id + 1]) : id;
      cohorts[labels[source]].push(id);
    }
  }
  referenceCohorts = cohorts;
  return cohorts;
}

// Fallback for datasets that predate the compact endpoint contour file.
async function endpointDensity(event, spread) {
  const meta = event.contours?.frames.find(frame => frame.sigma === spread) ?? targetProfiles[spread].contours;
  const values = await binary(event.contours?.file ?? meta.file, event.contours?.length ?? 2 * meta.side ** 2);
  return {meta, contours: cleanContours(values, meta)};
}

async function conditionDensityFrames(event, spread) {
  if (event.contours) {
    const {file, length, frames} = event.contours;
    const values = await binary(file, length);
    return frames.filter(meta => meta.sigma >= spread).map(meta => ({sigma: meta.sigma, meta, values}));
  }
  if (!samplingDensityFrames) {
    const profile = manifest.samplingContours;
    const values = await binary(profile.file, profile.length);
    samplingDensityFrames = profile.frames.flatMap((meta, i) => meta
      ? [{sigma: manifest.noise[manifest.displayFrames[i]], meta, values}] : []);
    if (profile.ceiling) samplingDensityFrames.push({sigma: profile.ceiling.sigma, meta: profile.ceiling, values});
    samplingDensityFrames.sort((a, b) => a.sigma - b.sigma);
  }
  const meta = targetProfiles[spread].contours;
  if (!targetDensities.has(spread)) {
    const values = await binary(meta.file, 2 * meta.side ** 2);
    targetDensities.set(spread, {sigma: spread, meta, values});
  }
  return [targetDensities.get(spread), ...samplingDensityFrames.filter(frame => frame.sigma > spread)];
}

async function loadSampling() {
  const ticket = ++samplingTicket;
  stopSweep();
  const target = state.condition, spread = state.targetSigma;
  const event = conditions.events[target], profile = conditionProfile();
  pressed('[data-target-sigma]', spread, 'targetSigma');
  conditionUI.setNoise(spread, $('band-shading').value === 'regions');
  scoreCache.clear();
  samplingContourCache.clear();
  clearRegionDrag();
  selection = samplePlot = null;
  surface(sampleCanvas, 1);
  $('score-detail').hidden = $('path-legend').hidden = $('path-probability').hidden = true;
  $('score-example').disabled = $('play-weight').disabled = true;
  $('particle-heading').textContent = $('particle-description').textContent = $('sweep-readout').textContent = '';
  $('probe-values').replaceChildren();
  diversity.setReady(false);
  $('diversity').querySelector('.diversity-content').hidden = true;
  $('diversity-status').textContent = 'Loading branch statistics…';
  updateControls();
  status('sampling', `Loading trajectories · target σ = ${spread} · ${event.title}…`, true);
  try {
    const [samplePath, densityFrames, stats, cohorts] = await Promise.all([
      sweepPaths(profile, target),
      conditionDensityFrames(event, spread),
      branchStats(profile.diversity),
      wholeTreeCohorts(),
      loadConditionModel(event),
    ]);
    if (ticket !== samplingTicket) return;
    const fixedPath = target === 'all' ? samplePath(0) : null;
    const byWeight = new Map(manifest.presets.map(w => [w, fixedPath ?? samplePath(w)]));
    const scratch = new Float32Array(manifest.displayFrames.length * manifest.particles * 2);
    const summary = stats.classes[target];
    if (target === 'all' && !summary.profiles[0]) {
      summary.profiles = Object.fromEntries(profile.weights.map(w => [w, summary.profiles[1]]));
    }
    selection = {
      samplePath, scratch, framePoints: new Float32Array(2 * manifest.particles), byWeight,
      weights: profile.weights, densityFrames, spread, stats, cohorts,
      paintDensity: conditionDensityPainter(event, conditions.geometry), layer: 'A',
    };
    if (state.sample.id === null && state.sample.point === null) {
      const {bound} = fullSamplingView;
      const reference = byWeight.get(1);
      const firstVisible = reference.subarray(0, 2 * manifest.particles).findIndex((x, i) =>
        i % 2 === 0 && Math.abs(x) < bound && Math.abs(reference[i + 1]) < bound);
      state.sample.id = Math.max(0, firstVisible / 2);
    }
    status('sampling', '', false);
    $('score-example').disabled = $('play-weight').disabled = false;
    $('diversity-status').textContent = '';
    $('diversity').querySelector('.diversity-content').hidden = false;
    diversity.setReady(true);
    showWeight();
  } catch (error) {
    if (ticket !== samplingTicket) return;
    $('diversity-status').textContent = 'Select the target noise again to retry.';
    status('sampling', `Could not load data. Select the target noise again to retry. ${error.message}`, false);
  }
}

function traceParticle({id, from, to}) {
  if (!selection?.trajectory) return;
  const weights = selection.weights;
  selectWeight(weights[closest(weights, state.w)]);
  state.sample = {id, point: null, transition: {condition: state.condition, w: state.w, spread: state.targetSigma, from, to}};
  state.scoreDetailOpen = true;
  fitSamplingView(pathView([...selection.byWeight.values(), selection.trajectory], id));
  setStep(manifest.displayFrames.at(-1));
  sampleCanvas.focus({preventScroll: true});
  sampleCanvas.scrollIntoView({block: 'center'});
}

function positions(values, frame, index) {
  const lo = Math.floor(frame), t = frame - lo;
  const stride = manifest.particles * 2, start = lo * stride + index * 2;
  const x = values[start], y = values[start + 1];
  return t ? [x + t * (values[start + stride] - x), y + t * (values[start + stride + 1] - y)] : [x, y];
}

function particleRow(values, frame, scratch) {
  const stride = scratch.length, lo = Math.floor(frame), start = lo * stride;
  const t = frame - lo;
  if (t === 0) return values.subarray(start, start + stride);
  for (let i = 0; i < stride; i++) {
    const a = values[start + i];
    scratch[i] = a + t * (values[start + i + stride] - a);
  }
  return scratch;
}

function gridScores(frame, sigma, plot, density, lateDetail, scorePerCell, lattice) {
  const key = [frame, state.fieldView, plot.width, plot.height, plot.center, plot.bound].join(':');
  if (!scoreCache.has(key)) {
    const arrows = plot.fieldPoints.map(point => ({point, fields: query(point, sigma, state.condition, state.w)}));
    if (density) {
      for (const arrow of arrows) {
        arrow.level = lattice.pointLevel?.(arrow.point) ?? 0;
        arrow.opacity = lattice.pointLevel && arrow.level > lattice.level ? lattice.blend : 1;
        const {guidance, logConditional} = arrow.fields;
        // Within a dense branch, favor a readable local vector over a nearly stationary neighbor.
        const legibility = Math.min(1, Math.hypot(...arrow.fields.conditional) / scorePerCell);
        arrow.priority = Math.log1p(Math.hypot(...guidance)) + lateDetail * (logConditional + legibility);
      }
      // Reserve space for established arrows before a new midpoint can compete for it.
      arrows.sort((a, b) => a.level - b.level || b.priority - a.priority);
    }
    const contourCount = 1 + Math.round(2 * lateDetail);
    scoreCache.set(key, {arrows, clearSegment: density && densityOutlineTest(plot, density, selection.layer, contourCount)});
    if (scoreCache.size > 16) scoreCache.delete(scoreCache.keys().next().value);
  }
  const grid = scoreCache.get(key);
  for (const {fields} of grid.arrows) {
    fields.cfg = state.w === 0 ? fields.unconditional
      : fields.conditional.map((value, i) => value + (state.w - 1) * fields.guidance[i]);
  }
  return grid;
}

function tracePath(plot, values, frame, particle) {
  const {ctx, x, y} = plot;
  const stride = manifest.particles * 2;
  let offset = particle * 2;
  ctx.beginPath();
  ctx.moveTo(x(values[offset]), y(values[offset + 1]));
  for (let step = 1; step <= frame; step++) {
    offset += stride;
    ctx.lineTo(x(values[offset]), y(values[offset + 1]));
  }
  if (!Number.isInteger(frame)) {
    const [px, py] = positions(values, frame, particle);
    ctx.lineTo(x(px), y(py));
  }
  ctx.stroke();
}

function pathView(trajectories, particle) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const values of trajectories) {
    for (let i = 2 * particle; i < values.length; i += 2 * manifest.particles) {
      minX = Math.min(minX, values[i]);
      maxX = Math.max(maxX, values[i]);
      minY = Math.min(minY, values[i + 1]);
      maxY = Math.max(maxY, values[i + 1]);
    }
  }
  return {center: [(minX + maxX) / 2, (minY + maxY) / 2], bound: 0.58 * Math.max(maxX - minX, maxY - minY, 0.1)};
}

function drawSelectedPaths(plot, frame, id) {
  const {ctx, x, y} = plot;
  ctx.lineCap = ctx.lineJoin = 'round';
  const order = manifest.presets.filter(w => w !== state.w).concat(state.w);
  for (const w of order) {
    const path = w === state.w ? selection.trajectory : selection.byWeight.get(w);
    const {color, dash} = pathStyles[w] ?? activeStyle;
    ctx.strokeStyle = color;
    ctx.lineWidth = w === state.w ? 3 : 1.8;
    ctx.setLineDash(dash);
    tracePath(plot, path, frame, id);
    const [px, py] = positions(path, frame, id);
    ctx.beginPath();
    ctx.arc(x(px), y(py), 2.8, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
  }
  ctx.setLineDash([]);
  const [sx, sy] = positions(selection.trajectory, 0, id);
  const px = x(sx), py = y(sy);
  ctx.fillStyle = '#254536';
  ctx.fillRect(px - 2.5, py - 2.5, 5, 5);
  ctx.font = '600 10px "DM Sans", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.strokeStyle = '#fffefa';
  ctx.lineWidth = 3;
  ctx.strokeText('Start', px + 5, py - 1);
  ctx.fillText('Start', px + 5, py - 1);
}

function updatePathLegend(frame, fields, sigma) {
  const {id, transition} = state.sample;
  $('path-legend').hidden = !transition;
  const readout = $('path-probability');
  readout.hidden = !transition || !state.scoreDetailOpen || state.w === 1;
  if (!transition) return;
  const hasEndpoints = transition.spread === selection.spread && transition.condition === state.condition && transition.w === state.w;
  for (const entry of $('path-legend').children) {
    const current = entry.id === 'active-path-entry';
    entry.hidden = current && Object.hasOwn(pathStyles, state.w);
    const w = current ? state.w : Number(entry.dataset.pathWeight);
    const branch = hasEndpoints && (w === 1 ? transition.from : w === state.w ? transition.to : null);
    entry.textContent = branch ? `w = ${w} ends in ${branch}` : `w = ${w}`;
    entry.setAttribute('aria-current', String(!entry.hidden && w === state.w));
  }
  if (readout.hidden) return;
  const reference = query(positions(selection.byWeight.get(1), frame, id), sigma, state.condition, 1);
  const percent = value => (100 * value).toFixed(1) + '%';
  readout.textContent = `Condition probability P(${conditions.events[state.condition].title} | xₜ) at this step · ${percent(reference.posterior)} at w = 1 · ${percent(fields.posterior)} at w = ${state.w}`;
}

function gridScoreNames(plot, point, fields, names, limit, clearSegment, scale, compact) {
  if (!clearSegment && limit === Infinity) return names;
  const origin = [plot.x(point[0]), plot.y(point[1])];
  return names.filter(name => {
    const [vx, vy] = fields[name];
    if (Math.hypot(vx, vy) > limit) return false;
    if (!clearSegment) return true;
    const dx = scale * vx, dy = -scale * vy;
    const end = [origin[0] + dx, origin[1] + dy];
    return clearSegment(origin, end) && scoreHead(dx, dy, compact)
      .every(([hx, hy]) => clearSegment(end, [end[0] + hx, end[1] + hy]));
  });
}

// Space each flow independently, so toggling another overlay preserves its visible arrows.
function reserveCloseupArrow({neighbors, occupied}, plot, point, vector, radius, scale, slices) {
  const [vx, vy] = vector;
  const length = Math.hypot(vx, vy);
  if (neighbors.some(other => Math.hypot(point[0] - other.point[0], point[1] - other.point[1]) < radius
    && vx * other.vector[0] + vy * other.vector[1] > 0.94 * length * other.length)) return false;

  const x = plot.x(point[0]), y = plot.y(point[1]);
  const dx = scale * vx, dy = -scale * vy;
  const boxes = [];
  // Short boxes along the shaft leave the empty corners of long diagonal arrows available.
  for (let i = 0; i < slices; i++) {
    const a = i / slices, b = (i + 1) / slices;
    const box = {
      left: x + Math.min(a * dx, b * dx) - 3, right: x + Math.max(a * dx, b * dx) + 3,
      top: y + Math.min(a * dy, b * dy) - 3, bottom: y + Math.max(a * dy, b * dy) + 3,
    };
    if (occupied.some(other => other.left <= box.right && other.right >= box.left
      && other.top <= box.bottom && other.bottom >= box.top)) return false;
    boxes.push(box);
  }
  occupied.push(...boxes);
  neighbors.push({point, vector, length});
  return true;
}

function drawSamplingScores(plot, point, fields, names, options = {}) {
  for (const name of names) {
    arrow(plot, point, fields[name], fieldColors[name], options);
  }
  if (names.length === scoreFields.length) {
    const scores = [fields.unconditional];
    if (state.w > 0 && state.w < 1) scores.push(fields.cfg);
    scores.push(fields.conditional);
    if (state.w > 1) scores.push(fields.cfg);
    connectScoreTips(plot, point, scores, options);
  }
}

function drawScoreDetail(fields, location) {
  const svg = d3.select('#detail-vectors');
  const names = ['unconditional', 'conditional', 'cfg'];
  const limits = [0, 1].map(i => d3.extent([0, ...names.map(name => fields[name][i])]));
  const width = 230, height = 126, pad = 10;
  const spanX = limits[0][1] - limits[0][0], spanY = limits[1][1] - limits[1][0];
  const fit = Math.min((width - 2 * pad) / spanX, (height - 2 * pad) / spanY);
  // Use a common scale in powers of two. A moving tip can grow before the diagram refits.
  const scale = Number.isFinite(fit) ? 2 ** Math.floor(Math.log2(fit)) : 1;
  const ox = width / 2 - scale * (limits[0][1] + limits[0][0]) / 2;
  const oy = height / 2 + scale * (limits[1][1] + limits[1][0]) / 2;
  const tips = names.map(name => ({
    name, x: ox + scale * fields[name][0], y: oy - scale * fields[name][1],
  }));
  const [u, c, g] = tips;
  const last = state.w > 1 ? g : c;
  svg.select('.tip-line').attr('d', `M${u.x},${u.y}L${last.x},${last.y}`);
  svg.select('.vectors').selectAll('path').data(tips).join('path')
    .attr('stroke', d => fieldColors[d.name]).attr('stroke-width', (_, i) => 4.6 - i * 1.4)
    .attr('fill', 'none').attr('stroke-linejoin', 'round').attr('stroke-linecap', 'round')
    .attr('d', ({x, y}) => {
      const dx = x - ox, dy = y - oy, length = Math.hypot(dx, dy);
      if (length < 0.1) return null;
      const [a, b] = scoreHead(dx, dy, false);
      return `M${ox},${oy}L${x},${y}M${x + a[0]},${y + a[1]}L${x},${y}L${x + b[0]},${y + b[1]}`;
    });
  svg.select('.tips').selectAll('circle').data(tips).join('circle')
    .attr('cx', d => d.x).attr('cy', d => d.y).attr('r', (_, i) => 3.4 - i)
    .attr('fill', d => fieldColors[d.name]);
  svg.select('.origin').attr('cx', ox).attr('cy', oy);
  $('detail-position').textContent = `(${location.map(number).join(', ')}) · w = ${state.w}`;
  const barUnits = 2 ** Math.floor(Math.log2(44 / scale));
  svg.select('.scale-bar').attr('d', `M8,141h${barUnits * scale}`);
  svg.select('.scale-label').text(`${number(barUnits)} score units`);
  const overlap = Math.hypot(last.x - u.x, last.y - u.y) < 1;
  $('detail-relation').textContent = overlap ? 'All three tips coincide at this scale.'
    : state.w === 0 ? 'The CFG tip coincides with the unconditional tip.'
    : state.w === 1 ? 'The CFG tip coincides with the conditional tip.'
    : state.w < 1 ? `The CFG tip lies ${number(100 * state.w)}% of the way from unconditional to conditional.`
    : `CFG extends past conditional by ${number(state.w - 1)}× the unconditional-to-conditional gap.`;
}

function samplingDensity(frame) {
  const key = `${selection.spread}:${frame}`;
  if (!samplingContourCache.has(key)) {
    const sigma = valueAt(manifest.noise, valueAt(manifest.displayFrames, frame));
    const density = samplingDensityAt(selection.densityFrames, Math.hypot(sigma, selection.spread));
    samplingContourCache.set(key, {...density, contours: density.contours ?? cleanContours(density.values, density.meta)});
    if (samplingContourCache.size > 10) samplingContourCache.delete(samplingContourCache.keys().next().value);
  }
  return samplingContourCache.get(key);
}

function renderSampling() {
  if (!selection?.trajectory) return;
  const {trajectory, spread} = selection;
  const frame = samplingFrame();
  const sigma = valueAt(manifest.noise, valueAt(manifest.displayFrames, frame));
  const effectiveSigma = Math.hypot(sigma, spread);
  const density = samplingDensity(frame);
  const {id, point} = state.sample;
  const location = id === null ? point : positions(trajectory, frame, id);
  const progress = frame / Math.max(1, manifest.displayFrames.length - 1);
  const baseView = state.region ?? (state.autoZoom ? autoSamplingView(fullSamplingView.bound, progress, location) : fullSamplingView);
  $('auto-zoom-scale').textContent = state.autoZoom && !state.region ? `${number(fullSamplingView.bound / baseView.bound)}×` : '';
  const view = {center: baseView.center, bound: baseView.bound / state.magnification};
  const fieldsToDraw = scoreFields.filter(field => state.overlays.has(field));
  const plot = surface(sampleCanvas, view.bound, {center: view.center});
  const {ctx, x, y} = plot;
  const pixels = plot.bottom - plot.top;
  const xBound = (plot.right - plot.left) / (2 * plot.unit);
  const useDensity = state.fieldView === 'density';
  const lattice = fieldGrid({...view, xBound}, pixels, fullSamplingView.bound, useDensity ? effectiveSigma : null);
  const zoom = fullSamplingView.bound / view.bound;
  // Use sampling variance t here so target smoothing does not shift the onset of refinement.
  const lateDetail = useDensity ? Math.max(0, 1 - sigma ** 2 / 0.00124)
    * Math.max(0, Math.min(1, (zoom - 4) / 8)) : 0;
  const inCurrentBand = lateDetail > 0 ? densityFieldMask(density, selection.layer, -1, lateDetail) : null;
  const inCore = lateDetail > 0 ? densityFieldMask(density, selection.layer, 1, lateDetail) : null;
  const maskFrame = Math.max(0, frame - maskLagFrames);
  const inRegion = useDensity ? densityFieldMask(samplingDensity(maskFrame), selection.layer) : null;
  // A shared field scale makes score lengths comparable at every grid point and across weights.
  const absoluteScoreScale = plotUnitsPerScore * plot.unit;
  const fieldScale = useDensity ? Math.min(3, Math.max(0.22, 0.12 * effectiveSigma * plot.unit))
    : absoluteScoreScale;
  const rawLimit = useDensity ? 2.4 * lattice.referenceSpacing * plot.unit : Infinity;
  const filterSpacing = useDensity ? lattice.filterSpacing : 0;
  const scorePerCell = filterSpacing * plot.unit / fieldScale;
  const limit = lateDetail > 0 ? rawLimit + lateDetail * (Math.min(rawLimit, 4 * scorePerCell) - rawLimit) : rawLimit;
  const particles = particleRow(trajectory, frame, selection.framePoints);
  const points = lattice.xs.flatMap(x => lattice.ys.map(y => [x, y]));
  plot.fieldPoints = inRegion ? points.filter(p => inRegion(p) && (!inCurrentBand || inCurrentBand(p))) : points;
  samplePlot = plot;
  $('score-tip-key').hidden = fieldsToDraw.length !== scoreFields.length;
  $('score-tip-key').textContent = state.w > 1 ? 'Extrapolation' : state.w > 0 && state.w < 1 ? 'Interpolation' : 'Score tips';
  const scoreGrid = fieldsToDraw.length ? gridScores(frame, effectiveSigma, plot, useDensity ? density : null, lateDetail, scorePerCell, lattice) : null;
  if (state.fieldView === 'full') drawFieldGrid(plot, lattice);
  else grid(plot);
  selection.paintDensity(plot, density, $('band-shading').value === 'regions');
  const pinned = id === null;
  const probeInRegion = pinned || !inRegion || inRegion(location);
  const highlight = probeInRegion && Math.abs(location[0] - view.center[0]) <= xBound && Math.abs(location[1] - view.center[1]) <= view.bound;
  let selectedFields;

  clip(plot);
  if (state.allTrajectories) {
    for (const [name, ids] of Object.entries(selection.cohorts)) {
      ctx.strokeStyle = cohortColors[name] + '24';
      ctx.lineWidth = 0.8;
      if (frame > 0) {
        for (const id of ids) tracePath(plot, trajectory, frame, id);
      }
    }
    for (const [name, ids] of Object.entries(selection.cohorts)) {
      ctx.beginPath();
      for (const id of ids) {
        const px = x(particles[2 * id]), py = y(particles[2 * id + 1]);
        ctx.moveTo(px + 1.8, py);
        ctx.arc(px, py, 1.8, 0, 2 * Math.PI);
      }
      ctx.fillStyle = cohortColors[name] + 'd0';
      ctx.fill();
    }
  } else {
    ctx.beginPath();
    for (let i = 0; i < particles.length; i += 2) {
      const px = x(particles[i]), py = y(particles[i + 1]);
      ctx.moveTo(px + 1.22, py);
      ctx.arc(px, py, 1.22, 0, 2 * Math.PI);
    }
    ctx.fillStyle = '#263d337a';
    ctx.fill();
  }
  const fieldOpacity = state.allTrajectories ? 0.25 : 0.68;
  if (useDensity) {
    ctx.save();
    ctx.lineJoin = ctx.lineCap = 'round';
  }
  const closeupLayout = lateDetail > 0
    ? Object.fromEntries(fieldsToDraw.map(name => [name, {occupied: [], neighbors: []}])) : null;
  const repeatRadius = 2.5 * filterSpacing * lateDetail;
  for (const {point, fields, opacity = 1} of scoreGrid?.arrows ?? []) {
    if (highlight && point[0] === location[0] && point[1] === location[1]) {
      selectedFields = fields;
      continue;
    }
    const {clearSegment} = scoreGrid;
    let names = gridScoreNames(plot, point, fields, fieldsToDraw, limit, clearSegment, fieldScale, true);
    if (closeupLayout && names.length) {
      const slices = inCore(point) ? 1 + Math.round(4 * lateDetail) : 1;
      names = names.filter(name => reserveCloseupArrow(closeupLayout[name], plot, point, fields[name],
        repeatRadius, fieldScale * lateDetail, slices));
    }
    ctx.globalAlpha = fieldOpacity * opacity;
    drawSamplingScores(plot, point, fields, names, {scale: fieldScale, compact: useDensity, clearSegment});
  }
  if (useDensity) ctx.restore();
  ctx.globalAlpha = 1;
  if (state.sample.transition && frame > 0) drawSelectedPaths(plot, frame, id);
  marker(plot, location);
  const fields = selectedFields ?? query(location, effectiveSigma, state.condition, state.w);
  const detail = $('score-detail');
  detail.hidden = !state.scoreDetailOpen;
  if (state.scoreDetailOpen) {
    // Leave room around the inspected point, including on narrow screens.
    const across = x(location[0]) / plot.width;
    if (across > 0.6 || across < 0.4) detail.classList.toggle('at-left', across > 0.6);
    drawScoreDetail(fields, location);
  }
  const probeScores = pinned ? scoreFields : probeInRegion
    ? gridScoreNames(plot, location, fields, fieldsToDraw, limit, scoreGrid?.clearSegment, fieldScale, false) : [];
  const probeScale = pinned ? absoluteScoreScale : fieldScale;
  if (highlight) {
    drawSamplingScores(plot, location, fields, probeScores, {
      highlight: true, scale: probeScale, clearSegment: pinned ? null : scoreGrid?.clearSegment,
    });
    if (pinned) {
      // Nested tips identify coincident scores at w = 0 or 1 and at zero-length vectors.
      ['unconditional', 'conditional', 'cfg'].forEach((name, i) => {
        const [vx, vy] = fields[name];
        ctx.beginPath();
        ctx.arc(x(location[0]) + probeScale * vx, y(location[1]) - probeScale * vy, 3.8 - i * 1.25, 0, 2 * Math.PI);
        ctx.fillStyle = fieldColors[name];
        ctx.fill();
      });
    }
  }
  ctx.restore();
  $('field-view-caption').textContent = useDensity ? `Density region · mask at step ${number(valueAt(manifest.displayFrames, maskFrame))} · ${lattice.xs.length} × ${lattice.ys.length} grid · ${number(fieldScale)} px/unit · raw cutoff ≤ ${number(limit)} units` : `Full grid · ${plotUnitsPerScore} plot units per score unit`;
  updatePathLegend(frame, fields, effectiveSigma);
  $('particle-heading').textContent = id === null ? 'Pinned point' : `Particle ${id + 1}`;
  $('particle-description').textContent = `· (x, y) = (${number(location[0])}, ${number(location[1])}) · w = ${state.w}`;
  if (pinned) $('particle-description').textContent += ` · Point scale ${plotUnitsPerScore} plot units per score unit`;
  $('probe-values').innerHTML = (pinned ? scoreFields : fieldsToDraw).map(name => {
    const norm = Math.hypot(...fields[name]);
    const hidden = probeScores.includes(name) ? '' : '<small>hidden</small>';
    return `<li style="--probe-color:${fieldColors[name]}">${scoreLabels[name]} <strong>${number(norm)}</strong>${hidden}</li>`;
  }).join('');
}

function setFieldView(view) {
  state.fieldView = view;
  pressed('[data-field-view]', view, 'fieldView');
  const guides = {
    full: 'Full grid keeps each arrow tip at the same plot coordinates as you zoom. The grid expands with the view and adds midpoints at 1.5×, 3×, 6× and 12× zoom.',
    density: `Grid points use the selected condition’s 95% density region from up to ${maskLagFrames} saved frames earlier. The spacing changes gradually from 1× to 2×. At higher zoom, new arrows fade in between existing ones. Each flow uses the same length and contour checks whether shown alone or together. Late close-ups favor dense branch interiors, space out parallel arrows and avoid inner contours.`,
  };
  $('field-view-guide').textContent = guides[view];
}

// A shared tilted Gaussian keeps the backdrop, lattice and directions identical
// in both schematics. Only the density mask changes which origins are shown.
function drawCoveragePreviews() {
  const cx = 54, cy = 26, rx = 35, ry = 15, angle = -18 * Math.PI / 180;
  const cos = Math.cos(angle), sin = Math.sin(angle);
  for (const button of all('[data-field-view]')) {
    const svg = d3.select(button).select('svg');
    const cloud = svg.append('g').attr('transform', `translate(${cx} ${cy}) rotate(-18)`);
    for (const radius of [1, 0.64]) {
      cloud.append('ellipse').attr('rx', radius * rx).attr('ry', radius * ry);
    }
    const arrows = d3.path();
    for (const y of [8, 20, 32, 44]) {
      for (const x of [6, 18, 30, 42, 54, 66, 78, 90, 102]) {
        const u = ((x - cx) * cos + (y - cy) * sin) / rx;
        const v = (-(x - cx) * sin + (y - cy) * cos) / ry;
        if (button.dataset.fieldView === 'density' && u * u + v * v > 1) continue;
        const dx = -u / rx * cos + v / ry * sin, dy = -u / rx * sin - v / ry * cos;
        const length = Math.hypot(dx, dy), ax = dx / length, ay = dy / length;
        const ex = x + 6 * ax, ey = y + 6 * ay;
        arrows.moveTo(x, y); arrows.lineTo(ex, ey);
        arrows.moveTo(ex - 2.4 * ax - 1.5 * ay, ey - 2.4 * ay + 1.5 * ax);
        arrows.lineTo(ex, ey);
        arrows.lineTo(ex - 2.4 * ax + 1.5 * ay, ey - 2.4 * ay - 1.5 * ax);
      }
    }
    svg.append('path').attr('d', arrows.toString());
  }
}

function renderComparison(force = false) {
  if (!comparison?.density) return;
  const j = closest(manifest.comparisonFrames, state.step);
  if (j === activePlotFrame && !force) return;
  activePlotFrame = j;
  const n = manifest.grid, count = n * n, base = j * count * 3;
  const bound = manifest.bounds[j], sigma = manifest.noise[manifest.comparisonFrames[j]];
  const frames = comparison.chosen.frames, m = frames[j];
  const {densityMax, differenceLimit, residualLimit, weightedLimit, magnitudeLimit} = manifest.common[state.target].frames[j];
  const tilt = comparison.density.subarray(base, base + count);
  const actual = comparison.density.subarray(base + count, base + 2 * count);
  const weighted = comparison.density.subarray(base + 2 * count, base + 3 * count);
  const magnitude = comparison.magnitude.subarray(j * count, (j + 1) * count);
  const peak = Math.max(...tilt);
  const coefficient = 0.5 * comparison.w * (1 - comparison.w);
  const weightedView = state.residual === 'weighted';

  const displayMap = (id, fn, limit, signed, units, mask) => {
    const plot = surface($(id), bound, {square: true});
    grid(plot);
    heatmap(plot, n, fn, limit, signed, mask, id === 'magnitude' || id === 'residual');
    colorbar($(id + '-color'), limit, signed, units);
    return plot;
  };
  displayMap('tilt', i => tilt[i], densityMax, false, 'Density · per unit area');
  displayMap('actual', i => actual[i], densityMax, false, 'Density · per unit area');
  displayMap('difference', i => actual[i] - tilt[i], differenceLimit, true, 'Density difference · per unit area');
  fpPlots[0] = displayMap('magnitude', i => magnitude[i], magnitudeLimit, false, 'Squared score · inverse area');
  fpPlots[1] = displayMap('residual', weightedView ? i => weighted[i] : i => coefficient * (magnitude[i] - m.meanM),
    weightedView ? weightedLimit : residualLimit, true,
    weightedView ? 'Density per unit variance-time' : 'Inverse variance-time',
    weightedView ? undefined : i => tilt[i] < peak * manifest.tolerance.maskRelative);
  if ($('fp-contours').checked) {
    for (const plot of fpPlots) drawTrees(plot, trees, manifest.contours, state.target);
  }
  for (const plot of fpPlots) marker(plot, state.fpPoint);
  $('residual-subtitle').textContent = weightedView ? 'F · density-weighted residual' : 'R · normalized lecture condition';
  const zero = comparison.w === 0 || comparison.w === 1;
  const significant = m.fp > Math.max(manifest.tolerance.residualDisplay, 5 * m.directWeightedError);
  $('condition').classList.toggle('warning', !zero && significant);
  $('condition').textContent = zero ? 'Consistent by theory · R ≡ 0'
    : significant ? 'Nonzero residual detected' : 'Below numerical resolution at this noise level';
  $('js-value').value = number(m.js) + ' nats';
  $('fp-value').value = number(m.fp);
  const baselines = m.baseline.length ? m.baseline : [
    ...manifest.datasets[tag(0)].frames[j].baseline, ...manifest.datasets[tag(1)].frames[j].baseline,
  ];
  const baselineLabel = m.baseline.length === 1 ? 'Independent matched-tilt start'
    : zero ? 'Direct GMM sampling range' : 'Direct GMM controls (w = 0, 1)';
  $('baseline-note').textContent = `${manifest.samples.toLocaleString()} particles · ${baselineLabel} ${number(Math.min(...baselines))}${baselines.length > 1 ? '–' + number(Math.max(...baselines)) : ''} nats`;
  const series = (key) => [...new Set([0, 1, comparison.w])].sort((a, b) => Number(a === comparison.w) - Number(b === comparison.w))
    .map(w => ({label: 'w = ' + w, selected: w === comparison.w, values: manifest.datasets[tag(w)].frames.map(d => d[key])}));
  const onSelect = index => setStep(manifest.comparisonFrames[Math.max(0, Math.min(index, manifest.comparisonFrames.length - 1))]);
  chart($('js-chart'), series('js'), j, 'nats', onSelect);
  chart($('fp-chart'), series('fp'), j, 'per variance-time', onSelect);

  const result = query(state.fpPoint, sigma, state.target, comparison.w);
  const local = result.guidance[0] ** 2 + result.guidance[1] ** 2;
  const r = coefficient * (local - m.meanM);
  const logTilt = comparison.w * result.logConditional + (1 - comparison.w) * result.logUnconditional - m.logZ;
  const values = [
    ['M(x)', local], ['Tilted mean of M', m.meanM], ['w(1−w)/2', coefficient],
    ['Normalized R(x)', r], ['Weighted F(x)', Math.exp(logTilt) * r], ['Tilted log-density', logTilt],
  ];
  $('fp-point').value = `(x, y) = (${number(state.fpPoint[0])}, ${number(state.fpPoint[1])}) · t = ${number(sigma ** 2)}`;
  $('fp-values').innerHTML = values.map(([name, value]) =>
    `<div><dt>${name}</dt><dd title="${value}">${number(value)}</dd></div>`).join('');
}

function renderHero() {
  const plot = surface($('hero-plot'), manifest.contours.bound * 0.94, {hero: true});
  grid(plot, false);
  drawTrees(plot, trees, manifest.contours, 'A', true);
}

function setStep(step) {
  if (step === undefined) return;
  state.step = step;
  updateControls();
  renderSampling();
  renderComparison();
}

function setPlaying(active) {
  if (active) stopSweep();
  state.playing = active;
  cancelAnimationFrame(playbackRequest);
  updatePlayButton('play', 'time', active);
  if (!active) return;
  if (state.step === manifest.noise.length - 1) setStep(0);
  const frames = manifest.displayFrames;
  const startFrame = samplingFrame();
  const start = performance.now();
  function tick(now) {
    if (!state.playing) return;
    const frame = Math.min(frames.length - 1, startFrame + Math.max(0, now - start) / msPerSavedFrame);
    setStep(valueAt(frames, frame));
    if (frame < frames.length - 1) playbackRequest = requestAnimationFrame(tick);
    else setPlaying(false);
  }
  playbackRequest = requestAnimationFrame(tick);
}

function pointOn(plot, event) {
  if (!plot || event.offsetX < plot.left || event.offsetX > plot.right ||
      event.offsetY < plot.top || event.offsetY > plot.bottom) return null;
  return plot.point(event.offsetX, event.offsetY);
}

function setMagnification(value) {
  state.magnification = value;
  $('sampling-zoom').value = value;
  $('sampling-zoom-value').value = `${number(value)}×`;
  scoreCache.clear();
}

function fitSamplingView(region = null) {
  clearRegionDrag();
  state.region = region;
  setMagnification(1);
}

function clearRegionDrag() {
  regionDrag = null;
  sampleCanvas.classList.remove('is-panning');
}

function canvasPointer(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

function pinScores(point) {
  state.sample = {id: null, point};
  state.scoreDetailOpen = true;
  renderSampling();
}

function connectSamplingPointer(canvas) {
  canvas.addEventListener('wheel', event => {
    const plot = samplePlot;
    const anchor = pointOn(plot, event);
    if (!anchor || !event.deltaY || regionDrag) return;
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? plot.height : 1;
    const current = fullSamplingView.bound / plot.bound;
    // A fitted view can extend beyond the slider range. Start from its actual scale.
    const minZoom = Math.min(Number($('sampling-zoom').min), current);
    const maxZoom = Math.max(Number($('sampling-zoom').max), current);
    const zoom = Math.max(minZoom, Math.min(maxZoom, current * Math.exp(-0.002 * unit * event.deltaY)));
    if (zoom === current && !state.autoZoom) return;
    const ratio = current / zoom;
    const center = anchor.map((v, i) => v + ratio * (plot.center[i] - v));
    state.region = {center, bound: fullSamplingView.bound};
    state.autoZoom = $('zoom').checked = false;
    setMagnification(zoom);
    renderSampling();
  }, {passive: false});
  canvas.addEventListener('pointerdown', event => {
    const plot = samplePlot;
    if (!event.isPrimary || event.button !== 0 || regionDrag || !pointOn(plot, event) || !selection?.trajectory) return;
    setPlaying(false);
    canvas.setPointerCapture(event.pointerId);
    canvas.focus({preventScroll: true});
    regionDrag = {pointerId: event.pointerId, plot, start: canvasPointer(canvas, event), moved: false};
  });
  function pan(event) {
    const {plot, start} = regionDrag;
    const [x, y] = canvasPointer(canvas, event);
    const dx = x - start[0], dy = y - start[1];
    if (!regionDrag.moved && Math.hypot(dx, dy) < 5) return;
    if (!regionDrag.moved) {
      regionDrag.moved = true;
      canvas.classList.add('is-panning');
      if (state.autoZoom && !state.region) setMagnification(fullSamplingView.bound / plot.bound);
      state.autoZoom = $('zoom').checked = false;
    }
    state.region = {center: [plot.center[0] - dx / plot.unit, plot.center[1] + dy / plot.unit],
      bound: plot.bound * state.magnification};
    renderSampling();
  }
  canvas.addEventListener('pointermove', event => {
    if (regionDrag?.pointerId === event.pointerId) pan(event);
  });
  canvas.addEventListener('pointerup', event => {
    if (regionDrag?.pointerId !== event.pointerId) return;
    pan(event);
    if (!regionDrag.moved) {
      pinScores(regionDrag.plot.point(...canvasPointer(canvas, event)));
    }
    clearRegionDrag();
  });
  for (const name of ['pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(name, event => {
      if (regionDrag?.pointerId === event.pointerId) clearRegionDrag();
    });
  }
}

function setAllTrajectories(value) {
  state.allTrajectories = value;
  $('all-trajectories').setAttribute('aria-pressed', String(value));
  $('all-trajectories-note').hidden = $('cohort-key').hidden = !value;
  const url = new URL(location.href);
  if (!value) url.searchParams.set('trajectories', 'off');
  else if (url.searchParams.get('trajectories') === 'off') url.searchParams.delete('trajectories');
  if (url.href !== location.href) history.replaceState(null, '', url);
}

function connect() {
  for (const w of manifest.presets) {
    const entry = document.createElement('span');
    entry.dataset.pathWeight = w;
    entry.style.setProperty('--path-color', pathStyles[w].color);
    entry.style.setProperty('--path-style', pathStyles[w].dash.length ? 'dashed' : 'solid');
    $('path-legend').append(entry);
  }
  const activeEntry = document.createElement('span');
  activeEntry.id = 'active-path-entry';
  activeEntry.style.setProperty('--path-color', activeStyle.color);
  $('path-legend').append(activeEntry);
  for (const slider of all('[data-control=strength]')) {
    const max = targetProfiles[state.targetSigma].weights.at(-1);
    slider.max = max;
    slider.nextElementSibling.lastElementChild.textContent = max;
    slider.addEventListener('input', () => selectWeight(slider.valueAsNumber));
  }
  $('band-shading').addEventListener('change', () => {
    conditionUI.setNoise(state.targetSigma, $('band-shading').value === 'regions');
    updateControls();
    renderSampling();
  });
  $('play-weight').addEventListener('click', toggleSweep);
  for (const button of all('[data-weight-bound]')) {
    const bound = Number($('sampling-strength')[button.dataset.weightBound]);
    button.textContent = `w = ${bound}`;
    button.addEventListener('click', () => selectWeight(bound));
  }
  for (const name of Object.keys(plotsBySection)) {
    const slider = $(name + '-frame');
    const frames = name === 'sampling' ? manifest.displayFrames : manifest.comparisonFrames;
    slider.max = frames.length - 1;
    if (name === 'sampling') slider.addEventListener('keydown', event => {
      const direction = {ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1}[event.key];
      if (!direction) return;
      event.preventDefault();
      const frame = direction > 0 ? Math.floor(slider.valueAsNumber) + 1 : Math.ceil(slider.valueAsNumber) - 1;
      slider.value = Math.min(frames.length - 1, Math.max(0, frame));
      slider.dispatchEvent(new Event('input'));
    });
    slider.addEventListener('input', () => {
      stopSweep();
      setPlaying(false);
      setStep(valueAt(frames, slider.valueAsNumber));
    });
  }
  for (const value of Object.keys(targetProfiles)) {
    const spread = Number(value);
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.targetSigma = value;
    button.textContent = value;
    button.addEventListener('click', () => {
      if (state.targetSigma === spread && selection?.trajectory) return;
      state.targetSigma = spread;
      loadSampling();
    });
    $('target-noise').append(button);
  }
  $('target-noise-control').hidden = Object.keys(targetProfiles).length === 0;
  drawCoveragePreviews();
  setFieldView(state.fieldView);
  for (const button of all('[data-field-view]')) button.addEventListener('click', () => {
    setFieldView(button.dataset.fieldView);
    renderSampling();
  });
  $('score-example').addEventListener('click', () => {
    setPlaying(false);
    const event = conditions.events[state.condition];
    const point = event.ranges ? conditions.geometry[event.ranges[0][0] / 8].segment[4]
      : event.family === 'band' ? conditions.geometry[0].segment[4]
      : [0.15, -0.30];
    if (samplePlot && (samplePlot.x(point[0]) < samplePlot.left || samplePlot.x(point[0]) > samplePlot.right
      || samplePlot.y(point[1]) < samplePlot.top || samplePlot.y(point[1]) > samplePlot.bottom)) {
      fitSamplingView();
    }
    pinScores(point);
  });
  for (const button of all('[data-overlay]')) button.addEventListener('click', () => {
    const key = button.dataset.overlay;
    if (state.overlays.has(key)) state.overlays.delete(key);
    else state.overlays.add(key);
    button.setAttribute('aria-pressed', String(state.overlays.has(key)));
    renderSampling();
  });
  $('play').addEventListener('click', () => { if (state.playing || selection?.trajectory) setPlaying(!state.playing); });
  $('reset').addEventListener('click', () => {
    stopSweep();
    setPlaying(false);
    fitSamplingView();
    setStep(0);
  });
  $('fit-sampling-view').addEventListener('click', () => {
    state.autoZoom = $('zoom').checked = false;
    fitSamplingView();
    renderSampling();
  });
  $('final').addEventListener('click', () => { stopSweep(); setPlaying(false); setStep(manifest.noise.length - 1); });
  for (const [name, color] of Object.entries(cohortColors)) {
    const swatch = document.createElement('span');
    swatch.style.setProperty('--dot', color);
    swatch.textContent = name;
    $('cohort-key').append(swatch);
  }
  $('all-trajectories-note').textContent = `The ${manifest.particles.toLocaleString()} paths keep their A + B subtree colors across conditions and guidance strengths. Particles ending on a shared trunk in the reference run take the color of the nearest Gaussian start among particles reaching a branch on the same tree.`;
  $('all-trajectories').addEventListener('click', () => {
    setAllTrajectories(!state.allTrajectories);
    renderSampling();
  });
  $('zoom').addEventListener('change', event => {
    state.autoZoom = event.target.checked;
    fitSamplingView();
    renderSampling();
  });
  $('sampling-zoom').addEventListener('input', event => {
    if (state.playing) setPlaying(false);
    clearRegionDrag();
    setMagnification(event.target.valueAsNumber);
    renderSampling();
  });
  $('fp-contours').addEventListener('change', () => renderComparison(true));
  for (const button of all('[data-residual]')) button.addEventListener('click', () => {
    state.residual = button.dataset.residual;
    pressed('[data-residual]', state.residual, 'residual');
    renderComparison(true);
  });
  connectSamplingPointer(sampleCanvas);
  function closeScoreDetail() {
    state.scoreDetailOpen = false;
    renderSampling();
    sampleCanvas.focus({preventScroll: true});
  }
  $('close-score-detail').addEventListener('click', closeScoreDetail);
  sampleCanvas.parentElement.addEventListener('keydown', event => {
    if (event.key === 'Escape' && state.scoreDetailOpen) {
      event.preventDefault();
      closeScoreDetail();
    }
  });
  sampleCanvas.addEventListener('keydown', event => {
    if (!selection?.trajectory || !['ArrowLeft', 'ArrowRight', 'Enter', ' '].includes(event.key)) return;
    event.preventDefault();
    if (event.key.startsWith('Arrow')) {
      const count = manifest.particles;
      const direction = event.key === 'ArrowRight' ? 1 : -1;
      state.sample = {id: ((state.sample.id ?? 0) + direction + count) % count, point: null};
    }
    state.scoreDetailOpen = true;
    renderSampling();
  });
  [$('magnitude'), $('residual')].forEach((canvas, i) => {
    canvas.addEventListener('click', event => {
      const point = pointOn(fpPlots[i], event);
      if (!point) return;
      state.fpPoint = point;
      renderComparison(true);
    });
    canvas.addEventListener('keydown', event => {
      const deltas = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1]};
      if (!deltas[event.key] || !fpPlots[i]) return;
      event.preventDefault();
      const bound = fpPlots[i].bound;
      state.fpPoint = state.fpPoint.map((value, k) => Math.max(-bound, Math.min(bound,
        value + deltas[event.key][k] * bound / 20)));
      renderComparison(true);
    });
  });
  const resize = new ResizeObserver(() => {
    clearRegionDrag();
    cancelAnimationFrame(resizeRequest);
    resizeRequest = requestAnimationFrame(() => {
      renderHero();
      renderSampling();
      diversity?.resize();
      renderComparison(true);
    });
  });
  resize.observe(document.querySelector('.hero-plot'));
  resize.observe(sampleCanvas);
  const visibility = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    visibility.disconnect();
    compareRequested = true;
    if (comparison) loadMaps(comparison, pending);
  }, {rootMargin: '480px 0px'});
  visibility.observe($('distribution'));
  visibility.observe($('consistency'));
}

function setupNavigation() {
  const sections = all('main section[id]');
  const links = all('.site-header nav a');
  const track = () => {
    let current = sections[0].id;
    for (const section of sections) if (section.getBoundingClientRect().top < 170) current = section.id;
    for (const link of links) {
      if (link.hash === '#' + current) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  };
  addEventListener('scroll', track, { passive: true });
  track();
}

for (const element of all('[data-tex]')) {
  if (globalThis.katex) {
    globalThis.katex.render(element.dataset.tex, element, {throwOnError: false, output: 'htmlAndMathml'});
  } else {
    element.textContent = element.dataset.tex;
  }
}
setupNavigation();

async function start() {
  try {
    const [m, d, profiles, catalog] = await Promise.all([
      request('manifest.json').then(response => response.json()),
      request('gmm.json').then(response => response.json()),
      request('target-noise/sweeps.json').then(response => response.json()),
      request('conditions/index.json').then(response => response.json()),
    ]);
    manifest = {...m, presets: m.presets.filter(w => Object.hasOwn(pathStyles, w))};
    fullSamplingView = {center: [0, 0], bound: 1.5 * Math.sqrt(m.initialization.displayVariance)};
    targetProfiles = profiles;
    catalog.geometry = withSegmentFootprints(catalog.geometry, d.components);
    conditions = catalog;
    const [cleanDensity, metrics, families, previews] = await Promise.all([
      binary(m.contours.file, 2 * m.contours.side ** 2),
      request(catalog.comparison).then(response => response.json()),
      Promise.all((catalog.families ?? []).map(file => request(file).then(r => r.json()))),
      request('conditions/target-previews.json.gz?v=2')
        .then(r => new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).json())
        .catch(() => ({})), // Older datasets can read the endpoint rasters directly.
    ]);
    for (const family of families) {
      Object.assign(catalog.events, family.events);
      for (const [spread, rows] of Object.entries(family.comparison)) Object.assign(metrics[spread], rows);
    }
    const params = new URLSearchParams(location.search);
    const requested = params.get('condition');
    if (requested && Object.hasOwn(catalog.events, requested)) {
      state.condition = requested;
    } else if (!catalog.events[state.condition]) state.condition = 'A';
    query = makeScoreQuery(d, catalog.events, spatialModels);
    trees = cleanContours(cleanDensity, m.contours);
    $('component-count').textContent = (2 * m.dataset.componentsPerClass).toLocaleString() + ' Gaussian components';
    state.step = nearestNoiseStep(0.12);
    diversity = makeDiversity($('diversity'), selectWeight, traceParticle);
    renderHero();
    conditionUI = conditionControls(catalog, metrics, previews, endpointDensity, chooseCondition);
    conditionUI.select(state.condition);
    connect();
    setAllTrajectories(params.get('trajectories') !== 'off');
    refreshComparison();
    await loadSampling();
  } catch (error) {
    for (const section of Object.keys(plotsBySection)) {
      status(section, `Unable to load the explorer. Serve the repository over HTTP and check the generated data. ${error.message}`, false);
    }
    $('diversity-status').textContent = 'Unable to load branch statistics.';
  }
}
start();
