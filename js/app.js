import {makeScoreQuery} from './math.js';
import {makeDiversity} from './diversity.js';
import {arrow, chart, cleanContours, clip, colorbar, densityFieldMask, drawFieldGrid, drawGaussianPrior, drawTrees,
  fieldColors, fieldGrid, grid, gridTicks, heatmap, marker, number, samplingDensityAt, samplingViews, surface} from './plots.js';

const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const dataURL = name => new URL('../data/' + name, import.meta.url);
const cache = new Map();

async function request(name, {optional = false} = {}) {
  const result = await fetch(dataURL(name));
  if (optional && result.status === 404) return null;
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
  target: 'A', w: 8, targetSigma: 0, step: 68, playing: false,
  overlays: new Set(['cfg']),
  fieldView: 'full',
  sample: {id: null, point: null}, fpPoint: [0, 0], residual: 'normalized',
  trails: true, autoZoom: true, magnification: 1, region: null,
};

const sampleCanvas = $('guided');
const zoomBox = $('sampling-zoom-box');
const strengthSliders = all('[data-strength]');
const scoreFields = Object.keys(fieldColors);
const scoreLabels = {unconditional: 'Unconditional', conditional: 'Conditional', guidance: 'Guidance', cfg: 'CFG'};
const fpPlots = [];
const plotsBySection = {
  sampling: [sampleCanvas],
  distribution: [$('tilt'), $('actual'), $('difference')],
  consistency: [$('magnitude'), $('residual')],
};
let manifest, targetProfiles, query, trees, selection, diversity, pending = 0, samplingTicket = 0, activePlotFrame = -1;
let samplingDensityFrames;
const targetDensities = new Map();
const samplingContourCache = new Map();
let compareRequested = false;
const scoreCache = new Map();
let resizeRequest, playbackRequest, sampleBounds, samplePlot;
let regionDrag;

function tag(w = state.w) {
  return state.target + '-' + w;
}

function closest(frames, step) {
  let i = 0;
  while (i + 1 < frames.length && Math.abs(frames[i + 1] - step) < Math.abs(frames[i] - step)) i++;
  return i;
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
  syncStrength(state.w);
  pressed('[data-class]', state.target, 'class');
  $('guided-label').textContent = `w = ${state.w}`;
  $('guided-title').textContent = state.w === 0 ? 'Unconditional flow'
    : state.w === 1 ? 'Conditional flow' : 'CFG flow';
  $('guided-subtitle').textContent = state.w === 1 ? 'Exact conditional score · Gaussian start'
    : state.w === 0 ? 'Unconditional score · Gaussian start' : 'Extrapolated score · Gaussian start';
  const i = closest(manifest.displayFrames, state.step);
  const j = closest(manifest.comparisonFrames, state.step);
  $('sampling-frame').value = i;
  const saved = manifest.displayFrames[i];
  const sigma = manifest.noise[saved], time = number(sigma ** 2);
  $('sampling-frame').setAttribute('aria-valuetext', `Time ${time}, sampling step ${saved} of ${manifest.solver.steps}`);
  $('sampling-noise').value = `t = ${time} · step ${saved}/${manifest.solver.steps}`;
  $('sampling-density-guide').textContent = i === 0
    ? 'The dots start as a standard Gaussian. The 1σ circle has radius 1. Orange outlines show the noisy target class density.'
    : sigma === 0 ? 'Orange outlines show the target class density at the chosen target noise.'
      : 'Orange outlines show the target class density at the current noise level.';
  for (const name of ['distribution', 'consistency']) {
    $(name + '-frame').value = j;
    $(name + '-frame').setAttribute('aria-valuetext', 'Noise sigma ' + number(manifest.noise[manifest.comparisonFrames[j]]));
    $(name + '-noise').value = `σ = ${number(manifest.noise[manifest.comparisonFrames[j]])}`;
  }
}

function syncStrength(w) {
  for (const slider of strengthSliders) {
    slider.value = w;
    slider.parentElement.querySelector('output').value = w;
  }
}

function selectWeight(w) {
  if (state.playing) setPlaying(false);
  state.w = w;
  return loadSelection();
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
      for (const name of compareSections) {
        status(name, `Could not load data. Select the preset again to retry. ${error.message}`, false);
      }
    });
}

async function loadSelection() {
  const ticket = ++pending;
  const target = state.target, w = state.w;
  const chosen = manifest.datasets[tag()];
  const ready = {chosen, target, w};
  updateControls();
  activePlotFrame = -1;
  selection = ready;
  diversity?.update(target, w);
  fpPlots.length = 0;
  for (const name of ['distribution', 'consistency']) {
    for (const canvas of plotsBySection[name]) surface(canvas, 1);
  }
  for (const id of ['js-chart', 'fp-chart', 'fp-values', 'fp-point', 'condition', 'baseline-note', 'tilt-color', 'actual-color',
    'difference-color', 'magnitude-color', 'residual-color']) $(id).replaceChildren();
  $('js-value').value = $('fp-value').value = '—';
  await Promise.all([loadSampling(), compareRequested ? loadMaps(ready, ticket) : null]);
}

async function loadSampling() {
  const ticket = ++samplingTicket;
  const ready = selection, spread = state.targetSigma;
  const profile = targetProfiles[spread];
  const trajectory = w => profile ? profile.trajectories[tag(w)] : manifest.datasets[tag(w)].trajectory;
  const length = manifest.displayFrames.length * manifest.particles * 2;
  const contourMeta = profile?.contours ?? manifest.contours;
  pressed('[data-target-sigma]', spread, 'targetSigma');
  scoreCache.clear();
  clearRegionDrag();
  ready.trajectory = null;
  samplePlot = null;
  $('score-example').disabled = true;
  $('particle-heading').textContent = $('particle-description').textContent = '';
  $('probe-values').replaceChildren();
  diversity?.setReady(false);
  status('sampling', `Loading target σ = ${spread} · class ${ready.target} · w = ${ready.w}…`, true);
  try {
    const [reference, unguided, guided, densities] = await Promise.all([
      binary(trajectory(1), length), binary(trajectory(0), length), binary(trajectory(ready.w), length),
      targetDensities.has(spread) ? null : binary(contourMeta.file, 2 * contourMeta.side ** 2)]);
    if (ticket !== samplingTicket) return;
    if (densities) targetDensities.set(spread, {sigma: spread, meta: contourMeta, values: densities});
    const densityFrames = spread ? [targetDensities.get(spread),
      ...samplingDensityFrames.filter(frame => frame.sigma > spread)] : samplingDensityFrames;
    Object.assign(ready, {trajectory: guided, densityFrames, spread});
    sampleBounds = samplingViews([reference, unguided], manifest.particles, manifest.displayFrames.length,
      Math.sqrt(manifest.initialization.displayVariance));
    if (state.sample.id === null && state.sample.point === null) {
      const {bound} = sampleBounds.auto[0];
      const firstVisible = reference.subarray(0, 2 * manifest.particles).findIndex((x, i) =>
        i % 2 === 0 && Math.abs(x) < bound && Math.abs(reference[i + 1]) < bound);
      state.sample.id = Math.max(0, firstVisible / 2);
    }
    status('sampling', '', false);
    $('score-example').disabled = false;
    diversity?.setReady(true);
    renderSampling();
  } catch (error) {
    if (ticket !== samplingTicket) return;
    status('sampling', `Could not load data. Select the target noise again to retry. ${error.message}`, false);
  }
}

function traceParticle(id) {
  if (!selection?.trajectory) return;
  setPlaying(false);
  state.sample = {id, point: null};
  state.trails = $('trails').checked = true;
  if (state.targetSigma) {
    state.targetSigma = 0;
    loadSampling();
  }
  setStep(manifest.displayFrames.at(-1));
  sampleCanvas.focus({preventScroll: true});
  sampleCanvas.scrollIntoView({block: 'center'});
}

async function loadDiversity() {
  try {
    const data = await (await request('diversity.json')).json();
    diversity = makeDiversity($('diversity'), data, selectWeight, traceParticle);
    diversity.update(state.target, state.w);
    diversity.setReady(Boolean(selection?.trajectory));
    $('diversity-status').textContent = '';
  } catch (error) {
    $('diversity-status').textContent = `Could not load branch statistics. ${error.message}`;
  }
}

function positions(values, frame, index) {
  const start = (frame * manifest.particles + index) * 2;
  return [values[start], values[start + 1]];
}

function gridScores(frame, sigma, pixels, points) {
  const key = `${frame}:${state.fieldView}:${pixels}`;
  if (!scoreCache.has(key)) {
    scoreCache.set(key, points.map(point => ({point, fields: query(point, sigma, state.target, state.w)})));
    if (scoreCache.size > 16) scoreCache.delete(scoreCache.keys().next().value);
  }
  return scoreCache.get(key);
}

function tracePath(plot, values, frame, particle) {
  const {ctx, x, y} = plot;
  const start = positions(values, 0, particle);
  ctx.moveTo(x(start[0]), y(start[1]));
  for (let step = 1; step <= frame; step++) {
    const point = positions(values, step, particle);
    ctx.lineTo(x(point[0]), y(point[1]));
  }
}

function probeScore(fields, name) {
  return name === 'guidance' ? fields.guidance.map(value => state.w * value) : fields[name];
}

function drawSamplingScores(plot, point, fields, names, limit, highlight = false) {
  if (highlight && ['unconditional', 'guidance', 'cfg'].every(name =>
    names.includes(name) && Math.hypot(...probeScore(fields, name)) <= limit)) {
    arrow(plot, point, probeScore(fields, 'guidance'), '#7295b9', {
      offset: fields.unconditional, dash: [2, 3], highlight: true, head: false,
    });
  }
  for (const name of names) {
    const guide = name === 'guidance';
    const vector = probeScore(fields, name);
    if (Math.hypot(...vector) > limit) continue;
    arrow(plot, point, vector, fieldColors[name], {
      dash: guide ? [2, 1.5] : name === 'cfg' ? [3, 2] : null,
      highlight,
    });
  }
}

function samplingDensity(frame, effectiveSigma) {
  const key = `${selection.spread}:${frame}`;
  if (!samplingContourCache.has(key)) {
    const density = samplingDensityAt(selection.densityFrames, effectiveSigma);
    samplingContourCache.set(key, {...density, contours: density.contours ?? cleanContours(density.values, density.meta)});
    if (samplingContourCache.size > 10) samplingContourCache.delete(samplingContourCache.keys().next().value);
  }
  return samplingContourCache.get(key);
}

function renderSampling() {
  if (!selection?.trajectory) return;
  const {trajectory, spread} = selection;
  const frame = closest(manifest.displayFrames, state.step);
  const sigma = manifest.noise[manifest.displayFrames[frame]];
  const effectiveSigma = Math.hypot(sigma, spread);
  const density = samplingDensity(frame, effectiveSigma);
  const baseView = state.region ?? (state.autoZoom ? sampleBounds.auto[frame] : sampleBounds.full);
  const view = {center: baseView.center, bound: baseView.bound / state.magnification};
  const plot = surface(sampleCanvas, view.bound, {square: true, center: view.center});
  const {ctx, x, y} = plot;
  const pixels = plot.right - plot.left;
  const useDensity = state.fieldView === 'density';
  const lattice = fieldGrid(view, pixels, sampleBounds.full.bound / view.bound, useDensity ? effectiveSigma : null);
  const inRegion = useDensity ? densityFieldMask(density, state.target) : null;
  const limit = useDensity ? 1.5 * lattice.referenceSpacing * plot.unit : Infinity;
  const start = frame * manifest.particles * 2;
  const particles = trajectory.subarray(start, start + 2 * manifest.particles);
  const points = lattice.xs.flatMap(x => lattice.ys.map(y => [x, y]));
  plot.fieldPoints = inRegion ? points.filter(inRegion) : points;
  samplePlot = plot;
  const fieldsToDraw = scoreFields.filter(field => state.overlays.has(field));
  const arrows = fieldsToDraw.length ? gridScores(frame, effectiveSigma, pixels, plot.fieldPoints) : [];
  if (!inRegion) drawFieldGrid(plot, lattice);
  grid(plot, true, gridTicks(plot));
  drawTrees(plot, density.contours, density.meta, state.target);
  if (frame === 0) drawGaussianPrior(plot, Math.sqrt(manifest.initialization.displayVariance));
  const {id, point} = state.sample;
  const location = id === null ? point : positions(trajectory, frame, id);
  const probeInRegion = !inRegion || inRegion(location);
  const highlight = probeInRegion && location.every((value, i) => Math.abs(value - view.center[i]) <= view.bound);
  let selectedFields;

  clip(plot);
  ctx.beginPath();
  const radius = manifest.particles < 450 ? 1.6 : 1.22;
  for (let p = 0; p < particles.length; p += 2) {
    const px = x(particles[p]), py = y(particles[p + 1]);
    ctx.moveTo(px + radius, py);
    ctx.arc(px, py, radius, 0, 2 * Math.PI);
  }
  ctx.fillStyle = '#263d337a';
  ctx.fill();
  ctx.globalAlpha = 0.68;
  for (const {point, fields} of arrows) {
    if (highlight && point[0] === location[0] && point[1] === location[1]) selectedFields = fields;
    else drawSamplingScores(plot, point, fields, fieldsToDraw, limit);
  }
  ctx.globalAlpha = 1;
  if (id !== null && state.trails && frame > 0) {
    ctx.strokeStyle = '#245995';
    ctx.lineWidth = 2.5;
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.beginPath();
    tracePath(plot, trajectory, frame, id);
    ctx.stroke();
  }
  marker(plot, location);
  const fields = selectedFields ?? query(location, effectiveSigma, state.target, state.w);
  if (highlight) drawSamplingScores(plot, location, fields, fieldsToDraw, limit, true);
  ctx.restore();
  $('field-view-caption').textContent = useDensity
    ? `Density region · ${lattice.xs.length} per axis · ≤ ${number(limit)} px` : 'Full grid · raw scores';
  $('particle-heading').textContent = id === null ? 'Free probe' : `Particle ${id + 1}`;
  $('particle-description').textContent = `· (x, y) = (${number(location[0])}, ${number(location[1])}) · w = ${state.w}`;
  $('probe-values').innerHTML = fieldsToDraw.map(name => {
    const norm = Math.hypot(...probeScore(fields, name));
    const hidden = probeInRegion && norm <= limit ? '' : '<small>hidden</small>';
    return `<li style="--probe-color:${fieldColors[name]}">${scoreLabels[name]} <strong>${number(norm)}</strong>${hidden}</li>`;
  }).join('');
}

function renderComparison(force = false) {
  if (!selection?.density) return;
  const j = closest(manifest.comparisonFrames, state.step);
  if (j === activePlotFrame && !force) return;
  activePlotFrame = j;
  const n = manifest.grid, count = n * n, base = j * count * 3;
  const bound = manifest.bounds[j], sigma = manifest.noise[manifest.comparisonFrames[j]];
  const frames = selection.chosen.frames, m = frames[j];
  const {densityMax, differenceLimit, residualLimit, weightedLimit, magnitudeLimit} = manifest.common[state.target].frames[j];
  const tilt = selection.density.subarray(base, base + count);
  const actual = selection.density.subarray(base + count, base + 2 * count);
  const weighted = selection.density.subarray(base + 2 * count, base + 3 * count);
  const magnitude = selection.magnitude.subarray(j * count, (j + 1) * count);
  const peak = Math.max(...tilt);
  const coefficient = 0.5 * state.w * (1 - state.w);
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
  const zero = state.w === 0 || state.w === 1;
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
  const series = (key) => [...new Set([0, 1, state.w])].sort((a, b) => Number(a === state.w) - Number(b === state.w))
    .map(w => ({label: 'w = ' + w, selected: w === state.w, values: manifest.datasets[tag(w)].frames.map(d => d[key])}));
  const onSelect = index => setStep(manifest.comparisonFrames[Math.max(0, Math.min(index, manifest.comparisonFrames.length - 1))]);
  chart($('js-chart'), series('js'), j, 'nats', onSelect);
  chart($('fp-chart'), series('fp'), j, 'per variance-time', onSelect);

  const result = query(state.fpPoint, sigma, state.target, state.w);
  const local = result.guidance[0] ** 2 + result.guidance[1] ** 2;
  const r = coefficient * (local - m.meanM);
  const logTilt = state.w * result.logConditional + (1 - state.w) * result.logUnconditional - m.logZ;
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
  state.playing = active;
  cancelAnimationFrame(playbackRequest);
  $('play').innerHTML = active ? '<span aria-hidden="true">Ⅱ</span> Pause' : '<span aria-hidden="true">▶</span> Play';
  $('play').setAttribute('aria-label', active ? 'Pause sampling animation' : 'Play sampling animation');
  if (!active) return;
  if (state.step === manifest.noise.length - 1) setStep(0);
  const frames = manifest.displayFrames;
  const startFrame = closest(frames, state.step);
  const start = performance.now();
  function tick(now) {
    if (!state.playing) return;
    const frame = Math.min(frames.length - 1, startFrame + Math.floor((now - start) / 80));
    if (frames[frame] !== state.step) setStep(frames[frame]);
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

function fitSamplingView() {
  clearRegionDrag();
  state.region = null;
  setMagnification(1);
}

function clearRegionDrag() {
  regionDrag = null;
  zoomBox.hidden = true;
}

function canvasPointer(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

function boxEndpoint(plot, [x, y]) {
  return [Math.max(plot.left, Math.min(plot.right, x)), Math.max(plot.top, Math.min(plot.bottom, y))];
}

function pickSample(plot, [x, y]) {
  const frame = closest(manifest.displayFrames, state.step);
  let minimum = 8, id = null;
  for (let i = 0; i < manifest.particles; i++) {
    const location = positions(selection.trajectory, frame, i);
    const distance = Math.hypot(plot.x(location[0]) - x, plot.y(location[1]) - y);
    if (distance < minimum) {
      minimum = distance;
      id = i;
    }
  }
  const point = plot.point(x, y);
  let anchor;
  for (const sample of plot.fieldPoints) {
    const distance = Math.hypot(plot.x(sample[0]) - x, plot.y(sample[1]) - y);
    if (distance <= 5 && distance <= minimum) {
      minimum = distance;
      anchor = sample;
    }
  }
  state.sample = anchor ? {id: null, point: anchor} : {id, point};
}

function connectSamplingPointer(canvas) {
  canvas.addEventListener('pointerdown', event => {
    const plot = samplePlot;
    if (!event.isPrimary || event.button !== 0 || regionDrag || !pointOn(plot, event) || !selection?.trajectory) return;
    if (state.playing) setPlaying(false);
    canvas.setPointerCapture(event.pointerId);
    canvas.focus({preventScroll: true});
    regionDrag = {pointerId: event.pointerId, plot, start: canvasPointer(canvas, event)};
  });
  canvas.addEventListener('pointermove', event => {
    if (regionDrag?.pointerId !== event.pointerId) return;
    const {plot, start} = regionDrag;
    const end = boxEndpoint(plot, canvasPointer(canvas, event));
    zoomBox.hidden = Math.max(Math.abs(end[0] - start[0]), Math.abs(end[1] - start[1])) < 12;
    zoomBox.style.left = `${Math.min(start[0], end[0])}px`;
    zoomBox.style.top = `${Math.min(start[1], end[1])}px`;
    zoomBox.style.width = `${Math.abs(end[0] - start[0])}px`;
    zoomBox.style.height = `${Math.abs(end[1] - start[1])}px`;
  });
  canvas.addEventListener('pointerup', event => {
    if (regionDrag?.pointerId !== event.pointerId) return;
    const {plot, start} = regionDrag;
    const end = boxEndpoint(plot, canvasPointer(canvas, event));
    clearRegionDrag();
    const size = Math.max(Math.abs(end[0] - start[0]), Math.abs(end[1] - start[1]));
    if (size < 12) {
      pickSample(plot, end);
    } else {
      const [x0, y0] = plot.point(...start);
      const [x1, y1] = plot.point(...end);
      const baseBound = plot.bound * state.magnification;
      const zoom = Math.floor(4 * baseBound / (size / (2 * plot.unit))) / 4;
      state.region = {center: [(x0 + x1) / 2, (y0 + y1) / 2], bound: baseBound};
      setMagnification(Math.max(1, Math.min(Number($('sampling-zoom').max), zoom)));
    }
    renderSampling();
  });
  for (const name of ['pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(name, event => {
      if (regionDrag?.pointerId === event.pointerId) clearRegionDrag();
    });
  }
}

function connect() {
  for (const slider of strengthSliders) {
    const presets = manifest.presets;
    slider.min = presets[0];
    slider.max = presets.at(-1);
    slider.step = presets[1] - presets[0];
    slider.addEventListener('input', () => {
      if (state.playing) setPlaying(false);
      syncStrength(slider.valueAsNumber);
    });
    slider.addEventListener('change', () => selectWeight(slider.valueAsNumber));
  }
  all('[data-control=class]').forEach(container => {
    container.replaceChildren(...['A', 'B'].map(value => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = value;
      button.dataset.class = value;
      button.setAttribute('aria-label', `Class ${value}`);
      button.addEventListener('click', () => {
        state.target = value;
        loadSelection();
      });
      return button;
    }));
  });
  for (const name of Object.keys(plotsBySection)) {
    const slider = $(name + '-frame');
    const frames = name === 'sampling' ? manifest.displayFrames : manifest.comparisonFrames;
    slider.max = frames.length - 1;
    slider.addEventListener('input', () => {
      setPlaying(false);
      setStep(frames[Number(slider.value)]);
    });
  }
  for (const value of [0, ...Object.keys(targetProfiles)]) {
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
  for (const button of all('[data-field-view]')) button.addEventListener('click', () => {
    state.fieldView = button.dataset.fieldView;
    pressed('[data-field-view]', state.fieldView, 'fieldView');
    renderSampling();
  });
  $('score-example').addEventListener('click', () => {
    setPlaying(false);
    const point = state.target === 'A' ? [0.15, -0.30] : [0.30, -0.15];
    const frame = closest(manifest.displayFrames, state.step);
    const view = state.region ?? (state.autoZoom ? sampleBounds.auto[frame] : sampleBounds.full);
    if (point.some((value, i) => Math.abs(value - view.center[i]) > view.bound / state.magnification)) {
      fitSamplingView();
    }
    state.sample = {id: null, point};
    renderSampling();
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
    setPlaying(false);
    fitSamplingView();
    setStep(0);
  });
  $('fit-sampling-view').addEventListener('click', () => {
    fitSamplingView();
    renderSampling();
  });
  $('final').addEventListener('click', () => { setPlaying(false); setStep(manifest.noise.length - 1); });
  $('trails').addEventListener('change', event => { state.trails = event.target.checked; renderSampling(); });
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
  sampleCanvas.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key) || !selection?.trajectory) return;
    event.preventDefault();
    const count = manifest.particles;
    const direction = event.key === 'ArrowRight' ? 1 : -1;
    state.sample = {id: ((state.sample.id ?? 0) + direction + count) % count, point: null};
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
  const visibility = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    visibility.disconnect();
    compareRequested = true;
    loadMaps(selection, pending);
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
    const [m, d, profiles] = await Promise.all([
      request('manifest.json').then(response => response.json()),
      request('gmm.json').then(response => response.json()),
      request('target-noise/profiles.json', {optional: true}).then(response => response?.json() ?? {}),
    ]);
    manifest = m;
    targetProfiles = profiles;
    query = makeScoreQuery(d);
    const profile = m.samplingContours;
    const [cleanDensity, temporalDensity] = await Promise.all([
      binary(m.contours.file, 2 * m.contours.side ** 2), binary(profile.file, profile.length),
    ]);
    trees = cleanContours(cleanDensity, m.contours);
    const clean = {sigma: 0, meta: m.contours, values: cleanDensity, contours: trees};
    targetDensities.set(0, clean);
    samplingDensityFrames = [clean];
    profile.frames.forEach((meta, i) => {
      if (meta) samplingDensityFrames.push({sigma: m.noise[m.displayFrames[i]], meta, values: temporalDensity});
    });
    samplingDensityFrames.sort((a, b) => a.sigma - b.sigma);
    $('component-count').textContent = (2 * m.dataset.componentsPerClass).toLocaleString() + ' Gaussian components';
    state.step = nearestNoiseStep(0.12);
    connect();
    renderHero();
    await Promise.all([loadSelection(), loadDiversity()]);
  } catch (error) {
    for (const section of Object.keys(plotsBySection)) {
      status(section, `Unable to load the explorer. Serve the repository over HTTP and check the generated data. ${error.message}`, false);
    }
    $('diversity-status').textContent = 'Unable to load branch statistics.';
  }
}
start();
