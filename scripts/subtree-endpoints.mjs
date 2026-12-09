// Render the conclusion from the same saved trajectories used by the simulator.
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import d3 from '../vendor/d3.min.js';
import {segmentEnds, selectedSegments} from '../js/condition-geometry.js';
import {makeScoreQuery} from '../js/math.js';
import {unpackSweep} from '../js/sweep.js';
import {writeForkComparison} from './fork-comparison.mjs';

const data = new URL('../data/', import.meta.url);
const json = file => JSON.parse(readFileSync(new URL(file, data), 'utf8'));
const {geometry} = json('conditions/index.json');
const {subtree} = json('tree-conditions/subtree.json').events;
const selected = new Set(selectedSegments(subtree, geometry));
const {displayFrames, particles, noise} = json('manifest.json');
const targetNoise = 0.01;
const profile = subtree.profiles[targetNoise];
const asset = profile.sweeps.subtree;
const bytes = gunzipSync(readFileSync(new URL(asset.file, data)));
const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const trajectory = unpackSweep(buffer, asset.weights ?? profile.weights, displayFrames.length,
  particles, asset.scale, asset.offset);

// The first two Tree A segments end at the shared fork and its selected child fork.
const scoreAt = makeScoreQuery(json('gmm.json'), {subtree});
const forkComparisonStep = 64;
const sigma = Math.hypot(noise[forkComparisonStep], targetNoise);
const subtreeAt = point => scoreAt(point, sigma, 'subtree', 1);
const forks = geometry.slice(0, 2).map(segment => {
  const point = segmentEnds(segment)[1];
  return {point, ...subtreeAt(point)};
});

// All three panels use the same camera, marker size and opacity.
const unit = 85;
const x = v => 160 + unit * v;
const y = v => 135 - unit * v;
const line = d3.line().x(p => x(p[0])).y(p => y(p[1])).digits(2);
const branches = geometry.map(segment => {
  const color = selected.has(segment) ? '#df9a66' : '#cbd3c8';
  const width = Math.max(1.9, 4 * segment.width * unit).toFixed(2);
  return `<path d="${line(segmentEnds(segment))}" stroke="${color}" stroke-width="${width}"/>`;
}).join('\n');

// Evaluate the same isotropic Gaussian KDE in plot coordinates for every strength.
const weights = [0, 1, 8];
const endpointsAt = new Map(weights.map(w => [w, trajectory(w).subarray(-2 * particles)]));
const bandwidth = 0.04, step = 0.01;
const margin = Math.ceil(8 * bandwidth / step);
const extent = d3.max([...endpointsAt.values()], points => d3.max(points, Math.abs));
const half = Math.ceil(extent / step) + margin + 1, side = 2 * half + 1;
const projectGrid = d3.geoTransform({point(i, j) {
  this.stream.point(x((i - 0.5 - half) * step), y((j - 0.5 - half) * step));
}});
const outline = d3.geoPath(projectGrid).digits(2);

function kernelAlongAxis(coord) {
  const center = coord / step + half;
  const first = Math.round(center) - margin;
  const values = Array.from({length: 2 * margin + 1}, (_, k) =>
    Math.exp(-0.5 * (((first + k - center) * step) / bandwidth) ** 2));
  return {first, values};
}

function estimateDensity(endpoints) {
  const mass = new Float64Array(side * side);
  for (let i = 0; i < endpoints.length; i += 2) {
    const kx = kernelAlongAxis(endpoints[i]), ky = kernelAlongAxis(endpoints[i + 1]);
    for (let row = 0; row < ky.values.length; row++) {
      const start = (ky.first + row) * side + kx.first;
      for (let col = 0; col < kx.values.length; col++)
        mass[start + col] += kx.values[col] * ky.values[row];
    }
  }
  const total = d3.sum(mass);
  for (let i = 0; i < mass.length; i++) mass[i] /= total;
  const ranked = mass.slice().sort().reverse();
  const thresholds = [];
  let cumulative = 0, cell = 0;
  for (const fraction of [0.5, 0.9]) {
    while (cumulative < fraction) cumulative += ranked[cell++];
    thresholds.push(ranked[cell - 1]);
  }
  const contours = d3.contours().size([side, side]).thresholds(thresholds)(mass);
  const area = step ** 2 * Math.exp(-d3.sum(mass, p => p > 0 ? p * Math.log(p) : 0));
  return {mass, contours, area};
}

function jsDistance(a, b) {
  let divergence = 0;
  for (let i = 0; i < a.length; i++) {
    const p = a[i], q = b[i], sum = p + q;
    if (p > 0) divergence += p * Math.log2(2 * (p / sum));
    if (q > 0) divergence += q * Math.log2(2 * (q / sum));
  }
  return Math.sqrt(divergence / 2);
}

const output = new URL('../figures/', import.meta.url);
mkdirSync(output, {recursive: true});
writeForkComparison({geometry, selected, forks, subtreeAt, step: forkComparisonStep, targetNoise, output});
const estimates = new Map(weights.map(w => [w, estimateDensity(endpointsAt.get(w))]));
const stats = json(profile.diversity).classes.subtree;
for (const w of weights) {
  const endpoints = endpointsAt.get(w);
  const {mass, contours, area} = estimates.get(w);
  const [outer, inner] = contours;
  const hitCount = d3.sum(stats.profiles[w].counts.slice(0, stats.targetGroups));
  console.log(`w=${w}  on subtree=${hitCount}/${particles}  effective area=${area.toFixed(6)}  JS from w=1=${jsDistance(mass, estimates.get(1).mass).toFixed(6)}`);
  const dots = [];
  for (let i = 0; i < endpoints.length; i += 2) {
    dots.push(`<circle cx="${x(endpoints[i]).toFixed(2)}" cy="${y(endpoints[i + 1]).toFixed(2)}" r="1.18"/>`);
  }
  // Per-dot opacity makes overlaps visible over the two KDE regions.
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 264">
<title>Subtree sample endpoints and density at w = ${w}</title>
<g fill-rule="evenodd" stroke-width="0.7">
<path d="${outline(outer)}" fill="#dcebe4" stroke="#8bb6a6"/>
<path d="${outline(inner)}" fill="#93bead" stroke="#538c77"/>
</g>
<g fill="none" stroke-linecap="round">${branches}</g>
<g fill="#173e37" fill-opacity=".52">${dots.join('\n')}</g>
</svg>\n`;
  writeFileSync(new URL(`subtree-w${w}.svg`, output), svg);
}
