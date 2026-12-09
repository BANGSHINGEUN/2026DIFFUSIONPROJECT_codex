// Extract both layers of compact density contours from the same endpoint rasters used by Sampling.
const fs = require('node:fs');
const path = require('node:path');
const {gunzipSync, gzipSync} = require('node:zlib');
const d3 = require('../vendor/d3.min.js');

const data = path.resolve(process.argv[2] ?? path.join(__dirname, '../data'));
const read = file => fs.readFileSync(path.join(data, file));
const json = file => JSON.parse(read(file));
function raster(file) {
  const bytes = gunzipSync(read(file));
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

// Keep the contour within half a source pixel while dropping vertices that are
// indistinguishable at thumbnail size. The first and last ring points coincide.
function simplify(ring) {
  const kept = [ring[0]];
  function visit(first, last) {
    const [x, y] = ring[first], dx = ring[last][0] - x, dy = ring[last][1] - y;
    const length2 = dx * dx + dy * dy;
    let split = first, furthest = 0.25;
    for (let i = first + 1; i < last; i++) {
      const px = ring[i][0] - x, py = ring[i][1] - y;
      const t = length2 ? Math.max(0, Math.min(1, (px * dx + py * dy) / length2)) : 0;
      const distance2 = (px - t * dx) ** 2 + (py - t * dy) ** 2;
      if (distance2 > furthest) { furthest = distance2; split = i; }
    }
    if (split > first) { visit(first, split); visit(split, last); }
    else kept.push(ring[last]);
  }
  visit(0, ring.length - 1);
  return kept.length >= 4 ? kept : ring;
}

const catalog = json('conditions/index.json');
for (const file of catalog.families) Object.assign(catalog.events, json(file).events);
const profiles = json('target-noise/sweeps.json');
const previews = {};
for (const [id, event] of Object.entries(catalog.events)) {
  const volume = event.contours && raster(event.contours.file);
  const frames = {};
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const [sigma, profile] of Object.entries(profiles)) {
    const meta = event.contours
      ? event.contours.frames.find(frame => frame.sigma === Number(sigma))
      : profile.contours;
    const {side, bound, levels, offset = 0} = meta;
    const values = volume ?? raster(meta.file);
    const contours = levels.map((thresholds, layer) => {
      const start = offset + layer * side * side;
      const cells = values.subarray(start, start + side * side);
      const shapes = d3.contours().size([side, side]).thresholds(thresholds)(cells);
      for (const shape of shapes) {
        shape.coordinates = shape.coordinates.map(polygon => polygon.map(ring =>
          simplify(ring).map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10])));
      }
      return shapes;
    });
    frames[sigma] = {meta: {side, bound}, contours};
    // Fit selected and complement densities in a single camera across target noises.
    const project = d3.geoIdentity().scale(2 * bound / side).translate([-bound, -bound]);
    const draw = d3.geoPath(project);
    for (const [outer] of contours) {
      const [[left, low], [right, high]] = draw.bounds(outer);
      xmin = Math.min(left, xmin);
      xmax = Math.max(right, xmax);
      ymin = Math.min(low, ymin);
      ymax = Math.max(high, ymax);
    }
  }
  previews[id] = {bounds: [xmin, ymin, xmax, ymax], frames};
}
fs.writeFileSync(path.join(data, 'conditions/target-previews.json.gz'),
  gzipSync(JSON.stringify(previews), {level: 9}));
