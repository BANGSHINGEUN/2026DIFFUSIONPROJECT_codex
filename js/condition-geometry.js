import {clip, drawDensityLayer, drawTrees} from './plots.js?v=23';

// EDM2 places eight component means between 7% and 93% of each segment.
export function segmentEnds({segment}) {
  const first = segment[0], last = segment.at(-1);
  const margin = last.map((v, i) => (v - first[i]) * .07 / .86);
  return [first.map((v, i) => v - margin[i]), last.map((v, i) => v + margin[i])];
}

export function selectedSegments(event, geometry) {
  const ranges = event.ranges ?? (event.range && [event.range]);
  return ranges ? ranges.flatMap(([lo, hi]) => geometry.slice(lo / 8, hi / 8)) : geometry;
}

// In local coordinates the eight Gaussians share a transverse standard normal.
// Compute their joint 95% contour before applying each segment's length, width and shear.
function localFootprint(alongSD) {
  const nx = 96, ny = 64, lo = -5 * alongSD, dx = (1 - 2 * lo) / nx, dy = 10 / ny;
  const along = Array.from({length: nx}, (_, i) => {
    const x = lo + (i + .5) * dx;
    let sum = 0;
    for (let j = 0; j < 8; j++) sum += Math.exp(-.5 * ((x - .07 - j * .86 / 7) / alongSD) ** 2);
    return sum;
  });
  const values = Array.from({length: ny}, (_, j) =>
    along.map(value => value * Math.exp(-.5 * (-5 + (j + .5) * dy) ** 2))).flat();
  const sorted = [...values].sort((a, b) => b - a);
  const target = .95 * d3.sum(sorted);
  let sum = 0;
  const level = sorted.find(value => (sum += value) >= target);
  const shape = d3.contours().size([nx, ny]).contour(values, level);
  return shape.coordinates.flat().map(ring => ring.map(([i, j]) => [lo + i * dx, -5 + j * dy]));
}

export function withSegmentFootprints(geometry, components) {
  const templates = new Map();
  return geometry.map((segment, i) => {
    const [[x, y], end] = segmentEnds(segment);
    const dx = end[0] - x, dy = end[1] - y, length = Math.hypot(dx, dy);
    const nx = -dy / length, ny = dx / length;
    const [[xx, xy], [, yy]] = components[8 * i].covariance;
    const width = segment.width;
    const vx = (xx * nx + xy * ny) / width, vy = (xy * nx + yy * ny) / width;
    const ratio = Math.sqrt(xx * yy - xy * xy) / (width * length);
    const key = ratio.toFixed(5); // Identical normalized profiles share a contour.
    if (!templates.has(key)) templates.set(key, localFootprint(ratio));
    const footprint = templates.get(key).map(ring => ring.map(([u, v]) =>
      [x + u * dx + v * vx, y + u * dy + v * vy]));
    return {...segment, footprint};
  });
}

// A single nonzero-winding path keeps overlapping center bands joined at forks.
function centerBandPath(segments, limit) {
  const band = new Path2D();
  for (const segment of segments) {
    const [a, b] = segmentEnds(segment);
    const radius = limit * segment.width;
    const angle = Math.atan2(b[1] - a[1], b[0] - a[0]) + Math.PI / 2;
    band.moveTo(a[0] + radius * Math.cos(angle), a[1] + radius * Math.sin(angle));
    band.arc(...a, radius, angle, angle + Math.PI);
    band.arc(...b, radius, angle + Math.PI, angle + 2 * Math.PI);
    band.closePath();
  }
  return band;
}

function bandPaint(event, geometry) {
  const band = centerBandPath(geometry, event.limit);
  const layers = [document.createElement('canvas'), document.createElement('canvas')];
  let lastView, lastDensity;
  return function paint(plot, density) {
    const {ctx, width, height, unit, x, y} = plot;
    const ratio = ctx.getTransform().a;
    const view = [width, height, ratio, unit, ...plot.center].join(',');
    if (view !== lastView || density !== lastDensity) {
      layers.forEach((layer, index) => {
        if (layer.width !== ctx.canvas.width || layer.height !== ctx.canvas.height) {
          layer.width = ctx.canvas.width;
          layer.height = ctx.canvas.height;
        }
        const ink = layer.getContext('2d');
        ink.save();
        ink.setTransform(ratio, 0, 0, ratio, 0, 0);
        ink.clearRect(0, 0, width, height);
        const extraOuter = new Path2D();
        d3.geoPath(null, extraOuter)(density.contours[1 - index][0]);
        const selected = index === 0;
        drawDensityLayer({...plot, ctx: ink}, density.contours[index], density.meta, selected, false, extraOuter);
        ink.globalCompositeOperation = selected === event.positive ? 'destination-in' : 'destination-out';
        ink.translate(x(0), y(0));
        ink.scale(unit, -unit);
        ink.fill(band);
        ink.restore();
      });
      lastView = view;
      lastDensity = density;
    }
    for (const layer of layers) ctx.drawImage(layer, 0, 0, layer.width / ratio, layer.height / ratio);
  };
}

export function conditionPaint(event, geometry) {
  if (!event.family) return null;
  if (event.family === 'band') return bandPaint(event, geometry);

  const segments = selectedSegments(event, geometry);
  const cleanArea = new Path2D();
  for (const segment of segments) {
    for (const [first, ...rest] of segment.footprint) {
      cleanArea.moveTo(...first);
      for (const p of rest) cleanArea.lineTo(...p);
      cleanArea.closePath();
    }
  }
  const tip = event.family === 'path' ? segmentEnds(segments.at(-1))[1] : null;
  let lastMeta, extraOuter;
  return function paint(plot, {meta, contours}) {
    if (meta.side !== lastMeta?.side || meta.bound !== lastMeta?.bound) {
      const cellsPerUnit = meta.side / (2 * meta.bound);
      extraOuter = new Path2D();
      extraOuter.addPath(cleanArea, new DOMMatrix([cellsPerUnit, 0, 0, cellsPerUnit, meta.side / 2, meta.side / 2]));
      lastMeta = meta;
    }
    drawTrees(plot, contours, meta, 'A', false, extraOuter);
    if (tip) {
      const {ctx, x, y} = plot;
      clip(plot);
      ctx.fillStyle = '#a65936';
      ctx.beginPath();
      ctx.arc(x(tip[0]), y(tip[1]), 2.8, 0, 2 * Math.PI);
      ctx.fill();
      ctx.restore();
    }
  };
}
