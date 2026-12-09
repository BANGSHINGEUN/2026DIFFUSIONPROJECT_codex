import {drawDensityLayer, drawNoisyBandOutline, drawTrees} from './plots.js?v=29';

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

function segmentFootprints(segments) {
  const cleanArea = new Path2D();
  for (const segment of segments) {
    for (const [first, ...rest] of segment.footprint) {
      cleanArea.moveTo(...first);
      for (const p of rest) cleanArea.lineTo(...p);
      cleanArea.closePath();
    }
  }
  return cleanArea;
}

function onDensityGrid(cleanArea, {side, bound}) {
  const scale = side / (2 * bound);
  const path = new Path2D();
  path.addPath(cleanArea, new DOMMatrix([scale, 0, 0, scale, side / 2, side / 2]));
  return path;
}

// The thickness conditions show the full clean widths of their selected segments.
export function cleanSegmentFootprint(event, geometry) {
  if (event.family !== 'thickness') return null;
  const cleanArea = segmentFootprints(selectedSegments(event, geometry));
  let lastMeta, extraOuter;
  return meta => {
    if (meta.side !== lastMeta?.side || meta.bound !== lastMeta?.bound) {
      extraOuter = onDensityGrid(cleanArea, meta);
      lastMeta = meta;
    }
    return extraOuter;
  };
}

// Isotropic noise adds its variance to each segment's transverse variance.
// Join the current center bands before coloring so a fork has a single interior.
function noisyCenterBands(segments, limit, sigma) {
  const centers = new Path2D();
  for (const {a, b, width, angle} of segments) {
    const radius = limit * Math.hypot(width, sigma);
    centers.moveTo(a[0] + radius * Math.cos(angle), a[1] + radius * Math.sin(angle));
    centers.arc(...a, radius, angle, angle + Math.PI);
    centers.arc(...b, radius, angle + Math.PI, angle + 2 * Math.PI);
    centers.closePath();
  }
  return centers;
}

export function makeBandMap(geometry, limit) {
  const segments = geometry.map(segment => {
    const [a, b] = segmentEnds(segment);
    return {a, b, width: segment.width, angle: Math.atan2(b[1] - a[1], b[0] - a[0]) + Math.PI / 2};
  });
  const layer = document.createElement('canvas');
  const ink = layer.getContext('2d');
  let lastView, lastDensity, centers;
  return (plot, density, centerSelected) => {
    const {ctx, width, height, unit, x, y} = plot;
    const ratio = ctx.getTransform().a;
    const view = [width, height, ratio, unit, ...plot.center, centerSelected].join(',');
    if (density !== lastDensity || view !== lastView) {
      const {meta, contours} = density;
      if (density.sigma !== lastDensity?.sigma) centers = noisyCenterBands(segments, limit, density.sigma);
      // The selected event is always channel zero. Use the union of both outer
      // contours as the lightest fill so the two views partition the same area.
      const outer = new Path2D();
      const path = d3.geoPath(null, outer);
      for (const levels of contours) path(levels[0]);
      if (layer.width !== ctx.canvas.width) layer.width = ctx.canvas.width;
      if (layer.height !== ctx.canvas.height) layer.height = ctx.canvas.height;
      ink.setTransform(ratio, 0, 0, ratio, 0, 0);
      ink.clearRect(0, 0, width, height);
      const layerPlot = {...plot, ctx: ink};
      const [centerLevels, edgeLevels] = centerSelected ? contours : [contours[1], contours[0]];
      drawDensityLayer(layerPlot, edgeLevels, meta, !centerSelected, false, outer);
      ink.save();
      ink.translate(x(0), y(0));
      ink.scale(unit, -unit);
      ink.clip(centers, 'nonzero');
      ink.setTransform(ratio, 0, 0, ratio, 0, 0);
      ink.clearRect(0, 0, width, height);
      drawDensityLayer(layerPlot, centerLevels, meta, centerSelected, false, outer);
      ink.restore();
      lastDensity = density;
      lastView = view;
    }
    ctx.drawImage(layer, 0, 0, width, height);
  };
}

// Both the Sampling canvas and its condition thumbnails use these density layers.
export function conditionDensityPainter(event, geometry) {
  const footprint = cleanSegmentFootprint(event, geometry);
  let bandMap;
  return (plot, density, regions) => {
    if (event.family === 'band' && regions) {
      bandMap ??= makeBandMap(geometry, event.limit);
      bandMap(plot, density, event.positive);
      drawNoisyBandOutline(plot, density);
    } else {
      drawTrees(plot, density.contours, density.meta, 'A', false, footprint?.(density.meta));
    }
  };
}
