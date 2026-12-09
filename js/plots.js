const d3 = globalThis.d3;
const INT = new Intl.NumberFormat('en', {maximumSignificantDigits: 3});
export const fieldColors = {conditional: '#267bb8', unconditional: '#CB6255', cfg: '#13733e'};
const sequential = '#35624e', orange = '#a46140';

export function number(value) {
  if (!Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  return Math.abs(value) < 0.001 || Math.abs(value) >= 10000 ? value.toExponential(2) : INT.format(value);
}

export function surface(canvas, bound, {square = false, hero = false, center = [0, 0]} = {}) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const pixels = [Math.max(1, Math.round(width * ratio)), Math.max(1, Math.round(height * ratio))];
  if (canvas.width !== pixels[0] || canvas.height !== pixels[1]) {
    canvas.width = pixels[0];
    canvas.height = pixels[1];
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const margin = hero ? 11 : 24;
  const w = Math.max(1, width - 2 * margin), h = Math.max(1, height - 2 * margin);
  const unit = (square ? Math.min(w, h) : h) / (2 * bound);
  const region = square ? Math.min(w, h) : w;
  const left = (width - region) / 2, top = (height - 2 * bound * unit) / 2;
  const right = width - left, bottom = height - top;
  const [cx, cy] = center;
  const x = value => width / 2 + (value - cx) * unit;
  const y = value => height / 2 - (value - cy) * unit;
  const point = (px, py) => [cx + (px - width / 2) / unit, cy + (height / 2 - py) / unit];
  return {ctx, x, y, point, unit, width, height, left, right, top, bottom, bound, hero, center};
}

export function autoSamplingView(fullBound, progress, focus) {
  // Ease in log magnification so that equal scale changes feel equally fast.
  const ease = p => p * p * (3 - 2 * p);
  const zoom = 12 ** ease(progress);
  const follow = ease(Math.min(1, 2 * progress));
  return {bound: fullBound / zoom, center: focus.map(value => follow * value)};
}

export function clip(plot) {
  const {ctx, left, top, right, bottom} = plot;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();
}

export function gridTicks(plot) {
  const {left, right, unit, bound, hero, center} = plot;
  const [cx, cy] = center;
  const xBound = (right - left) / (2 * unit);
  return {
    xs: d3.ticks(cx - xBound, cx + xBound, hero ? 18 : 6),
    ys: d3.ticks(cy - bound, cy + bound, hero ? 15 : 6),
  };
}

function worldGrid(view, spacing) {
  const axis = (center, extent) => {
    const first = Math.floor((center - extent) / spacing) + 1;
    const end = Math.ceil((center + extent) / spacing);
    return Array.from({length: end - first}, (_, i) => (first + i) * spacing);
  };
  return {xs: axis(view.center[0], view.xBound ?? view.bound), ys: axis(view.center[1], view.bound), referenceSpacing: spacing};
}

function smoothstep(value) {
  const t = Math.max(0, Math.min(1, value));
  return t * t * (3 - 2 * t);
}

export function fieldGrid(view, pixels, fullBound, densitySigma = null) {
  const zoom = fullBound / view.bound;
  const baseIntervals = Math.max(6, Math.min(12, Math.floor(pixels / 15)));
  const baseSpacing = 2 * fullBound / baseIntervals;
  const level = 1 + Math.floor(Math.log2(zoom / 1.5));
  if (densitySigma === null) return worldGrid(view, baseSpacing / 2 ** level);

  const base = Math.max(7, Math.min(21, Math.floor(pixels / 16)));
  const target = base + 2 * Math.round(4 * Math.log2(Math.max(1, zoom)));
  const odd = value => value % 2 ? value : value - 1;
  const referenceCount = n => odd(Math.max(5, Math.min(21, Math.floor(pixels / 10), n)));
  const progress = Math.max(0, 0.5 * Math.log10(1 / Math.max(0.01, densitySigma)));
  const intervals = n => {
    const coarse = odd(Math.max(5, Math.round(0.8 * referenceCount(n))));
    const refined = Math.max(coarse, Math.min(43, Math.floor(pixels / 11)));
    return odd(Math.round(coarse + progress * (refined - coarse))) + 1;
  };
  const referenceSpacing = 2 * view.bound / (referenceCount(target) + 1);
  const filterSpacing = 2 * view.bound / intervals(target);

  if (zoom < 2) {
    // Start with the overview pitch in world units. Ease it onto the 2× lattice.
    const overviewSpacing = 2 * Math.max(fullBound, view.bound) / intervals(base);
    const spacing = overviewSpacing + (baseSpacing / 2 - overviewSpacing) * smoothstep(zoom - 1);
    return {...worldGrid(view, spacing), referenceSpacing, filterSpacing};
  }

  // Fade the next subdivision in over the last 20% before each Full grid split.
  const nextSplit = 1.5 * 2 ** level;
  const blend = smoothstep((zoom / nextSplit - 0.8) / 0.2);
  const finest = blend > 0 ? level + 1 : level;
  const spacing = baseSpacing / 2 ** finest;
  const pointLevel = ([x, y]) => {
    let ix = Math.round(x / spacing), iy = Math.round(y / spacing);
    let depth = finest;
    while (depth > 1 && ix % 2 === 0 && iy % 2 === 0) {
      ix /= 2;
      iy /= 2;
      depth--;
    }
    return depth;
  };
  return {...worldGrid(view, spacing), referenceSpacing, filterSpacing, pointLevel, level, blend};
}

function rasterDensity({meta, values}, label, x, y) {
  const {side, bound, offset = 0} = meta;
  if (Math.abs(x) > bound || Math.abs(y) > bound) return 0;
  const factor = side / (2 * bound);
  const index = value => Math.max(0, Math.min(side - 1, (value + bound) * factor - 0.5));
  const px = index(x), py = index(y);
  const col = Math.min(side - 2, Math.floor(px)), row = Math.min(side - 2, Math.floor(py));
  const i = offset + label * side ** 2 + row * side + col;
  const fx = px - col, fy = py - row;
  const low = values[i] * (1 - fx) + values[i + 1] * fx;
  const high = values[i + side] * (1 - fx) + values[i + side + 1] * fx;
  return low * (1 - fy) + high * fy;
}

// Neighboring playhead positions use the same two rasters. Resample once per grid pair.
const densityGridCache = new WeakMap();

function densityOnGrid(source, grid) {
  const {side, bound} = grid;
  const start = source.meta.offset ?? 0;
  if (side === source.meta.side && bound === source.meta.bound) {
    return source.values.subarray(start, start + 2 * side ** 2);
  }
  let grids = densityGridCache.get(source);
  if (!grids) {
    grids = new Map();
    densityGridCache.set(source, grids);
  }
  const key = side + ':' + bound;
  if (grids.has(key)) return grids.get(key);
  const values = new Float32Array(2 * side ** 2);
  const axis = Array.from({length: side}, (_, i) => (i + 0.5) * (2 * bound / side) - bound);
  let i = 0;
  for (const label of [0, 1]) {
    for (const y of axis) {
      for (const x of axis) values[i++] = rasterDensity(source, label, x, y);
    }
  }
  grids.set(key, values);
  return values;
}

export function samplingDensityAt(frames, sigma) {
  const next = frames.findIndex(frame => frame.sigma >= sigma);
  if (next === -1) return frames.at(-1);
  const upper = frames[next];
  if (next === 0 || upper.sigma === sigma) return upper;
  const lower = frames[next - 1];
  const weight = (sigma - lower.sigma) / (upper.sigma - lower.sigma);
  const mix = (a, b) => a + weight * (b - a);
  const grid = lower.meta.side > upper.meta.side ? lower.meta : upper.meta;
  const {side, bound} = grid;
  const levels = lower.meta.levels.map((row, label) =>
    row.map((value, i) => mix(value, upper.meta.levels[label][i])));
  const a = densityOnGrid(lower, grid), b = densityOnGrid(upper, grid);
  const values = new Float32Array(a.length);
  for (let i = 0; i < values.length; i++) values[i] = mix(a[i], b[i]);
  return {sigma, meta: {side, bound, levels}, values};
}

export function densityFieldMask(density, target, level = -1, inward = 0) {
  const label = target === 'A' ? 0 : 1;
  const levels = density.meta.levels[label];
  const i = level < 0 ? levels.length + level : level;
  const cutoff = levels[i] + inward * (levels[Math.max(i - 1, 0)] - levels[i]);
  return ([x, y]) => rasterDensity(density, label, x, y) >= cutoff;
}

export function drawFieldGrid(plot, {xs, ys, referenceSpacing}) {
  const {ctx, x, y, left, top, right, bottom} = plot;
  ctx.beginPath();
  for (const value of xs) {
    ctx.moveTo(x(value), top);
    ctx.lineTo(x(value), bottom);
  }
  for (const value of ys) {
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
  }
  ctx.strokeStyle = '#c4d5c65c';
  ctx.stroke();
  const major = value => Math.round(value / referenceSpacing) % 2 === 0;
  grid(plot, true, {xs: xs.filter(major), ys: ys.filter(major)});
}

export function grid(plot, labels = true, {xs, ys} = gridTicks(plot)) {
  const {ctx, x, y, left, top, right, bottom, hero} = plot;
  ctx.fillStyle = hero ? '#6e786a' : '#606d5e';
  ctx.font = '10px "DM Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const value of xs) {
    ctx.strokeStyle = value === 0 ? '#bfc6b8' : '#e5e8dd';
    ctx.beginPath();
    ctx.moveTo(x(value), top);
    ctx.lineTo(x(value), bottom);
    ctx.stroke();
    if (labels) ctx.fillText(number(value), x(value), bottom + 4);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const value of ys) {
    ctx.strokeStyle = value === 0 ? '#bfc6b8' : '#e5e8dd';
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
    if (labels) ctx.fillText(number(value), left - 3, y(value), 20);
  }
  if (labels) {
    ctx.fillText('x', right + 16, bottom + 9);
    ctx.fillText('y', left - 4, top - 13);
  }
}

export function cleanContours(values, meta) {
  const cells = meta.side ** 2;
  return meta.levels.map((levels, index) => {
    const start = (meta.offset ?? 0) + index * cells;
    return d3.contours().size([meta.side, meta.side]).thresholds(levels)(values.subarray(start, start + cells));
  });
}

function densityTransform(ctx, plot, meta) {
  ctx.translate(plot.x(-meta.bound), plot.y(-meta.bound));
  const scale = 2 * meta.bound * plot.unit / meta.side;
  ctx.scale(scale, -scale);
  return scale;
}

const selectedDensityFills = ['#e1ab8150', '#d1956a55', '#c6764859'];
const heroContextFills = ['#91a99752', '#779d8455', '#628d755f'];

export function drawDensityLayer(plot, levels, meta, selected, hero = false, extraOuter = null) {
  const {ctx} = plot;
  clip(plot);
  const scale = densityTransform(ctx, plot, meta);
  const path = d3.geoPath(null, ctx);
  const color = selected ? '#a65936' : hero ? '#4c7060' : '#68776c';
  ctx.strokeStyle = color + (hero ? 'ae' : '8b');
  ctx.lineWidth = (hero ? .83 : .69) / scale;
  levels.forEach((shape, level) => {
    ctx.beginPath();
    path(shape);
    ctx.fillStyle = selected ? selectedDensityFills[level] : hero ? heroContextFills[level] : '#a8b2a52d';
    if (level === 0 && extraOuter) {
      // Consistent ring winding fills the union once, including where regions overlap.
      const area = new Path2D(extraOuter);
      d3.geoPath(null, area)(shape);
      ctx.fill(area);
    } else {
      ctx.fill('nonzero');
    }
    ctx.stroke();
  });
  ctx.restore();
}

export function drawTrees(plot, contours, meta, target, hero = false, extraOuter = null) {
  for (const index of target === 'A' ? [1, 0] : [0, 1]) {
    const selected = 'AB'[index] === target;
    drawDensityLayer(plot, contours[index], meta, selected, hero, selected ? extraOuter : null);
  }
}

export function drawNoisyBandOutline(plot, density) {
  const {ctx} = plot;
  clip(plot);
  const scale = densityTransform(ctx, plot, density.meta);
  ctx.beginPath();
  d3.geoPath(null, ctx)(density.contours[0][0]);
  ctx.strokeStyle = '#68776c94';
  ctx.lineWidth = .75 / scale;
  ctx.setLineDash([3 / scale, 3 / scale]);
  ctx.stroke();
  ctx.restore();
}

// The canvas is scratch space. Each cached outline keeps its own snapshot.
let outlineRaster;

// Test the actual shafts and tip connectors against a buffered copy of the visible outline.
export function densityOutlineTest(plot, {contours, meta}, target, contourCount = 1) {
  outlineRaster ??= document.createElement('canvas');
  const width = Math.ceil(plot.width), height = Math.ceil(plot.height);
  if (outlineRaster.width !== width) outlineRaster.width = width;
  if (outlineRaster.height !== height) outlineRaster.height = height;
  const ctx = outlineRaster.getContext('2d', {willReadFrequently: true});
  ctx.resetTransform();
  ctx.clearRect(0, 0, width, height);
  const cell = 2 * meta.bound * plot.unit / meta.side;
  ctx.setTransform(cell, 0, 0, -cell,
    plot.x(-meta.bound), plot.y(-meta.bound));
  ctx.lineWidth = 5 / cell; // Allow for the rendered strokes on both sides of the outline.
  ctx.lineJoin = 'round';
  ctx.beginPath();
  const path = d3.geoPath(null, ctx);
  for (const contour of contours[target === 'A' ? 0 : 1].slice(0, contourCount)) path(contour);
  ctx.stroke();
  // Keep just the outline alpha in the frame cache.
  const {data} = ctx.getImageData(0, 0, width, height);
  const outline = new Uint8Array(width * height);
  for (let i = 0; i < outline.length; i++) outline[i] = data[4 * i + 3];
  return (a, b) => {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy)));
    for (let i = 0; i <= steps; i++) {
      const x = Math.floor(a[0] + dx * i / steps);
      const y = Math.floor(a[1] + dy * i / steps);
      if (x >= 0 && y >= 0 && x < width && y < height && outline[y * width + x]) return false;
    }
    return true;
  };
}

function scoreTip([x, y], [vx, vy], scale) {
  return [x + scale * vx, y - scale * vy];
}

function visibleArrowRange({left, right, top, bottom}, x, y, dx, dy) {
  let first = 0, last = 1;
  for (const [origin, delta, min, max] of [[x, dx, left, right], [y, dy, top, bottom]]) {
    if (delta === 0) {
      if (origin < min || origin > max) return null;
      continue;
    }
    const a = (min - origin) / delta, b = (max - origin) / delta;
    first = Math.max(first, Math.min(a, b));
    last = Math.min(last, Math.max(a, b));
    if (first >= last) return null;
  }
  return [first, last];
}

function strokeScore(ctx, color, highlight, clipped = false) {
  const opacity = ctx.globalAlpha;
  if (clipped && !highlight) ctx.globalAlpha *= 0.35;
  if (highlight) {
    ctx.strokeStyle = '#fffefa';
    ctx.lineWidth = 4;
    ctx.stroke();
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = highlight ? 2.2 : 1.6;
  ctx.stroke();
  ctx.globalAlpha = opacity;
}

export function connectScoreTips(plot, point, scores, {highlight, scale = 1, clearSegment} = {}) {
  const {ctx, x, y} = plot;
  const origin = [x(point[0]), y(point[1])];
  const tips = scores.map(score => scoreTip(origin, score, scale));
  ctx.save();
  ctx.strokeStyle = highlight ? '#345978' : '#637d92';
  ctx.lineWidth = highlight ? 1.8 : 1.15;
  ctx.lineCap = 'butt';
  for (let i = 1; i < tips.length; i++) {
    const [ax, ay] = tips[i - 1], [bx, by] = tips[i];
    const dx = bx - ax, dy = by - ay, length = Math.hypot(dx, dy);
    if (length < 0.2 || (clearSegment && !clearSegment(tips[i - 1], tips[i]))) continue;
    const visible = visibleArrowRange(plot, ax, ay, dx, dy);
    if (!visible) continue;
    const [first, last] = visible;
    // Center a dash at both real tips, including the conditional tip between the others.
    const period = length / Math.max(1, Math.round(length / (highlight ? 7 : 5)));
    ctx.setLineDash([0.6 * period, 0.4 * period]);
    ctx.lineDashOffset = 0.3 * period + first * length;
    ctx.beginPath();
    ctx.moveTo(ax + first * dx, ay + first * dy);
    ctx.lineTo(ax + last * dx, ay + last * dy);
    ctx.stroke();
  }
  ctx.restore();
}

export function scoreHead(dx, dy, compact) {
  const length = Math.hypot(dx, dy);
  const ratio = length ? Math.min((compact ? 5 : 7) / length, compact ? 0.58 : 0.4) : 0;
  const angle = compact ? 0.65 : 0.5;
  const along = ratio * Math.cos(angle), across = ratio * Math.sin(angle);
  return [[-along * dx + across * dy, -along * dy - across * dx],
    [-along * dx - across * dy, -along * dy + across * dx]];
}

export function arrow(plot, point, v, color, {highlight, scale = 1, compact = false} = {}) {
  const {ctx, x, y} = plot;
  const [ax, ay] = [x(point[0]), y(point[1])];
  const [bx, by] = scoreTip([ax, ay], v, scale);
  const dx = bx - ax, dy = by - ay;
  const length = Math.hypot(dx, dy);
  if (length < 0.2) return;

  // Clip the painted shaft only. The score endpoint and arrowhead keep their original coordinates.
  const visible = visibleArrowRange(plot, ax, ay, dx, dy);
  if (!visible) return;
  const [first, last] = visible;
  ctx.beginPath();
  ctx.moveTo(ax + first * dx, ay + first * dy);
  ctx.lineTo(ax + last * dx, ay + last * dy);
  if (last < 1) {
    strokeScore(ctx, color, highlight, true);
    return;
  }
  const [a, b] = scoreHead(dx, dy, compact);
  ctx.moveTo(bx + a[0], by + a[1]);
  ctx.lineTo(bx, by);
  ctx.lineTo(bx + b[0], by + b[1]);
  strokeScore(ctx, color, highlight);
}

const cream = [250, 248, 238], negative = [48, 110, 166], positive = [180, 68, 49];
const forest = [31, 91, 70], masked = [242, 242, 235];

function blend(a, b, amount) {
  return a.map((from, index) => from + (b[index] - from) * amount);
}

export function heatmap(plot, n, value, limit, signed, mask, compress = false) {
  const {ctx, left, right, top, bottom} = plot;
  const raster = document.createElement('canvas');
  raster.width = raster.height = n;
  const imageCtx = raster.getContext('2d');
  const image = imageCtx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const flipped = (n - 1 - Math.floor(i / n)) * n + i % n;
    const v = value(i);
    const fraction = Math.min(1, Math.abs(v) / (limit || 1));
    const amount = compress ? Math.asinh(100 * fraction) / Math.asinh(100) : fraction;
    const color = mask && mask(i) ? masked : blend(cream,
      signed ? (v < 0 ? negative : positive) : forest, signed ? amount : Math.sqrt(amount));
    image.data.set([...color, 255], 4 * flipped);
  }
  imageCtx.putImageData(image, 0, 0);
  ctx.drawImage(raster, left, top, right - left, bottom - top);
  ctx.strokeStyle = '#bdc9bb';
  ctx.strokeRect(left, top, right - left, bottom - top);
}

export function colorbar(element, limit, signed, unit) {
  const ramp = signed ? 'linear-gradient(90deg,#306ea6,#faf8ee,#b44431)'
    : 'linear-gradient(90deg,#faf8ee,#6d9986,#1f5b46)';
  element.innerHTML = `<div class="ramp" style="background:${ramp}"></div><div class="ticks"><span>${signed ? number(-limit) : '0'}</span>${signed ? '<span>0</span>' : ''}<span>${number(limit)}</span></div><span class="unit">${unit}</span>`;
}

export function marker(plot, point) {
  const {ctx, x, y} = plot;
  clip(plot);
  ctx.beginPath();
  ctx.arc(x(point[0]), y(point[1]), 4.4, 0, 2 * Math.PI);
  ctx.fillStyle = '#fffdf5';
  ctx.fill();
  ctx.strokeStyle = '#23362b';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.restore();
}

export function chart(element, series, index, unit, onSelect, axis = {}) {
  const width = Math.max(290, element.clientWidth), height = 205;
  const pad = {top: 15, bottom: 36, left: 56, right: 22};
  const last = series[0].values.length - 1;
  const maximum = d3.max(series, line => d3.max(line.values)) || 1e-5;
  const positions = axis.positions ?? d3.range(last + 1);
  const x = d3.scaleLinear([positions[0], positions[last]], [pad.left, width - pad.right]);
  const xAt = i => x(positions[i]);
  const y = d3.scaleLinear([0, axis.yMax ?? maximum * 1.09], [height - pad.bottom, pad.top]).nice(4);
  element.replaceChildren();
  const svg = d3.select(element).append('svg').attr('viewBox', `0 0 ${width} ${height}`)
    .attr('role', 'img').attr('aria-label', element.getAttribute('aria-label'));
  const yAxis = svg.append('g').attr('transform', `translate(${pad.left},0)`)
    .call(d3.axisLeft(y).ticks(4).tickSize(-(width - pad.left - pad.right)).tickFormat(axis.formatY ?? number));
  yAxis.select('.domain').remove();
  yAxis.selectAll('line').attr('stroke', '#e8eadf');
  yAxis.selectAll('text').attr('fill', '#536459').attr('dx', '-4');
  svg.append('g').attr('transform', `translate(0,${height - pad.bottom})`)
    .call(d3.axisBottom(x).tickValues(axis.ticks ?? [0, last / 4, last / 2, last * 3 / 4, last])
      .tickFormat(axis.format ?? (v => Math.round(100 * v / last) + '%')))
    .attr('color', '#5e6d61');
  svg.append('text').attr('x', width / 2).attr('y', height - 4)
    .attr('text-anchor', 'middle').attr('fill', '#536459').attr('font-size', 10)
    .text(axis.title ?? 'Saved reverse schedule · high noise → clean');
  const range = d3.line().defined(Number.isFinite).x((_, i) => xAt(i)).y(v => y(v));
  for (const [i, line] of series.entries()) {
    const color = line.stroke ?? (line.selected ? sequential : [orange, '#688598', '#80649c'][i % 3]);
    line.color = color;
    svg.append('path').attr('d', range(line.values)).attr('stroke', color)
      .attr('stroke-width', line.selected ? 2.4 : 1.4)
      .attr('stroke-dasharray', line.selected ? null : (i % 2 ? '2 3' : '5 4'))
      .attr('fill', 'none');
  }
  const selected = series.find(line => line.selected);
  svg.append('line').attr('x1', xAt(index)).attr('x2', xAt(index)).attr('y1', pad.top)
    .attr('y2', height - pad.bottom).attr('stroke', '#a5b2a3').attr('stroke-dasharray', '3 3');
  if (Number.isFinite(selected.values[index])) {
    svg.append('circle').attr('cx', xAt(index)).attr('cy', y(selected.values[index]))
      .attr('r', 4.3).attr('stroke', '#fffdfa').attr('stroke-width', 1.5).attr('fill', selected.color)
      .append('title').text(number(selected.values[index]) + ' ' + unit);
  }
  svg.append('rect').attr('x', pad.left).attr('y', pad.top).attr('width', width - pad.left - pad.right)
    .attr('height', height - pad.top - pad.bottom).attr('fill', 'transparent').style('cursor', 'crosshair')
    .on('click', event => onSelect(d3.bisectCenter(positions, x.invert(d3.pointer(event, svg.node())[0]))));
  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  legend.innerHTML = series.map(line => `<span><i style="--curve:${line.color}"></i>${line.label}</span>`).join('');
  element.append(legend);
}
