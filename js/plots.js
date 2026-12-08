const d3 = globalThis.d3;
const INT = new Intl.NumberFormat('en', {maximumSignificantDigits: 3});
export const fieldColors = {conditional: '#299765', unconditional: '#CB6255', guidance: '#305F94', cfg: '#9865C4'};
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

export function samplingViews(trajectories, count, frames, priorStd = 1) {
  // Fit the central particle extents of the reference trajectories in one square view.
  const axis = new Float32Array(count);
  const priorBound = 1.5 * priorStd;
  const auto = Array.from({length: frames}, (_, frame) => {
    const ranges = [0, 1].map(dimension => {
      let low = Infinity, high = -Infinity;
      for (const values of trajectories) {
        const start = frame * count * 2 + dimension;
        for (let i = 0; i < count; i++) axis[i] = values[start + 2 * i];
        axis.sort();
        low = Math.min(low, d3.quantileSorted(axis, 0.01));
        high = Math.max(high, d3.quantileSorted(axis, 0.99));
      }
      return [low, high];
    });
    // Ease from the centered prior viewport into the shared fit.
    const fit = Math.min(frame / 6, 1);
    const bound = Math.max(...ranges.map(([low, high]) => high - low), 0.02) * 0.59;
    return {
      center: ranges.map(([low, high]) => fit * (low + high) / 2),
      bound: (1 - fit) * priorBound + fit * Math.min(priorBound, bound),
    };
  });
  return {auto, full: {center: [0, 0], bound: priorBound}};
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

export function fieldGrid(view, pixels, zoom, densitySigma = null) {
  const dense = densitySigma !== null;
  const base = dense ? Math.max(7, Math.min(21, Math.floor(pixels / 16)))
    : Math.max(5, Math.min(11, Math.floor(pixels / 26)));
  const target = base + 2 * Math.round(4 * Math.log2(Math.max(1, zoom)));
  const odd = value => value % 2 ? value : value - 1;
  const coarseCount = odd(Math.max(5, Math.min(21, Math.floor(pixels / 10), target)));
  const refinedCount = Math.max(coarseCount, Math.min(65, Math.floor(pixels / 7)));
  const progress = dense ? Math.max(0, 0.5 * Math.log10(1 / Math.max(0.01, densitySigma))) : 0;
  const count = odd(Math.round(coarseCount + progress * (refinedCount - coarseCount)));
  const spacing = 2 * view.bound / (count + 1);
  const axis = center => Array.from({length: count}, (_, i) => center + (i - (count - 1) / 2) * spacing);
  return {xs: axis(view.center[0]), ys: axis(view.center[1]), referenceSpacing: 2 * view.bound / (coarseCount + 1)};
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

export function samplingDensityAt(frames, sigma) {
  const next = frames.findIndex(frame => frame.sigma >= sigma);
  if (next === -1) return frames.at(-1);
  const upper = frames[next];
  if (next === 0 || upper.sigma === sigma) return upper;
  const lower = frames[next - 1];
  const weight = (sigma - lower.sigma) / (upper.sigma - lower.sigma);
  const mix = (a, b) => a + weight * (b - a);
  const {side, bound} = upper.meta;
  const levels = lower.meta.levels.map((row, label) =>
    row.map((value, i) => mix(value, upper.meta.levels[label][i])));
  const spacing = 2 * bound / side;
  const axis = Array.from({length: side}, (_, i) => (i + 0.5) * spacing - bound);
  const values = new Float32Array(2 * side ** 2);
  for (const label of [0, 1]) {
    let i = label * side ** 2;
    for (const y of axis) {
      for (const x of axis) {
        values[i++] = mix(rasterDensity(lower, label, x, y), rasterDensity(upper, label, x, y));
      }
    }
  }
  return {sigma, meta: {side, bound, levels}, values};
}

export function densityFieldMask(density, target) {
  const label = target === 'A' ? 0 : 1;
  const cutoff = density.meta.levels[label].at(-1);
  return ([x, y]) => rasterDensity(density, label, x, y) >= cutoff;
}

export function drawFieldGrid(plot, {xs, ys}) {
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

export function drawGaussianPrior(plot, std) {
  const {ctx, x, y, unit} = plot;
  clip(plot);
  ctx.beginPath();
  ctx.arc(x(0), y(0), std * unit, 0, 2 * Math.PI);
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = '#49755e';
  ctx.fillStyle = '#dbe9dc66';
  ctx.fill();
  ctx.stroke();
  const label = std / Math.SQRT2;
  ctx.font = '700 11px "DM Sans", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = '#315d46';
  ctx.fillText('1σ', x(label) + 4, y(label) - 3);
  ctx.restore();
}

export function drawTrees(plot, contours, meta, target, hero = false) {
  const {ctx, unit, x, y} = plot;
  clip(plot);
  ctx.translate(x(-meta.bound), y(-meta.bound));
  const scale = 2 * meta.bound * unit / meta.side;
  ctx.scale(scale, -scale);
  for (const index of target === 'A' ? [1, 0] : [0, 1]) {
    const selected = 'AB'[index] === target;
    const color = selected ? '#a65936' : hero ? '#4c7060' : '#68776c';
    const path = d3.geoPath(null, ctx);
    contours[index].forEach((shape, level) => {
      ctx.beginPath();
      path(shape);
      ctx.fillStyle = selected ? ['#e1ab8150', '#d1956a55', '#c6764859'][level]
        : hero ? ['#91a99752', '#779d8455', '#628d755f'][level] : '#a8b2a52d';
      ctx.strokeStyle = color + (hero ? 'ae' : '8b');
      ctx.lineWidth = (hero ? 0.83 : 0.69) / scale;
      ctx.fill('evenodd');
      ctx.stroke();
    });
  }
  ctx.restore();
}

function scoreTip([x, y], [vx, vy]) {
  return [x + vx, y - vy];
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

export function arrow(plot, point, v, color, {offset, dash, highlight, head = true} = {}) {
  const {ctx, x, y} = plot;
  const origin = [x(point[0]), y(point[1])];
  const [ax, ay] = offset ? scoreTip(origin, offset) : origin;
  const [bx, by] = scoreTip([ax, ay], v);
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
  if (dash) {
    const dashScale = Math.min(1, length / (dash[0] + 1.5 * dash[1]));
    ctx.setLineDash(dash.map(value => value * dashScale));
    ctx.lineDashOffset = first * length;
  }
  if (dash || last < 1 || !head) {
    strokeScore(ctx, color, highlight, last < 1);
    if (dash) {
      ctx.setLineDash([]);
      ctx.lineDashOffset = 0;
    }
    if (last < 1 || !head) return;
    ctx.beginPath();
  }
  const angle = Math.atan2(dy, dx), headSize = Math.min(7, length * 0.4);
  ctx.moveTo(bx - headSize * Math.cos(angle - 0.5), by - headSize * Math.sin(angle - 0.5));
  ctx.lineTo(bx, by);
  ctx.lineTo(bx - headSize * Math.cos(angle + 0.5), by - headSize * Math.sin(angle + 0.5));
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
  const x = d3.scaleLinear([0, last], [pad.left, width - pad.right]);
  const y = d3.scaleLinear([0, maximum * 1.09], [height - pad.bottom, pad.top]).nice(4);
  element.replaceChildren();
  const svg = d3.select(element).append('svg').attr('viewBox', `0 0 ${width} ${height}`)
    .attr('role', 'img').attr('aria-label', element.getAttribute('aria-label'));
  const yAxis = svg.append('g').attr('transform', `translate(${pad.left},0)`)
    .call(d3.axisLeft(y).ticks(4).tickSize(-(width - pad.left - pad.right)).tickFormat(number));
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
  const range = d3.line().defined(Number.isFinite).x((_, i) => x(i)).y(v => y(v));
  for (const [i, line] of series.entries()) {
    const color = line.selected ? sequential : [orange, '#688598', '#80649c'][i % 3];
    line.color = color;
    svg.append('path').attr('d', range(line.values)).attr('stroke', color)
      .attr('stroke-width', line.selected ? 2.4 : 1.4)
      .attr('stroke-dasharray', line.selected ? null : (i % 2 ? '2 3' : '5 4'))
      .attr('fill', 'none');
  }
  const selected = series.find(line => line.selected);
  svg.append('line').attr('x1', x(index)).attr('x2', x(index)).attr('y1', pad.top)
    .attr('y2', height - pad.bottom).attr('stroke', '#a5b2a3').attr('stroke-dasharray', '3 3');
  if (Number.isFinite(selected.values[index])) {
    svg.append('circle').attr('cx', x(index)).attr('cy', y(selected.values[index]))
      .attr('r', 4.3).attr('stroke', '#fffdfa').attr('stroke-width', 1.5).attr('fill', sequential)
      .append('title').text(number(selected.values[index]) + ' ' + unit);
  }
  svg.append('rect').attr('x', pad.left).attr('y', pad.top).attr('width', width - pad.left - pad.right)
    .attr('height', height - pad.top - pad.bottom).attr('fill', 'transparent').style('cursor', 'crosshair')
    .on('click', event => onSelect(Math.round(x.invert(d3.pointer(event, svg.node())[0]))));
  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  legend.innerHTML = series.map(line => `<span><i style="--curve:${line.color}"></i>${line.label}</span>`).join('');
  element.append(legend);
}
