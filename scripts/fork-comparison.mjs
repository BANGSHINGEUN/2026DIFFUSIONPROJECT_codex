import {writeFileSync} from 'node:fs';
import d3 from '../vendor/d3.min.js';
import {segmentEnds} from '../js/condition-geometry.js';

export function writeForkComparison({geometry, selected, forks, subtreeAt, step, targetNoise, output}) {
  const orange = '#bf642f', blue = '#267bb8', branch = '#873f20';
  const other = '#aebbad', ink = '#173a2d', paper = '#fffefa';
  const x = d3.scaleLinear([0, 1], [48, 303]);
  const y = d3.scaleLinear([0, 1], [194, -61]);
  const density = forks.map(fork => Math.exp(fork.logConditional));
  const colors = ['#fcf8f1', '#faedde', '#f8e2cc', '#f5d6b8', '#f0c49e',
    '#eab082', '#e39a65', '#d9854c', '#ca7138'];
  const levels = colors.slice(1).map((_, i) => (i + 1) / 2);
  // The heatmap and both table entries use the same step and normalized subtree density.
  const cellSize = 2, cols = 244 / cellSize, rows = 152 / cellSize;
  const field = Float64Array.from({length: cols * rows}, (_, i) => {
    const px = 12 + (i % cols + 0.5) * cellSize;
    const py = 10 + (Math.floor(i / cols) + 0.5) * cellSize;
    return Math.exp(subtreeAt([x.invert(px), y.invert(py)]).logConditional);
  });
  const contourPath = d3.geoPath(d3.geoIdentity().scale(cellSize).translate([12, 10])).digits(2);
  const bands = d3.contours().size([cols, rows]).thresholds(levels)(field).map((shape, i) =>
    `<path d="${contourPath(shape)}" fill="${colors[i + 1]}"/>`
  ).join('\n');
  const swatches = colors.map((color, i) =>
    `<rect x="${159 + 7 * i}" y="10" width="7" height="8" fill="${color}"/>`
  ).join('');
  const path = d3.line().x(p => x(p[0])).y(p => y(p[1])).digits(2);
  const tree = geometry.flatMap(segment => {
    const ends = segmentEnds(segment);
    if (ends.every(p => x(p[0]) < 12) || ends.every(p => x(p[0]) > 256)
      || ends.every(p => y(p[1]) < 10) || ends.every(p => y(p[1]) > 162)) return [];
    return `<path d="${path(ends)}" stroke="${selected.has(segment) ? branch : other}" stroke-width="${Math.max(1.4, segment.width * 390).toFixed(2)}"/>`;
  }).join('\n');
  const markers = forks.map(({point}, i) => {
    const cx = x(point[0]), cy = y(point[1]);
    const labelX = cx + (i === 0 ? -47 : 47);
    return `<path d="M${cx},${cy} H${labelX}" stroke="${ink}"/>
      <circle cx="${cx}" cy="${cy}" r="8.5" fill="${ink}" stroke="${paper}" stroke-width="1.6"/>
      <text x="${cx}" y="${cy + 4}" text-anchor="middle" class="marker">${i + 1}</text>
      <rect x="${labelX - 19}" y="${cy - 10}" width="38" height="20" rx="4" fill="${paper}" stroke="#d4a181"/>
      <text x="${labelX}" y="${cy + 4.5}" text-anchor="middle" class="density-label">${density[i].toFixed(2)}</text>`;
  }).join('\n');
  const map = `<text x="12" y="19" class="heading density-ink">Subtree density</text>
    <text x="154" y="19" text-anchor="end" class="note">0</text>
    ${swatches}
    <text x="227" y="19" class="note">4+</text>
    <g transform="translate(0,23)">
    <g clip-path="url(#map)">
      <rect x="12" y="10" width="244" height="152" fill="${colors[0]}"/>
      ${bands}
      <g fill="none" stroke-linecap="round">${tree}</g>
    </g>
    ${markers}
    <path d="M16,182 h13" stroke="${branch}" stroke-width="4"/>
    <text x="34" y="186" class="note">Orange subtree</text>
    <path d="M143,182 h13" stroke="${other}" stroke-width="4"/>
    <text x="161" y="186" class="note">Other branches</text></g>`;

  const scaleMax = Math.ceil(Math.max(...density));
  const percent = d3.format('.1%');
  const posteriorValues = forks.map(fork => fork.posterior);

  // Each column compares the same two positions on its own scale.
  function cell(x, y, values, i, format, maximum, color, track) {
    const value = values[i], otherValue = values[1 - i];
    const rank = value === otherValue ? 'Equal' : value > otherValue ? 'Higher' : 'Lower';
    const width = 128;
    const highlight = rank === 'Higher' ? `<rect x="-7" y="-27" width="142" height="50" rx="5" fill="${color}" fill-opacity=".09"/>` : '';
    return `<g transform="translate(${x},${y})">${highlight}
      <text class="value">${format(value)}</text>
      <text x="${width}" y="-2" text-anchor="end" class="rank">${rank}</text>
      <path d="M0,13h${width}" stroke="${track}" stroke-width="7"/>
      <path d="M0,13h${width * value / maximum}" stroke="${color}" stroke-width="7"/>
    </g>`;
  }
  const tableRows = forks.map((_, i) => {
    const y = 87 + 64 * i;
    return `<text x="12" y="${y}" class="label">Fork ${i + 1}</text>
      ${cell(80, y, density, i, d3.format('.2f'), scaleMax, orange, '#e4e8de')}
      ${cell(233, y, posteriorValues, i, percent, 1, blue, other)}`;
  }).join('\n');
  const comparison = `<g text-anchor="middle">
    <text x="144" y="24" class="heading density-ink">Subtree density</text>
    <text x="297" y="24" class="heading origin-ink">Subtree origin</text>
    <text x="144" y="44" class="note">per square unit</text>
    <text x="297" y="44" class="note">probability</text>
    </g>
    <path d="M12,55 H371 M12,117 H371 M12,182 H371" class="rule"/>
    ${tableRows}
    <text x="12" y="205" class="note">Notation</text>
    <g text-anchor="middle">
    <g class="formula">
      <text x="144" y="205"><tspan font-style="italic">p<tspan dy=".2em" font-size="70%">t</tspan></tspan><tspan dy="-.14em">(</tspan><tspan font-style="italic">x</tspan> ∣ <tspan font-style="italic">C</tspan>)</text>
      <text x="297" y="205">Pr(<tspan font-style="italic">C</tspan> ∣ <tspan font-style="italic">X<tspan dy=".2em" font-size="70%">t</tspan></tspan><tspan dy="-.14em"> = </tspan><tspan font-style="italic">x</tspan>)</text>
    </g></g>`;
  const description = forks.map(({posterior}, i) =>
    `Fork ${i + 1} has conditional density ${density[i].toFixed(2)} per square unit and a ${percent(posterior)} probability of a subtree origin.`
  ).join(' ');

  for (const stacked of [false, true]) {
    const width = stacked ? 400 : 664, height = stacked ? 464 : 278;
    const mapOffset = stacked ? '66,0' : '0,5';
    const chartOffset = stacked ? '10,218' : '277,5';
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title description">
  <title id="title">Conditional density and probability of a subtree origin at two forks</title>
  <desc id="description">Darker orange marks higher conditional density. Blue bars show the probability of a subtree origin. ${description}</desc>
  <defs><clipPath id="map"><rect x="12" y="10" width="244" height="152" rx="6"/></clipPath></defs>
  <style>
    text{font:14px system-ui,sans-serif;fill:${ink}}.heading,.label,.marker{font-weight:700}
    .value{font-size:16px;font-weight:650;font-variant-numeric:tabular-nums}
    .note{font-size:13px;fill:#536358}.marker{fill:white}
    .density-label{font-size:13px;font-weight:700}.density-label,.density-ink{fill:${branch}}.origin-ink{fill:#205f8c}
    .formula text{font:13.5px Georgia,serif}
    .rank{font-size:13px;font-weight:650}.rule{stroke:#dfe4d9}
  </style>
  <rect width="100%" height="100%" fill="${paper}"/>
  <g transform="translate(${mapOffset})">${map}</g>
  <g transform="translate(${chartOffset})">${comparison}</g>
  <rect x="0" y="${height - 32}" width="100%" height="32" fill="#f2f4ed"/>
  <text x="16" y="${height - 11}" class="note">Subtree · Sampling step ${step} · Target noise ${targetNoise}</text>
</svg>\n`;
    const filename = stacked ? 'subtree-forks-stacked.svg' : 'subtree-forks.svg';
    writeFileSync(new URL(filename, output), svg);
  }
}
