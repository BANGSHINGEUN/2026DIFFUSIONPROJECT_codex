// The prepared component coefficients are shared by all point queries at a noise level.
export function makeScoreQuery(dataset) {
  const classes = {};
  for (const label of ['A', 'B']) classes[label] = dataset.components.filter(d => d.class === label);
  const cache = new Map();

  function coefficients(label, sigma) {
    const key = label + ':' + sigma;
    if (cache.has(key)) return cache.get(key);
    const data = new Float64Array(classes[label].length * 6);
    classes[label].forEach(({weight, mean, covariance}, index) => {
      const a = covariance[0][0] + sigma * sigma;
      const b = covariance[0][1];
      const c = covariance[1][1] + sigma * sigma;
      const det = a * c - b * b;
      data.set([mean[0], mean[1], c / det, -b / det, a / det,
        Math.log(weight) - Math.log(2 * Math.PI) - 0.5 * Math.log(det)], 6 * index);
    });
    cache.set(key, data);
    return data;
  }

  function evaluate(point, data) {
    let maximum = -Infinity, mass = 0, x = 0, y = 0;
    for (let i = 0; i < data.length; i += 6) {
      const dx = data[i] - point[0], dy = data[i + 1] - point[1];
      const vx = data[i + 2] * dx + data[i + 3] * dy;
      const vy = data[i + 3] * dx + data[i + 4] * dy;
      const exponent = data[i + 5] - 0.5 * (dx * vx + dy * vy);
      if (exponent > maximum) {
        const scale = Math.exp(maximum - exponent);
        mass *= scale;
        x *= scale;
        y *= scale;
        maximum = exponent;
      }
      const weight = Math.exp(exponent - maximum);
      mass += weight;
      x += weight * vx;
      y += weight * vy;
    }
    return { log: maximum + Math.log(mass), score: [x / mass, y / mass] };
  }

  return function query(point, sigma, label, w) {
    const c = evaluate(point, coefficients(label, sigma));
    const other = evaluate(point, coefficients(label === 'A' ? 'B' : 'A', sigma));
    const maximum = Math.max(c.log, other.log);
    const total = maximum + Math.log1p(Math.exp(Math.min(c.log, other.log) - maximum));
    const posteriorOther = Math.exp(other.log - total);
    const guidance = c.score.map((s, i) => posteriorOther * (s - other.score[i]));
    const posteriorTarget = Math.exp(c.log - total);
    const unconditional = c.score.map((s, i) => posteriorTarget * s + posteriorOther * other.score[i]);
    const cfg = w === 0 ? unconditional : c.score.map((s, i) => s + (w - 1) * guidance[i]);
    return { conditional: c.score, unconditional, guidance, cfg,
      logConditional: c.log, logUnconditional: total - Math.LN2 };
  };
}
