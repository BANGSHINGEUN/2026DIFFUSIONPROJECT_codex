export function unpackConditionModel(models, {file, counts}, values) {
  let i = 0;
  counts.forEach((count, layer) => {
    const components = Array.from({length: count}, () => {
      const [weight, x, y, xx, xy, yy] = values.subarray(i, i + 6);
      i += 6;
      return {weight, mean: [x, y], covariance: [[xx, xy], [xy, yy]]};
    });
    models.set(file + '/' + layer, components);
  });
}

// The prepared component coefficients are shared by all point queries at a noise level.
export function makeScoreQuery(dataset, events = {}, spatialModels = new Map()) {
  const classes = {};
  for (const label of ['A', 'B']) classes[label] = dataset.components.filter(d => d.class === label);
  for (const [id, event] of Object.entries(events)) {
    if (event.ranges) classes[id] = event.ranges.flatMap(range => dataset.components.slice(...range));
  }
  const cache = new Map();

  function coefficients(label, sigma) {
    const key = label + ':' + sigma;
    if (cache.has(key)) return cache.get(key);
    const components = classes[label] ?? spatialModels.get(label);
    const data = new Float64Array(components.length * 6);
    components.forEach(({weight, mean, covariance}, index) => {
      const a = covariance[0][0] + sigma * sigma;
      const b = covariance[0][1];
      const c = covariance[1][1] + sigma * sigma;
      const det = a * c - b * b;
      data.set([mean[0], mean[1], c / det, -b / det, a / det,
        Math.log(weight) - Math.log(2 * Math.PI) - 0.5 * Math.log(det)], 6 * index);
    });
    cache.set(key, data);
    if (cache.size > 32) cache.delete(cache.keys().next().value);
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
    const tree = label === 'B' ? 'B' : 'A';
    const c = evaluate(point, coefficients(tree, sigma));
    const other = evaluate(point, coefficients(tree === 'A' ? 'B' : 'A', sigma));
    const maximum = Math.max(c.log, other.log);
    const total = maximum + Math.log1p(Math.exp(Math.min(c.log, other.log) - maximum));
    const posteriorOther = Math.exp(other.log - total);
    const posteriorTarget = Math.exp(c.log - total);
    const unconditional = c.score.map((s, i) => posteriorTarget * s + posteriorOther * other.score[i]);
    const logUnconditional = total - Math.LN2;
    if (label === 'all') return {conditional: unconditional, unconditional, guidance: [0, 0],
      cfg: unconditional, posterior: 1, logConditional: logUnconditional, logUnconditional};
    const event = events[label];
    if (event?.model) {
      const core = evaluate(point, coefficients(event.model.file + '/0', sigma));
      const logCenter = Math.min(core.log - logUnconditional, -1e-12);
      const logEdge = Math.log(-Math.expm1(logCenter));
      const factor = event.positive ? 1 : -Math.exp(logCenter - logEdge);
      const guidance = core.score.map((v, i) => factor * (v - unconditional[i]));
      const conditional = unconditional.map((v, i) => v + guidance[i]);
      const logBand = event.positive ? logCenter : logEdge;
      return {conditional, unconditional, guidance,
        cfg: w === 0 ? unconditional : conditional.map((v, i) => v + (w - 1) * guidance[i]),
        posterior: Math.exp(logBand),
        logConditional: logUnconditional + logBand - Math.log(event.prior), logUnconditional};
    }
    const subset = event?.ranges;
    const selected = subset ? evaluate(point, coefficients(label, sigma)) : c;
    // Component weights in the exported file already sum to one within each half.
    const logConditional = subset ? selected.log - Math.log(2 * events[label].prior) : c.log;
    const posterior = subset ? Math.min(1, Math.exp(selected.log - total)) : posteriorTarget;
    const guidance = subset ? selected.score.map((s, i) => s - unconditional[i])
      : c.score.map((s, i) => posteriorOther * (s - other.score[i]));
    const cfg = w === 0 ? unconditional : selected.score.map((s, i) => s + (w - 1) * guidance[i]);
    return {conditional: selected.score, unconditional, guidance, cfg, posterior, logConditional, logUnconditional};
  };
}
