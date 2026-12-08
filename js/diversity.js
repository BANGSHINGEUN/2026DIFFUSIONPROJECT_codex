import {chart, number} from './plots.js';

const d3 = globalThis.d3;
const percent = d3.format('.1%');
const effective = value => value === null ? '—' : value.toFixed(2);

export function makeDiversity(root, data, selectWeight, traceParticle) {
  const el = id => root.querySelector('#' + id);
  const rowContainer = el('branch-rows');
  const trace = el('trace-branch');
  let branches, profiles, target, weight, branch, example, ready;
  let pinnedBranch = null;

  function drawBranchMap() {
    const svg = d3.select(el('branch-map'));
    const points = branches.flatMap(group => group.segments.flat());
    const [x0, x1] = d3.extent(points, p => p[0]);
    const [y0, y1] = d3.extent(points, p => p[1]);
    const pixels = 207 / Math.max(x1 - x0, y1 - y0);
    const line = d3.line()
      .x(p => 128 + (p[0] - (x0 + x1) / 2) * pixels)
      .y(p => 122 - (p[1] - (y0 + y1) / 2) * pixels);
    const groups = branches.filter(group => group !== branches[branch]).concat(branches[branch]);
    svg.selectAll('g').data(groups).join('g').each(function(group) {
      const selected = group === branches[branch];
      d3.select(this).selectAll('path').data(group.segments).join('path')
        .attr('d', line).attr('fill', 'none').attr('stroke-linecap', 'round')
        .attr('stroke', selected ? '#27684d' : '#b2bdad').attr('stroke-width', selected ? 3 : 1.6);
    });
    const name = branches[branch].label;
    const inTarget = branch < branches.length - 1;
    el('branch-caption').textContent = inTarget ? `Class ${target} · ${name}` : `Class ${target} tree · ${name} lies outside it`;
    svg.attr('aria-label', inTarget ? `${name} highlighted on the Class ${target} tree` : `Class ${target} tree`);
  }

  function describeBranch() {
    const baseline = profiles[1];
    const current = profiles[weight];
    const moves = current.moves[branch];
    const total = baseline.counts[branch];
    const left = total - moves[branch];
    const name = branches[branch].label;
    const report = el('branch-report');
    if (left > 0) {
      const destinations = moves.map((count, i) => i === branch ? 0 : count);
      const destination = destinations.indexOf(Math.max(...destinations));
      report.textContent = `With w = ${weight}, ${left} of the ${total} particles that ended in ${name} at w = 1 land elsewhere. The most common destination is ${branches[destination].label} (${moves[destination]} particles).`;
      example = current.examples[branch][destination];
    } else {
      report.textContent = total
        ? `All ${total} reference particles in ${name} land in the same group at w = ${weight}.`
        : `At w = 1, none of the sampled particles ended in ${name}.`;
      example = null;
    }
    trace.hidden = example === null;
    trace.disabled = !ready;
    for (const button of rowContainer.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.branch) === branch));
    }
    drawBranchMap();
  }

  function drawTrend() {
    if (!profiles) return;
    const values = Object.values(profiles).map(profile => profile.effective);
    const peak = d3.max(values);
    const last = values.at(-1);
    const peakW = values.indexOf(peak);
    const summary = el('diversity-trend-summary');
    summary.textContent = peak === undefined ? 'Effective diversity requires target-class endpoints.'
      : last !== null && peakW !== values.length - 1 && peak > last
        ? `Class ${target} peaks at ${effective(peak)} effective branches at w = ${peakW}, then falls to ${effective(last)} at the strongest setting.`
        : `The highest observed diversity for Class ${target} is ${effective(peak)} effective branches at w = ${peakW}.`;
    chart(el('diversity-chart'), [{label: `Class ${target}`, values, selected: true}],
      weight, 'effective branches', selectWeight,
      {ticks: values.map((_, i) => i), format: String, title: 'Guidance strength w'});
  }

  rowContainer.addEventListener('click', event => {
    const button = event.target.closest('button[data-branch]');
    if (!button) return;
    pinnedBranch = branch = Number(button.dataset.branch);
    describeBranch();
  });
  trace.addEventListener('click', () => {
    if (ready && example !== null) traceParticle(example);
  });

  return {
    update(letter, w) {
      ({branches, profiles} = data.classes[letter]);
      target = letter;
      weight = w;
      ready = false;
      const baseline = profiles[1], current = profiles[weight];
      const changes = current.counts.map((n, i) => n - baseline.counts[i]);
      const targetChanges = changes.slice(0, -1);
      branch = pinnedBranch ?? targetChanges.indexOf(Math.min(...targetChanges));
      el('branch-guided-weight').textContent = `w = ${w}`;
      el('diversity-probe-label').textContent = `Target-class probability at σ = ${number(data.sigma)}`;
      el('diversity-probability').textContent = `${percent(baseline.probability)} → ${percent(current.probability)}`;
      el('diversity-effective').textContent = `${effective(baseline.effective)} → ${effective(current.effective)}`;
      el('diversity-effective-note').textContent = `Target-class endings only · 1 if all mass is in one group · ${branches.length - 1} if evenly spread`;
      el('diversity-method').textContent = `Shares use ${data.particles.toLocaleString()} paired endpoints and the highest weighted clean-density group at each endpoint. Left and right refer to turns along the tree. Effective count is exp(Shannon entropy) of target branch shares.`;
      rowContainer.innerHTML = branches.map(({label}, i) => {
        const delta = changes[i] / data.particles * 100;
        const cell = (count, kind) => `<td class="branch-share ${kind}"><div class="branch-bar" style="--share:${count / data.particles * 100}%"><span>${percent(count / data.particles)}</span></div></td>`;
        return `<tr><th scope="row"><button type="button" data-branch="${i}">${label}</button></th>` +
          cell(baseline.counts[i], 'reference-share') + cell(current.counts[i], 'guided-share') +
          `<td class="${delta < 0 ? 'loss' : delta > 0 ? 'gain' : ''}">${delta > 0 ? '+' : ''}${delta.toFixed(1)} pp</td></tr>`;
      }).join('');
      root.querySelector('.diversity-content').hidden = false;
      describeBranch();
      drawTrend();
    },
    setReady(value) {
      ready = value;
      trace.disabled = !ready;
    },
    resize: drawTrend,
  };
}
