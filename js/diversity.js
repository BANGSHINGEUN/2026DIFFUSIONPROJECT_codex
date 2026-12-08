import {conditionMeasure, selectedShare} from './conditions.js?v=23';
import {chart, number} from './plots.js?v=23';

const d3 = globalThis.d3;
const percent = d3.format('.1%');
const effective = value => value === null ? '—' : value.toFixed(2);

export function makeDiversity(root, selectWeight, traceParticle) {
  const el = id => root.querySelector('#' + id);
  const rowContainer = el('branch-rows');
  const trace = el('trace-branch');
  let data, presets, branches, profiles, target, weight, branch, example, ready;
  let pinnedBranch = null, targetGroups, title, eventInfo;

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
    const inTarget = branch < targetGroups;
    el('branch-caption').textContent = `${title} · ${name}`;
    svg.attr('aria-label', inTarget ? `${name} highlighted on ${title}` : title);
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
      example = {id: current.examples[branch][destination], from: name, to: branches[destination].label};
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
    const values = presets.map(w => profiles[w].effective);
    const peak = d3.max(values);
    const last = values.at(-1);
    const peakW = presets[values.indexOf(peak)];
    const summary = el('diversity-trend-summary');
    summary.textContent = peak === undefined ? 'No endpoints were assigned to the condition at these settings.'
      : target === 'all' ? `The whole tree has ${effective(peak)} effective groups at every w. Its condition probability is always 1, so the guidance term vanishes.`
      : targetGroups === 1 ? 'This condition contains one segment. Compare endpoint radius above to see how far particles spread along and around it.'
      : last !== null && peakW !== presets.at(-1) && peak > last
        ? `${title} peaks at ${effective(peak)} effective branches at w = ${peakW}, then falls to ${effective(last)} at the strongest setting.`
        : `The highest observed diversity for ${title} is ${effective(peak)} effective branches at w = ${peakW}.`;
    const axis = {positions: presets, ticks: [0, 1, 2, 4, 8, 12, 16].filter(w => w <= presets.at(-1)), format: String, title: 'Guidance strength w'};
    const select = i => selectWeight(presets[i]);
    chart(el('diversity-chart'), [{label: title, values, selected: true}],
      presets.indexOf(weight), 'effective branches', select, axis);
    if (!eventInfo.family) return;
    const band = eventInfo.family === 'band';
    const unit = band ? 'branch widths' : '% of all endpoints';
    const series = [{label: band ? 'Offset from centerline' : 'Endpoints on selected segments', selected: true,
      values: presets.map(w => band ? profiles[w].transverse : selectedShare(profiles[w], data.particles, targetGroups))}];
    const plot = el('condition-outcome-chart');
    plot.setAttribute('aria-label', series.map(s => s.label).join(', ') + ' by guidance strength');
    chart(plot, series, presets.indexOf(weight), unit, select,
      band ? axis : {...axis, yMax: 100, formatY: value => value + '%'});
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
    update(nextData, weights, id, w, spread, event) {
      if (nextData === data && id === target && w === weight) return;
      data = nextData;
      presets = weights;
      ({branches, profiles} = data.classes[id]);
      targetGroups = data.classes[id].targetGroups ?? branches.length - 1;
      if (target !== id) pinnedBranch = null;
      target = id;
      title = event.title;
      eventInfo = event;
      weight = w;
      const baseline = profiles[1], current = profiles[weight];
      const changes = current.counts.map((n, i) => n - baseline.counts[i]);
      const targetChanges = changes.slice(0, targetGroups);
      branch = pinnedBranch ?? targetChanges.indexOf(Math.min(...targetChanges));
      el('branch-guided-weight').textContent = `w = ${w}`;
      el('diversity-probe-label').textContent = `Condition probability at effective σ = ${number(data.sigma)}`;
      el('diversity-probability').textContent = `${percent(baseline.probability)} → ${percent(current.probability)}`;
      el('diversity-effective').textContent = `${effective(baseline.effective)} → ${effective(current.effective)}`;
      const band = event.family === 'band';
      el('diversity-effective-label').textContent = band ? 'Effective groups across both trees' : 'Effective groups within this condition';
      const measure = el('condition-outcomes');
      measure.hidden = !event.family;
      if (!measure.hidden) {
        el('condition-outcome-baseline').textContent = 'w = 1 · ' + conditionMeasure(event, baseline, data.particles, targetGroups);
        el('condition-outcome-current').textContent = `w = ${weight} · ` + conditionMeasure(event, current, data.particles, targetGroups);
        el('condition-outcome-note').textContent = event.family === 'band'
          ? 'For every endpoint, offset measures perpendicular distance to the nearest segment of either tree, in units of that segment’s transverse standard deviation.'
          : 'Each percentage uses all endpoints. Outside pools the remaining branches into one group.';
      }
      el('diversity-effective-note').textContent = `${band ? 'All endpoints' : 'Within the condition'} · ${targetGroups} available ${targetGroups === 1 ? 'group' : 'groups'}`;
      el('diversity-method').textContent = `At target σ = ${spread} and measured w = ${w}, shares use ${data.particles.toLocaleString()} paired endpoints and the highest prior-weighted group density. ${band ? 'The effective count uses all branch groups across both trees.' : 'The within-condition count uses only endpoints assigned to its groups.'} Left and right refer to turns along the tree. Effective count is exp(Shannon entropy) of the included branch shares.`;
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
