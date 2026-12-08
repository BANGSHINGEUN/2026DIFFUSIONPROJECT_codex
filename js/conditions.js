import {segmentEnds as ends, selectedSegments} from './condition-geometry.js?v=23';

// Report all shares against the common particle count, including endpoints outside the event.
export function selectedShare(profile, particles, targetGroups) {
  const count = profile.counts.slice(0, targetGroups).reduce((sum, n) => sum + n, 0);
  return 100 * count / particles;
}

export function conditionMeasure(event, profile, particles, targetGroups) {
  if (event.family === 'band') return 'Mean centerline offset ' + profile.transverse.toFixed(2) + ' branch widths';
  if (event.family) {
    const share = selectedShare(profile, particles, targetGroups);
    return share.toFixed(1) + '% of endpoints assigned to the selected segments';
  }
  return '';
}

export function conditionControls(catalog, measurements, choose) {
  const {events, geometry, groupCount} = catalog;
  document.querySelector('#comparison-groups').textContent = groupCount;
  const selectors = [...document.querySelectorAll('[data-condition-select]')];
  const preview = document.querySelector('#condition-preview');
  const svg = d3.select(preview);
  const x = d3.scaleLinear(), y = d3.scaleLinear();
  const line = d3.line().x(p => x(p[0])).y(p => y(p[1]));
  const tree = svg.append('g'), active = svg.append('g'), marks = svg.append('g');
  const familyNames = {tree: 'Tree coverage', topology: 'Branches of Tree A',
    thickness: 'Segment thickness', band: 'Position across a branch'};
  for (const select of selectors) {
    const groups = new Map();
    for (const [id, event] of Object.entries(events)) {
      const family = ['subtree', 'path'].includes(event.family) ? 'topology' : event.family ?? 'tree';
      if (!groups.has(family)) {
        const group = document.createElement('optgroup');
        group.label = familyNames[family];
        select.append(group);
        groups.set(family, group);
      }
      groups.get(family).append(new Option(event.title, id));
    }
    select.addEventListener('change', () => choose(select.value));
  }
  const rows = d3.select('#condition-rows').selectAll('tr').data(Object.entries(events)).join('tr');
  rows.append('th').attr('scope', 'row').append('button').attr('type', 'button')
    .text(([, event]) => event.title).on('click', (_, [id]) => choose(id));
  const groups = rows.append('td');
  groups.append('span').attr('class', 'group-values');
  const track = groups.append('span').attr('class', 'group-track').attr('aria-hidden', 'true');
  track.append('i').attr('class', 'reference');
  track.append('i').attr('class', 'current');
  rows.append('td');
  const profiles = Object.values(Object.values(measurements)[0]);
  const weights = Object.keys(profiles[0]).filter(w => profiles.every(row => w in row))
    .map(Number).sort((a, b) => a - b);
  let lastEvent, lastWeight, lastSpread;

  function select(id) {
    selectors.forEach(control => { control.value = id; });
    if (id === lastEvent) return;
    lastEvent = id;
    const event = events[id];
    const selected = selectedSegments(event, geometry);
    const band = event.family === 'band';
    const context = event.tree ? geometry.filter(segment => segment.tree === event.tree) : geometry;
    const points = context.flatMap(ends);
    const [x0,x1] = d3.extent(points, p => p[0]), [y0,y1] = d3.extent(points, p => p[1]);
    const scale = Math.min(88 / (x1-x0), 74 / (y1-y0));
    x.domain([x0,x1]).range([50-(x1-x0)*scale/2, 50+(x1-x0)*scale/2]);
    y.domain([y0,y1]).range([42+(y1-y0)*scale/2, 42-(y1-y0)*scale/2]);
    const area = event.family && !band;
    const outline = d => area ? d.footprint.map(ring => line(ring) + 'Z').join('') : line(ends(d));
    tree.attr('display', band ? 'none' : null).selectAll('path').data(context).join('path')
      .classed('segment-area', area).attr('d', outline);
    active.attr('display', band ? 'none' : null);
    marks.selectAll('*').remove();
    active.selectAll('path').data(band ? [] : selected).join('path').attr('class', 'in-condition')
      .classed('segment-area', area).attr('d', outline);
    let size = event.branches + ' of ' + context.length + ' branch segments';
    let explanation;
    if (band) {
      // A magnified longitudinal strip through one branch, in its own width units.
      const strip = marks.append('g').attr('transform','rotate(-18 50 42)');
      strip.append('rect').attr('x', 6).attr('y', 18).attr('width', 88).attr('height', 48)
        .attr('rx', 5).attr('fill', event.positive ? '#dce1d6' : '#dfb092');
      strip.append('rect').attr('x', 6).attr('y', 34).attr('width', 88).attr('height', 16)
        .attr('fill', event.positive ? '#dfb092' : '#dce1d6');
      strip.append('line').attr('x1', 6).attr('x2', 94).attr('y1', 42).attr('y2', 42)
        .attr('stroke', '#283d32').attr('stroke-dasharray', '3 3');
      size = 'Across every branch of A + B';
      explanation = `Orange marks clean points ${event.positive ? 'within' : 'beyond'} ${event.limit.toFixed(3)} standard deviations of their generating branch’s centerline, measured perpendicular to it.`;
    } else {
      if (event.family === 'subtree') {
        explanation = `The shared root stem and every descendant on the ${event.fork === 'L' ? 'left' : 'right'} side of Tree A’s first fork form one connected subtree with ${event.tips.length} terminal tips.`;
      } else if (event.family === 'path') {
        const tips = [ends(selected[0])[0], ends(selected.at(-1))[1]];
        marks.selectAll('circle').data(tips).join('circle').attr('class','selected-tip')
          .attr('r',2.7).attr('cx', p => x(p[0])).attr('cy', p => y(p[1]))
          .style('fill', (_, i) => i ? '#fff' : '#ad582f');
        explanation = `Follow the connected route from the filled root to Tree A’s most distant terminal tip (${event.tip}). Each letter is a left or right turn.`;
      } else if (event.family === 'thickness') {
        explanation = `A segment belongs here when its clean transverse standard deviation is ${id === 'thick-root' ? 'at least' : 'below'} ${event.widthCutoff.toFixed(3)} plot units. The whole cross-section of every selected segment is included.`;
      } else {
        explanation = id === 'all' ? 'Every point satisfies this condition. All strengths follow the same flow.'
          : 'All branches of Tree A belong to this condition. Tree A carries half of the original mixture mass.';
      }
    }
    svg.classed('single-branch', event.branches === 1).attr('aria-label', event.title + (band ? ' · cross-section of a branch from either tree' : ' highlighted on its tree'));
    const prior = (100 * event.prior).toLocaleString('en-US', {maximumFractionDigits: 2});
    document.querySelector('#condition-size').textContent = size + ' · ' + prior + '% of mixture mass';
    document.querySelector('#condition-explanation').textContent = explanation;
    rows.select('button').attr('aria-pressed', ([key]) => String(id === key));
  }

  // Keep sub-pixel fixed-point differences from reading as an exact zero.
  const radius = value => value < .001 ? '<0.001' : value.toFixed(3);

  function compare(spread, w) {
    const table = measurements[spread];
    // Each row compares independently solved trajectories at exactly the same w.
    const weight = weights.reduce((a, b) => Math.abs(a - w) <= Math.abs(b - w) ? a : b);
    if (weight === lastWeight && spread === lastSpread) return;
    lastWeight = weight;
    lastSpread = spread;
    document.querySelector('#condition-compare-weight').textContent =
      'w = 1 → ' + weight + ' · target σ = ' + spread;
    rows.each(function([id]) {
      const baseline = table[id][1], now = table[id][weight];
      const cells = this.querySelectorAll('td');
      cells[0].querySelector('.group-values').textContent = baseline.effective.toFixed(2) + ' → ' + now.effective.toFixed(2);
      cells[0].style.setProperty('--reference', (baseline.effective - 1) / (groupCount - 1) * 100 + '%');
      cells[0].style.setProperty('--current', (now.effective - 1) / (groupCount - 1) * 100 + '%');
      cells[1].textContent = radius(baseline.radius) + ' → ' + radius(now.radius);
    });
  }
  return {select, compare};
}
