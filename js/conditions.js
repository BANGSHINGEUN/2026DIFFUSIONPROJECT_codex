import {conditionDensityPainter} from './condition-geometry.js?v=30';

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

function conditionDescription(id, event, geometry) {
  const count = event.tree ? geometry.filter(segment => segment.tree === event.tree).length : geometry.length;
  let size = event.branches + ' of ' + count + ' branch segments';
  let explanation;
  if (event.family === 'band') {
    size = 'Across every branch of A + B';
    explanation = `This condition selects clean points ${event.positive ? 'within' : 'beyond'} ${event.limit.toFixed(3)} standard deviations of their generating branch’s centerline, measured perpendicular to it.`;
  } else if (event.family === 'subtree') {
    explanation = `The shared root stem and every descendant on the ${event.fork === 'L' ? 'left' : 'right'} side of Tree A’s first fork form one connected subtree with ${event.tips.length} terminal tips.`;
  } else if (event.family === 'path') {
    explanation = `The connected route runs from the root to Tree A’s most distant terminal tip (${event.tip}). Each letter is a left or right turn.`;
  } else if (event.family === 'thickness') {
    explanation = `A segment belongs here when its clean transverse standard deviation is ${id === 'thick-root' ? 'at least' : 'below'} ${event.widthCutoff.toFixed(3)} plot units. The whole cross-section of every selected segment is included.`;
  } else {
    explanation = id === 'all' ? 'Every point satisfies this condition. The score and the particle paths are the same at every guidance strength.'
      : 'All branches of Tree A belong to this condition. Tree A carries half of the original mixture mass.';
  }
  const prior = (100 * event.prior).toLocaleString('en-US', {maximumFractionDigits: 2});
  return {size: size + ' · ' + prior + '% of mixture mass', explanation};
}

function endpointThumbnail(event, geometry, preview, endpointDensity) {
  const paint = conditionDensityPainter(event, geometry);
  const images = new Map();
  return (spread, regions) => {
    const key = spread + ':' + (event.family === 'band' && regions);
    if (!images.has(key)) {
      const frame = preview?.frames[spread];
      const stored = Boolean(frame?.contours);
      const source = stored ? Promise.resolve(frame) : endpointDensity(event, spread);
      const image = source.then(({meta, contours}) => {
        const canvas = document.createElement('canvas');
        // Paint in card-sized coordinates so the plot's contour strokes remain legible.
        const width = 108, height = 90, pixelRatio = 2;
        canvas.width = width * pixelRatio;
        canvas.height = height * pixelRatio;
        const ctx = canvas.getContext('2d');
        ctx.scale(pixelRatio, pixelRatio);
        const [xmin, ymin, xmax, ymax] = stored ? preview.bounds : [-2, -2, 2, 2];
        const unit = Math.min((width - 4) / (xmax - xmin), (height - 4) / (ymax - ymin));
        const center = [(xmin + xmax) / 2, (ymin + ymax) / 2];
        const x = v => width / 2 + (v - center[0]) * unit;
        const y = v => height / 2 - (v - center[1]) * unit;
        paint({ctx, width, height, left: 0, top: 0, right: width,
          bottom: height, unit, center, x, y}, {meta, contours, sigma: spread}, regions);
        return canvas.toDataURL();
      }).catch(error => {
        images.delete(key);
        throw error;
      });
      images.set(key, image);
    }
    return images.get(key);
  };
}

export function conditionControls(catalog, previews, endpointDensity, choose) {
  const {events, geometry} = catalog;
  const entries = Object.entries(events);
  const thumbnails = new Map(entries.map(([id, event]) =>
    [id, endpointThumbnail(event, geometry, previews[id], endpointDensity)]));
  const shortNames = {all: 'Both trees', core: 'Centerlines'};
  for (const group of document.querySelectorAll('.condition-options')) {
    const cards = d3.select(group).selectAll('label').data(entries).join('label')
      .attr('class', 'condition-card').attr('title', ([, event]) => event.title);
    cards.append('input').attr('type', 'radio').attr('name', group.id).attr('value', ([id]) => id)
      .on('change', (_, [id]) => choose(id));
    cards.append('img').attr('alt', '').attr('data-preview', ([id]) => id);
    const strip = cards.filter(([, event]) => event.family === 'band')
      .append('svg').attr('class', 'condition-cross-section').attr('viewBox', '0 0 36 20')
      .attr('aria-hidden', 'true').attr('focusable', 'false');
    const selected = '#c47c50', complement = '#d3dbd1';
    strip.append('rect').attr('width', 36).attr('height', 20)
      .attr('fill', ([, event]) => event.positive ? complement : selected);
    strip.append('rect').attr('y', 6.5).attr('width', 36).attr('height', 7)
      .attr('fill', ([, event]) => event.positive ? selected : complement);
    strip.append('path').attr('d', 'M0 10H36').attr('stroke', '#526155')
      .attr('stroke-width', 1).attr('stroke-dasharray', '2 2');
    cards.append('span').text(([id, event]) => shortNames[id] ?? event.title.split(' · ').at(-1));
  }
  const radios = document.querySelectorAll('.condition-card input');
  let lastEvent;

  function select(id) {
    if (id === lastEvent) return;
    lastEvent = id;
    for (const radio of radios) radio.checked = radio.value === id;
    const {size, explanation} = conditionDescription(id, events[id], geometry);
    document.querySelector('#condition-size').textContent = size;
    document.querySelector('#condition-explanation').textContent = explanation;
  }

  let previewSpread, previewRegions, revision = 0;
  function setNoise(spread, regions) {
    if (spread === previewSpread && regions === previewRegions) return;
    previewSpread = spread;
    previewRegions = regions;
    const current = ++revision;
    for (const [id, thumbnail] of thumbnails) {
      const cards = document.querySelectorAll(`.condition-card img[data-preview="${id}"]`);
      thumbnail(spread, regions).then(src => {
        if (current === revision) for (const card of cards) card.src = src;
      }).catch(() => {
        if (current === revision) for (const card of cards) card.removeAttribute('src');
      });
    }
    for (const label of document.querySelectorAll('[data-preview-noise]')) {
      label.textContent = 'Endpoint density · t = 0 · σ = ' + spread;
    }
  }
  return {select, setNoise};
}
