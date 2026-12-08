// Each block stores one guidance strength, then sampling time, then paired x/y coordinates.
export function unpackSweep(buffer, weights, frames, particles, scale, offset = [0, 0]) {
  const encoded = new Int16Array(buffer);
  const row = particles * 2, block = frames * row;
  if (encoded.length !== weights.length * block) throw new Error('Unexpected trajectory sweep size');
  for (let i = block; i < encoded.length; i++) encoded[i] += encoded[i - block];
  for (let start = 0; start < encoded.length; start += block) {
    for (let i = start + row; i < start + block; i++) encoded[i] += encoded[i - row];
  }
  return function trajectory(w, result = new Float32Array(block)) {
    let upper = weights.findIndex(value => value >= w);
    if (upper < 0) upper = weights.length - 1;
    const lower = Math.max(0, upper - 1);
    const lo = lower * block, hi = upper * block;
    if (w >= weights[upper] || upper === lower) {
      for (let i = 0; i < block; i++) result[i] = scale * (encoded[hi + i] + offset[i % 2]);
    } else {
      const t = (w - weights[lower]) / (weights[upper] - weights[lower]);
      for (let i = 0; i < block; i++) result[i] = scale * (encoded[lo + i] + offset[i % 2] + t * (encoded[hi + i] - encoded[lo + i]));
    }
    return result;
  };
}
