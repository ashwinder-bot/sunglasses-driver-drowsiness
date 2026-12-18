// Pure functions (no DOM) so they can be unit-tested with node.
const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

export const LEFT_EYE = [33, 160, 158, 133, 153, 144];
export const RIGHT_EYE = [362, 385, 387, 263, 373, 380];

/** Eye Aspect Ratio (Soukupova & Cech). ~0.30 open, <0.20 closed. */
export function ear(lm, idx) {
  const [p1, p2, p3, p4, p5, p6] = idx.map((i) => lm[i]);
  return (d(p2, p6) + d(p3, p5)) / (2 * d(p1, p4));
}

/** Mouth Aspect Ratio from inner lips: vertical opening / mouth width. */
export function mar(lm) {
  const v = (d(lm[81], lm[178]) + d(lm[13], lm[14]) + d(lm[311], lm[402])) / 3;
  return v / d(lm[78], lm[308]);
}

/** Pitch (degrees) from a column-major 4x4 face transformation matrix. */
export function pitchFromMatrix(m) {
  return (Math.atan2(m[6], m[10]) * 180) / Math.PI;
}

/** Fraction of samples in [{t,v}] satisfying pred within the last `sec` seconds. */
export function fraction(buf, now, sec, pred) {
  const w = buf.filter((s) => now - s.t <= sec);
  return w.length ? w.filter((s) => pred(s.v)).length / w.length : 0;
}

/**
 * Fuse channel scores (each 0..1) with weights; channels set to null are
 * dropped and the remaining weights renormalised (sunglasses mode).
 */
export function fuse(scores, weights) {
  let sw = 0, s = 0;
  for (const k of Object.keys(weights)) {
    if (scores[k] == null) continue;
    sw += weights[k];
    s += weights[k] * scores[k];
  }
  return sw ? s / sw : 0;
}

export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
