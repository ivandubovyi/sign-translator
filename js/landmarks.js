// Geometry helpers for MediaPipe hand landmarks.
// Each landmark is {x, y, z} in normalized image space (0..1 for x/y).
//
// Landmark index map (MediaPipe Hands, 21 points):
//   0  wrist
//   1-4   thumb   (cmc, mcp, ip, tip)
//   5-8   index   (mcp, pip, dip, tip)
//   9-12  middle  (mcp, pip, dip, tip)
//   13-16 ring    (mcp, pip, dip, tip)
//   17-20 pinky   (mcp, pip, dip, tip)

export const WRIST = 0;

export const FINGERS = {
  thumb: { mcp: 2, pip: 3, dip: 3, tip: 4 },
  index: { mcp: 5, pip: 6, dip: 7, tip: 8 },
  middle: { mcp: 9, pip: 10, dip: 11, tip: 12 },
  ring: { mcp: 13, pip: 14, dip: 15, tip: 16 },
  pinky: { mcp: 17, pip: 18, dip: 19, tip: 20 },
};

// Full joint chains, wrist-side to tip, used for the straightness measure.
const CHAINS = {
  thumb: [1, 2, 3, 4],
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20],
};
const NAMES = ["thumb", "index", "middle", "ring", "pinky"];

export const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
export const dist2d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// Interior angle (radians) at vertex b for the path a-b-c. Straight ≈ π, folded ≈ 0.
export function angle(a, b, c) {
  const v1 = { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
  const v2 = { x: c.x - b.x, y: c.y - b.y, z: c.z - b.z };
  const dot = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
  const m = Math.hypot(v1.x, v1.y, v1.z) * Math.hypot(v2.x, v2.y, v2.z) || 1e-6;
  return Math.acos(Math.max(-1, Math.min(1, dot / m)));
}

// Rough hand size, used to make distance checks scale-invariant.
export function handScale(lm) {
  return dist2d(lm[WRIST], lm[FINGERS.middle.mcp]) || 1e-6;
}

// Straightness of a finger in [0,1]: 1 = perfectly straight, lower = more bent.
// = (tip-to-base straight line) / (summed joint-to-joint path length).
// Rotation- and scale-invariant, which makes it reliable however the hand turns.
export function straightness(lm, name) {
  const c = CHAINS[name];
  const chord = dist(lm[c[0]], lm[c[3]]);
  const path =
    dist(lm[c[0]], lm[c[1]]) + dist(lm[c[1]], lm[c[2]]) + dist(lm[c[2]], lm[c[3]]);
  return chord / (path || 1e-6);
}

const EXT = 0.82; // straightness above this = finger extended
const HOOK = 0.6; // between HOOK and EXT = a bent/hooked finger (e.g. X)

// Per-finger straightness numbers.
export function fingerStraightness(lm) {
  const out = {};
  for (const n of NAMES) out[n] = straightness(lm, n);
  return out;
}

// Thumb is treated separately: "out" when its tip sits far from the index
// knuckle in the image plane (as in A, L, Y), "in" when tucked across the
// palm (as in B, E, S).
function thumbExtended(lm) {
  return dist2d(lm[FINGERS.thumb.tip], lm[FINGERS.index.mcp]) / handScale(lm) > 0.62;
}

// Returns { thumb, index, middle, ring, pinky } booleans (extended?).
export function fingerStates(lm) {
  const s = fingerStraightness(lm);
  return {
    thumb: thumbExtended(lm),
    index: s.index > EXT,
    middle: s.middle > EXT,
    ring: s.ring > EXT,
    pinky: s.pinky > EXT,
  };
}

// Is the index finger hooked (bent but not fully closed)? Used for X.
export function indexHooked(lm) {
  const s = straightness(lm, "index");
  return s > HOOK && s <= EXT;
}

// Is a finger curved (open but not straight, not fisted)? Used for C.
export function fingerCurved(lm, name) {
  const s = straightness(lm, name);
  return s > 0.5 && s <= EXT;
}

// Are index and middle fingers spread apart (V) vs. held together (U)?
export function indexMiddleSpread(lm) {
  const gap = dist2d(lm[FINGERS.index.tip], lm[FINGERS.middle.tip]);
  return gap / handScale(lm) > 0.42;
}

// Do the index and middle fingers cross over each other? Used for R.
export function indexMiddleCrossed(lm) {
  // In screen space the tips swap sides relative to their knuckles.
  const knuckleOrder = Math.sign(lm[FINGERS.index.mcp].x - lm[FINGERS.middle.mcp].x);
  const tipOrder = Math.sign(lm[FINGERS.index.tip].x - lm[FINGERS.middle.tip].x);
  const close =
    dist2d(lm[FINGERS.index.tip], lm[FINGERS.middle.tip]) / handScale(lm) < 0.22;
  return knuckleOrder !== 0 && tipOrder !== 0 && knuckleOrder !== tipOrder && close;
}

// Distance between two fingertips, normalized by hand size.
export function tipGap(lm, aTip, bTip) {
  return dist2d(lm[aTip], lm[bTip]) / handScale(lm);
}

// Normalized distance from the thumb tip to any landmark.
export function thumbGapTo(lm, idx) {
  return dist2d(lm[FINGERS.thumb.tip], lm[idx]) / handScale(lm);
}

// Largest normalized distance from any fingertip to the thumb tip. Small only
// when EVERY finger curls in to meet the thumb (a real O), which separates O
// from a fist where just the index happens to sit near the thumb (A).
export function fingersToThumbMax(lm) {
  const tips = [FINGERS.index.tip, FINGERS.middle.tip, FINGERS.ring.tip, FINGERS.pinky.tip];
  return Math.max(...tips.map((t) => thumbGapTo(lm, t)));
}

// Angle (radians) between the thumb's pointing direction and the hand's "up"
// axis (wrist -> middle knuckle). Small when the thumb points up alongside the
// fist (ASL "A"); near π/2 when it lies across the front of the fist ("S").
export function thumbUpAngle(lm) {
  const up = {
    x: lm[FINGERS.middle.mcp].x - lm[WRIST].x,
    y: lm[FINGERS.middle.mcp].y - lm[WRIST].y,
  };
  const th = {
    x: lm[FINGERS.thumb.tip].x - lm[FINGERS.thumb.mcp].x,
    y: lm[FINGERS.thumb.tip].y - lm[FINGERS.thumb.mcp].y,
  };
  const dot = up.x * th.x + up.y * th.y;
  const m = Math.hypot(up.x, up.y) * Math.hypot(th.x, th.y) || 1e-6;
  return Math.acos(Math.max(-1, Math.min(1, dot / m)));
}

// Is the thumb tip sitting between the index and middle knuckles (K, T)?
export function thumbBetweenIndexMiddle(lm) {
  const tx = lm[FINGERS.thumb.tip].x;
  const a = lm[FINGERS.index.mcp].x;
  const b = lm[FINGERS.middle.mcp].x;
  const m = handScale(lm) * 0.22;
  return tx > Math.min(a, b) - m && tx < Math.max(a, b) + m;
}

// Does the thumb tip poke UP above the knuckle row (as in K), rather than
// staying folded low across the palm (as in U, V)? Measured along the hand's
// own up-axis, so it holds however the hand is tilted.
export function thumbTipHigh(lm) {
  const w = lm[WRIST];
  const up = {
    x: lm[FINGERS.middle.mcp].x - w.x,
    y: lm[FINGERS.middle.mcp].y - w.y,
  };
  const mag = Math.hypot(up.x, up.y) || 1e-6;
  const proj = (p) => ((p.x - w.x) * up.x + (p.y - w.y) * up.y) / mag;
  return proj(lm[FINGERS.thumb.tip]) > proj(lm[FINGERS.index.mcp]) + handScale(lm) * 0.15;
}

// Coarse direction the fingers point: "up" | "down" | "left" | "right".
// Lets us separate e.g. an upright U from a sideways H.
export function handPointing(lm) {
  const dx = lm[FINGERS.middle.mcp].x - lm[WRIST].x;
  const dy = lm[FINGERS.middle.mcp].y - lm[WRIST].y;
  if (Math.abs(dy) >= Math.abs(dx)) return dy < 0 ? "up" : "down";
  return dx < 0 ? "left" : "right";
}

// Build a translation/scale/rotation-normalized feature vector for KNN matching.
// - origin at the wrist
// - scaled by hand size
// - rotated in-plane so wrist->middle-knuckle points "up", giving orientation
//   invariance so a sign is recognized however the hand is tilted.
export function normalize(lm) {
  const w = lm[WRIST];
  const ref = lm[FINGERS.middle.mcp];
  const s = handScale(lm);
  const theta = Math.atan2(ref.y - w.y, ref.x - w.x) + Math.PI / 2; // align to vertical
  const cos = Math.cos(-theta);
  const sin = Math.sin(-theta);
  const out = [];
  for (const p of lm) {
    const dx = (p.x - w.x) / s;
    const dy = (p.y - w.y) / s;
    out.push(dx * cos - dy * sin, dx * sin + dy * cos, (p.z - w.z) / s);
  }
  return out;
}

export function vecDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

// Feature vector for the factory k-NN model. MUST match how the bundled dataset
// was built (Kazuhito-style): 21 landmarks made wrist-relative in PIXEL space
// (x*width, y*height), flattened to 42 values, divided by the max absolute
// value. w/h are the video's pixel dimensions. Any change here must be mirrored
// in scratchpad/build.mjs or the model stops matching.
export function preprocessKeypoint(lm, w, h) {
  const bx = lm[WRIST].x;
  const by = lm[WRIST].y;
  const out = new Array(lm.length * 2);
  let maxv = 1e-6;
  for (let i = 0; i < lm.length; i++) {
    const x = (lm[i].x - bx) * w;
    const y = (lm[i].y - by) * h;
    out[i * 2] = x;
    out[i * 2 + 1] = y;
    if (Math.abs(x) > maxv) maxv = Math.abs(x);
    if (Math.abs(y) > maxv) maxv = Math.abs(y);
  }
  for (let i = 0; i < out.length; i++) out[i] /= maxv;
  return out;
}
