// Draws each ASL letter as a small hand pictogram, built from finger
// coordinates rather than a copyrighted chart image. Extended fingers stand up,
// curled fingers fold into the palm, and the thumb moves per letter — the same
// shape the recognizer is looking for, so the guide and the reader agree.

const DEG = Math.PI / 180;
const lerp = (a, b, t) => a + (b - a) * t;

// Knuckle anchor + the direction each finger points when extended (deg, y-down
// so -90 is straight up). The slight fan makes an open hand look natural.
const KNUCKLE = {
  index: { x: 34, y: 56, ang: -98 },
  middle: { x: 47, y: 52, ang: -91 },
  ring: { x: 59, y: 55, ang: -84 },
  pinky: { x: 69, y: 61, ang: -76 },
};

// Thumb as a short poly-line, one shape per letter family.
const THUMB = {
  across: [[30, 84], [41, 68], [55, 62]], // over the palm (B, U, V, W...)
  front: [[30, 84], [43, 66], [59, 61]], // across the front of a fist (S, E...)
  side: [[33, 88], [32, 68], [33, 50]], // up the side of a fist (A)
  out: [[33, 88], [16, 82], [6, 70]], // out to the side (L, Y)
  up: [[31, 86], [35, 65], [40, 48]], // up between the fingers (K)
  curve: [[31, 90], [14, 77], [9, 60]], // curved open (C)
  pinch: [[30, 88], [36, 67], [41, 55]], // meeting a fingertip (F, O, D)
};
const PINCH = { x: 41, y: 54 }; // where a pinching fingertip meets the thumb

const pt = (k, ang, len) => ({
  x: k.x + Math.cos(ang * DEG) * len,
  y: k.y + Math.sin(ang * DEG) * len,
});

// Joint points for one finger given its state.
function fingerPoints(name, state, ang) {
  const k = KNUCKLE[name];
  const a = ang ?? k.ang;
  const inward = Math.sign(48 - k.x) || -1;
  switch (state) {
    case "u": // up / extended
      return [k, pt(k, a, 18), pt(k, a, 34)];
    case "h": // half-curved (C)
      return [k, pt(k, a, 15), { x: pt(k, a, 15).x + inward * 9, y: pt(k, a, 15).y - 2 }];
    case "g": // gathered inward to meet the thumb (O)
      return [k, pt(k, a, 13), { x: lerp(pt(k, a, 13).x, PINCH.x + 4, 0.6), y: lerp(pt(k, a, 13).y, PINCH.y, 0.6) }];
    case "b": // bent hook (X)
      return [k, pt(k, a, 19), { x: pt(k, a, 19).x, y: pt(k, a, 19).y + 8 }];
    case "p": // pinch to the thumb (F, D)
      return [k, { x: (k.x + PINCH.x) / 2, y: (k.y + PINCH.y) / 2 - 6 }, PINCH];
    case "c": // curled into the palm
    default:
      return [k, pt(k, a, 9), { x: k.x + inward * 3, y: k.y + 6 }];
  }
}

const poly = (points, w) =>
  `<polyline points="${points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}" ` +
  `fill="none" stroke="currentColor" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`;

const PALM =
  '<path d="M33 56 L47 51 L60 55 L71 62 L68 93 L57 102 L39 101 L28 86 Z" ' +
  'fill="currentColor" stroke="currentColor" stroke-width="6" stroke-linejoin="round"/>';

function motionArrow(kind) {
  const dash = 'fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-dasharray="3 3" opacity="0.65"';
  const head =
    '<marker id="mh" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">' +
    '<path d="M0 0 L6 3 L0 6 Z" fill="currentColor" opacity="0.65"/></marker>';
  if (kind === "J")
    return `<defs>${head}</defs><path d="M76 16 L76 40 Q76 50 62 48" ${dash} marker-end="url(#mh)"/>`;
  // Z: little zig-zag
  return `<defs>${head}</defs><path d="M26 14 L46 14 L28 32 L48 32" ${dash} marker-end="url(#mh)"/>`;
}

// Build the SVG for one letter spec.
export function letterFigureSVG(spec) {
  const [i, m, r, p] = spec.fingers.split("");
  const a = spec.a || {};
  let body = PALM;
  // Draw ring/pinky first so index/middle sit on top for crossed shapes.
  body += poly(fingerPoints("pinky", p, a.pinky), 9);
  body += poly(fingerPoints("ring", r, a.ring), 9);
  if (spec.cross) {
    body += poly(fingerPoints("index", i, -80), 9); // lean right
    body += poly(fingerPoints("middle", m, -100), 9); // lean left → they cross
  } else {
    body += poly(fingerPoints("middle", m, a.middle), 9);
    body += poly(fingerPoints("index", i, a.index), 9);
  }
  body += poly(THUMB[spec.thumb].map(([x, y]) => ({ x, y })), 10);
  if (spec.motion) body += motionArrow(spec.motion);

  const rot = { up: 0, right: 90, down: 180, left: -90 }[spec.orient || "up"];
  const g = rot ? `<g transform="rotate(${rot} 48 74)">${body}</g>` : body;
  return `<svg class="hand-svg" viewBox="0 0 96 116" role="img" aria-label="ASL letter ${spec.letter}">${g}</svg>`;
}

// letter, reliability tier, plain-language how-to, finger states (index,middle,
// ring,pinky), thumb family, and any orientation/motion tweaks.
const F = (letter, tier, desc, fingers, thumb, opts = {}) => ({
  letter, tier, desc, fingers, thumb, ...opts,
});

export const LETTERS = [
  F("A", "warn", "Fist, thumb resting up the side.", "cccc", "side"),
  F("B", "good", "Flat hand, fingers up together, thumb across the palm.", "uuuu", "across"),
  F("C", "warn", "Curve your whole hand into a C.", "hhhh", "curve"),
  F("D", "warn", "Index up, the other fingertips meet the thumb.", "uccc", "pinch"),
  F("E", "warn", "Fingers curled down onto the thumb.", "cccc", "front"),
  F("F", "good", "Thumb and index pinch a circle, three fingers up.", "puuu", "pinch"),
  F("G", "warn", "Index and thumb out, pointing sideways.", "uccc", "out", { orient: "right" }),
  F("H", "warn", "Index and middle out together, pointing sideways.", "uucc", "across", { orient: "right" }),
  F("I", "good", "Pinky up, everything else a fist.", "cccu", "across"),
  F("J", "bad", "Pinky up, then draw a J. Needs motion.", "cccu", "across", { motion: "J" }),
  F("K", "warn", "Index and middle up in a V, thumb between them.", "uucc", "up", { a: { index: -99, middle: -85 } }),
  F("L", "good", "Thumb and index make an L.", "uccc", "out"),
  F("M", "warn", "Thumb tucked under three fingers.", "cccc", "front"),
  F("N", "warn", "Thumb tucked under two fingers.", "cccc", "front"),
  F("O", "warn", "Fingertips and thumb form an O.", "gggg", "pinch"),
  F("P", "warn", "Like K, but pointing down.", "uucc", "up", { orient: "down", a: { index: -99, middle: -85 } }),
  F("Q", "warn", "Like G, but pointing down.", "uccc", "out", { orient: "down" }),
  F("R", "warn", "Cross index and middle fingers.", "uucc", "across", { cross: true }),
  F("S", "warn", "Fist, thumb across the front.", "cccc", "front"),
  F("T", "warn", "Thumb poking up between index and middle.", "cccc", "front"),
  F("U", "good", "Index and middle up, held together.", "uucc", "across", { a: { index: -94, middle: -88 } }),
  F("V", "good", "Index and middle up, spread apart.", "uucc", "across", { a: { index: -104, middle: -78 } }),
  F("W", "good", "Index, middle, and ring up.", "uuuc", "across"),
  F("X", "warn", "Index finger hooked like a claw.", "bccc", "across"),
  F("Y", "good", "Thumb and pinky out, hang-loose.", "cccu", "out"),
  F("Z", "bad", "Index finger draws a Z. Needs motion.", "uccc", "across", { motion: "Z" }),
];

// Populate the alphabet guide grid with figures + text.
export function renderGuide(container) {
  container.innerHTML = LETTERS.map(
    (s) =>
      `<li class="${s.tier}"><span class="fig">${letterFigureSVG(s)}</span>` +
      `<div class="meta"><b>${s.letter}</b><span>${s.desc}</span></div></li>`
  ).join("");
}
