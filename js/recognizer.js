// Rule-based ASL fingerspelling recognizer.
//
// Maps a hand pose to an ASL letter from finger geometry. Confidence reflects
// how reliably a letter can be told apart by a single camera:
//   high  (0.8+)  visually distinct    B I L V W Y U F D O
//   mid   (0.5-0.7) needs a clean pose  A S C K R X G H
//   low   (<0.5)  genuinely ambiguous  E M N T   (teach mode recommended)
// J and Z need motion and are handled in app.js, not here.

import {
  fingerStates,
  indexMiddleSpread,
  indexMiddleCrossed,
  indexHooked,
  handPointing,
  tipGap,
  thumbUpAngle,
  thumbBetweenIndexMiddle,
  thumbTipHigh,
  fingersToThumbMax,
  fingerCurved,
  FINGERS,
} from "./landmarks.js";

const key = (f) =>
  [f.thumb, f.index, f.middle, f.ring, f.pinky].map((b) => (b ? 1 : 0)).join("");

// Raw pose readout for the optional on-screen debug line.
export function poseSignature(lm) {
  const f = fingerStates(lm);
  return {
    key: key(f),
    thumbDeg: Math.round((thumbUpAngle(lm) * 180) / Math.PI),
    point: handPointing(lm),
  };
}

export function classifyLetter(lm) {
  const f = fingerStates(lm);
  const point = handPointing(lm);
  const up = [f.index, f.middle, f.ring, f.pinky].filter(Boolean).length; // fingers only

  // --- Contact / curved shapes, checked before finger-pattern matching ---

  // F: thumb + index pinch into a circle, the other three fingers up.
  if (f.middle && f.ring && f.pinky &&
      tipGap(lm, FINGERS.thumb.tip, FINGERS.index.tip) < 0.35) {
    return { letter: "F", confidence: 0.82 };
  }

  // O: every fingertip curls in to meet the thumb in a round "O".
  if (up === 0 && fingersToThumbMax(lm) < 0.5 &&
      tipGap(lm, FINGERS.thumb.tip, FINGERS.index.tip) < 0.45) {
    return { letter: "O", confidence: 0.66 };
  }

  // C: open, curved hand — fingers curved (not straight, not fisted) with a
  // clear gap between the thumb and the fingertips (the mouth of the C).
  const curvedCount =
    (fingerCurved(lm, "index") ? 1 : 0) +
    (fingerCurved(lm, "middle") ? 1 : 0) +
    (fingerCurved(lm, "ring") ? 1 : 0);
  const cGap = tipGap(lm, FINGERS.thumb.tip, FINGERS.index.tip);
  if (up === 0 && curvedCount >= 2 && cGap > 0.35 && cGap < 1.35) {
    return { letter: "C", confidence: 0.55 };
  }

  // No fingers standing up: it's either a hooked X or the fist family. Handled
  // here (not in the switch) because a hooked or fisted finger never reads as
  // "extended", so these could never reach a finger-pattern case.
  if (up === 0) {
    // X: index hooked like a claw while the others stay fully closed.
    if (indexHooked(lm) && !fingerCurved(lm, "middle") && !fingerCurved(lm, "ring")) {
      return { letter: "X", confidence: 0.55 };
    }
    return classifyFist(lm);
  }

  // --- One or more fingers up: match on the full thumb+finger pattern ---
  switch (key(f)) {
    case "01111": // four fingers up, thumb tucked across palm
      return { letter: "B", confidence: 0.85 };
    case "11111": // relaxed open hand — "at rest", not a letter
      return { letter: null, confidence: 0 };

    case "00001": // pinky only
      return { letter: "I", confidence: 0.86 };

    case "10001": // thumb + pinky ("hang loose")
      return { letter: "Y", confidence: 0.9 };

    case "11000": // thumb + index out: L up, G sideways, Q pointing down
      if (point === "left" || point === "right") return { letter: "G", confidence: 0.6 };
      if (point === "down") return { letter: "Q", confidence: 0.55 };
      return { letter: "L", confidence: 0.9 };

    case "01100": // index + middle up
      return classifyTwoFinger(lm, point);

    case "11100": // thumb reads out too, still index+middle up → K / P
      return classifyTwoFinger(lm, point);

    case "01110": // index + middle + ring
      return { letter: "W", confidence: 0.85 };

    case "01000": // index only: D up, G if pointed sideways
      if (point === "left" || point === "right") return { letter: "G", confidence: 0.5 };
      return { letter: "D", confidence: 0.64 };
  }

  return { letter: null, confidence: 0 };
}

// index + middle up: R (crossed), K/P (thumb up between them), H (sideways),
// or V / U (spread vs together).
function classifyTwoFinger(lm, point) {
  if (indexMiddleCrossed(lm)) return { letter: "R", confidence: 0.6 };
  // K/P: the thumb stands UP between the two fingers, tip above the knuckles.
  // The elevation check is what separates K from a U/V whose thumb rests low.
  if (thumbBetweenIndexMiddle(lm) && thumbTipHigh(lm)) {
    return point === "down"
      ? { letter: "P", confidence: 0.55 }
      : { letter: "K", confidence: 0.6 };
  }
  if (point === "left" || point === "right") return { letter: "H", confidence: 0.62 };
  return indexMiddleSpread(lm)
    ? { letter: "V", confidence: 0.86 }
    : { letter: "U", confidence: 0.74 };
}

// The fist family: A, S, and the hard set E/M/N/T. In a 2D image the thumb
// overlaps the curled fingers in all of them, so E/M/N/T can't be separated
// from S reliably by geometry — trying only cannibalizes the dependable S, so
// those four are left to teach mode (that's what "train the alphabet" is for).
function classifyFist(lm) {
  // Thumb riding up the side of the fist → A; lying across the front → S.
  return thumbUpAngle(lm) < 0.95
    ? { letter: "A", confidence: 0.64 }
    : { letter: "S", confidence: 0.62 };
}
