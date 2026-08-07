// Word layer: turns a fingerspelled letter stream into real words. Two jobs:
//   - live autocomplete: as you spell a prefix, suggest common words
//   - correction: snap a near-miss spelling (one wrong/missing letter, a common
//     recognizer error) to the closest real word
// All offline, from the bundled frequency list. WORDS is ordered by frequency,
// so lower index = more common.

import { WORDS } from "./words.js";

const SET = new Set(WORDS);
const RANK = new Map(WORDS.map((w, i) => [w, i]));

export function isWord(w) {
  return SET.has(w.toUpperCase());
}

// Top-n common words that start with the given prefix (longer than it).
export function complete(prefix, n = 3) {
  const P = prefix.toUpperCase();
  if (!P) return [];
  const out = [];
  for (const w of WORDS) {
    if (w.length > P.length && w.startsWith(P)) {
      out.push(w);
      if (out.length >= n) break;
    }
  }
  return out;
}

// Bounded Damerau-Levenshtein: returns the true distance, or max+1 once it's
// clear the distance exceeds max (early-out keeps it cheap).
function editDistance(a, b, max) {
  const la = a.length, lb = b.length;
  if (Math.abs(la - lb) > max) return max + 1;
  let prevprev = new Array(lb + 1).fill(0);
  const prev = new Array(lb + 1);
  const cur = new Array(lb + 1);
  for (let j = 0; j <= lb; j++) prev[j] = j;
  for (let i = 1; i <= la; i++) {
    cur[0] = i;
    let best = cur[0];
    for (let j = 1; j <= lb; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1])
        v = Math.min(v, prevprev[j - 2] + 1); // transposition
      cur[j] = v;
      if (v < best) best = v;
    }
    if (best > max) return max + 1;
    prevprev = prev.slice();
    for (let j = 0; j <= lb; j++) prev[j] = cur[j];
  }
  return prev[lb];
}

// Closest real word within `max` edits (prefers the more common one on ties).
export function correct(word, max = 2) {
  const W = word.toUpperCase();
  if (W.length < 2 || SET.has(W)) return SET.has(W) ? W : null;
  let best = null, bestD = max + 1, bestRank = Infinity;
  for (const c of WORDS) {
    if (Math.abs(c.length - W.length) > max) continue;
    const d = editDistance(W, c, max);
    if (d < bestD || (d === bestD && RANK.get(c) < bestRank)) {
      best = c; bestD = d; bestRank = RANK.get(c);
      if (d === 1 && RANK.get(c) < 400) break; // a very common 1-edit fix is good enough
    }
  }
  return bestD <= max ? best : null;
}

// Candidates for the on-screen suggestion bar: completions first, then a
// correction if the current spelling isn't already a word.
export function candidates(word, n = 3) {
  const W = word.toUpperCase();
  if (W.length < 1) return [];
  const list = complete(W, n);
  if (!SET.has(W) && W.length >= 2 && list.length < n) {
    const c = correct(W, 2);
    if (c && c !== W && !list.includes(c)) list.push(c);
  }
  return list.slice(0, n);
}

// Hands-free cleanup applied when a word is finalized (on a pause/space):
// keep valid words; fix a single wrong/missing letter; finish an obvious short
// prefix; otherwise leave it exactly as spelled.
export function bestWord(word) {
  const W = word.toUpperCase();
  if (W.length < 2 || SET.has(W)) return W;
  const oneEdit = correct(W, 1); // fixes the common single-letter recognizer error
  if (oneEdit) return oneEdit;
  const comp = complete(W, 1)[0];
  if (comp && comp.length - W.length <= 2) return comp;
  return W;
}
