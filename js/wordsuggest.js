// Word engine: turns a fingerspelled letter stream into real words.
//
// Three jobs:
//   - completion: suggest words from the prefix you've spelled so far
//   - correction: snap a misread spelling onto the word you meant
//   - validity:   recognize real words (including derived forms) and leave
//                 them alone
//
// The correction is *confusion-aware*: it knows which letters THIS recognizer
// actually mixes up (the fist family M/N/S/T/E, U/V, K/P, ...) and charges far
// less for those swaps than for arbitrary ones. That lets it fix two hidden-
// thumb misreads in one word while still refusing to turn SIEVE into STEVE.
//
// Everything is offline, from the bundled frequency-ranked vocabulary.

import { WORDS, COMMON } from "./words.js"; // COMMON = size of the common tier

const RANK = new Map();
for (let i = 0; i < WORDS.length; i++) if (!RANK.has(WORDS[i])) RANK.set(WORDS[i], i);
const SET = new Set(WORDS);

// ---------------------------------------------------------------------------
// Personal vocabulary. Words you actually use are the ones worth getting right,
// and in ASL fingerspelling is used above all for names, so a corpus can never
// rank them properly for you: "IVAN" loses to "IRAN" until it knows you. Every
// word you accept is remembered here (this browser only) and outranks the
// corpus, which is how the engine gets better the more you sign.
// ---------------------------------------------------------------------------
const PERSONAL_KEY = "sign-translator-vocab";
let personal = new Map();
try {
  const saved = JSON.parse(localStorage.getItem(PERSONAL_KEY) || "[]");
  for (const [w, n] of saved) personal.set(w, n);
} catch {
  /* no stored vocabulary yet */
}

// Cached most-used-first view, rebuilt only when the vocabulary changes, so the
// per-keystroke completion path never pays for a sort.
let personalSorted = null;

export function learnWord(w) {
  const W = String(w || "").toUpperCase();
  if (!/^[A-Z]{2,}$/.test(W)) return;
  personal.set(W, (personal.get(W) || 0) + 1);
  personalSorted = null;
  try {
    localStorage.setItem(PERSONAL_KEY, JSON.stringify([...personal]));
  } catch {
    /* storage unavailable; keep it in memory for this session */
  }
}
export function personalWords() {
  if (!personalSorted) personalSorted = [...personal.entries()].sort((a, b) => b[1] - a[1]);
  return personalSorted;
}
export function forgetPersonal() {
  personal = new Map();
  personalSorted = null;
  try { localStorage.removeItem(PERSONAL_KEY); } catch { /* nothing to clear */ }
}

// Effective rank: a word you've used sits ahead of the whole corpus, more so
// the more often you've used it.
function rankOf(w) {
  const n = personal.get(w);
  if (n) return -n;
  return RANK.get(w) ?? Infinity;
}

// Correction targets: only reasonably common words, so a misread never snaps
// to something obscure. Indexed by (first letter, length) so a lookup examines
// a few hundred candidates instead of all of them — the first letter is the
// one we can most rely on, which is the same assumption the first-letter
// penalty below encodes.
const TARGETS = WORDS.slice(0, COMMON);
const BY_LEN = new Map(); // length -> words (fallback scan)
const BY_FIRST_LEN = new Map(); // "M|5" -> words
const push = (map, key, w) => {
  let b = map.get(key);
  if (!b) map.set(key, (b = []));
  b.push(w);
};
for (const w of TARGETS) {
  push(BY_LEN, w.length, w);
  push(BY_FIRST_LEN, w[0] + "|" + w.length, w);
}

// Completion index: first two letters -> words, kept in frequency order.
const BY_PREFIX = new Map();
for (const w of WORDS) {
  const k = w.slice(0, 2);
  let b = BY_PREFIX.get(k);
  if (!b) BY_PREFIX.set(k, (b = []));
  b.push(w);
}

// ---------------------------------------------------------------------------
// What this recognizer actually confuses. Each group is a set of ASL letters
// that look alike to a single camera; swapping within a group is cheap.
// ---------------------------------------------------------------------------
const CONFUSION_GROUPS = [
  ["A", "S", "E", "M", "N", "T"], // the fist family (thumb hidden/position)
  ["M", "N"], // near-identical, extra cheap
  ["U", "V", "R"], // two fingers: together / spread / crossed
  ["K", "P"], // same shape, orientation flip
  ["G", "Q"], // same shape, orientation flip
  ["I", "J"], // J is I plus motion
  ["D", "Z"], // Z is D plus motion
  ["C", "O"], // curved open vs closed
  ["H", "U"], // sideways vs upright
  ["D", "X"], // straight vs hooked index
  ["F", "D"], // pinch shapes
];
const SUB = new Map(); // "A|S" -> cost
for (const g of CONFUSION_GROUPS) {
  // Each unordered pair once per group, so a pair listed in *two* groups (the
  // genuinely near-identical ones, like M/N) is what earns the lower cost.
  for (let i = 0; i < g.length; i++) {
    for (let j = i + 1; j < g.length; j++) {
      const a = g[i], b = g[j];
      const k = a < b ? a + "|" + b : b + "|" + a;
      SUB.set(k, SUB.has(k) ? 0.25 : 0.45);
    }
  }
}
const subCost = (a, b) =>
  a === b ? 0 : SUB.get(a < b ? a + "|" + b : b + "|" + a) ?? 1;

// Which letters could stand in for a given one, used to pick the buckets a
// correction is allowed to come from.
const CONFUSABLE = new Map();
for (const key of SUB.keys()) {
  const [a, b] = key.split("|");
  if (!CONFUSABLE.has(a)) CONFUSABLE.set(a, []);
  if (!CONFUSABLE.has(b)) CONFUSABLE.set(b, []);
  CONFUSABLE.get(a).push(b);
  CONFUSABLE.get(b).push(a);
}

// Two dwell artifacts, each cheap because the mechanism is known:
//   - a held sign committing twice produces a TRIPLE letter (HELLLO), so
//     dropping the third of a run is cheap. A plain double (NEED, BOOK) is
//     normal English and must stay expensive to delete.
//   - the repeat-lock (a sign must change before it commits again) tends to
//     swallow genuine double letters, so inserting into a double is cheap.
const REPEAT_EDIT = 0.35;

// Weighted edit distance with early exit once the budget is blown.
function weightedDistance(a, b, budget) {
  const la = a.length, lb = b.length;
  // Every unit of length difference needs at least one insert/delete, and the
  // cheapest of those is REPEAT_EDIT — so that, not the raw budget, is the
  // right bound. (Using the budget here wrongly rejected SUCES -> SUCCESS,
  // which is two cheap double-letter restorations.)
  if (Math.abs(la - lb) * REPEAT_EDIT > budget + 1e-9) return Infinity;
  let prev = new Float64Array(lb + 1);
  let cur = new Float64Array(lb + 1);
  for (let j = 0; j <= lb; j++) prev[j] = j;
  for (let i = 1; i <= la; i++) {
    // Cheap only for the THIRD of a run: that's the double-commit artifact,
    // not a legitimate English double letter.
    const delCost =
      i > 2 && a[i - 1] === a[i - 2] && a[i - 2] === a[i - 3] ? REPEAT_EDIT : 1;
    cur[0] = prev[0] + delCost;
    let best = cur[0];
    for (let j = 1; j <= lb; j++) {
      // Cheap to restore a double the repeat-lock swallowed (HELO -> HELLO).
      const insCost = j > 1 && b[j - 1] === b[j - 2] ? REPEAT_EDIT : 1;
      let v = Math.min(
        prev[j] + delCost,
        cur[j - 1] + insCost,
        prev[j - 1] + subCost(a[i - 1], b[j - 1])
      );
      cur[j] = v;
      if (v < best) best = v;
    }
    if (best > budget) return Infinity;
    const t = prev; prev = cur; cur = t;
  }
  return prev[lb];
}

// How much total error we'll tolerate, scaled by word length. Short words get
// a tight budget (one wrong letter in three is most of the word).
function budgetFor(len) {
  if (len <= 3) return 0.85;
  if (len <= 6) return 1.6;
  return 2.2;
}

// ---------------------------------------------------------------------------
// Validity, including derived forms so complex words aren't "corrected".
// ---------------------------------------------------------------------------
const SUFFIXES = ["S", "ES", "ED", "ING", "LY", "ER", "EST", "MENT", "NESS", "FUL", "LESS"];

// The stem of a derived form must be a *common* word, not merely present in the
// vocabulary. Without this, obscure entries (MEU) would make gibberish like
// MEUER look valid and block the correction that should fix it.
const isCommonStem = (s) => (RANK.get(s) ?? Infinity) < COMMON;

export function isWord(w) {
  const W = w.toUpperCase();
  if (SET.has(W) || personal.has(W)) return true;
  // A common stem plus a regular ending still counts as a real word, which is
  // what lets long derived forms (THOUGHTFULNESS, OPTIMIZING) survive untouched.
  for (const suf of SUFFIXES) {
    if (W.length > suf.length + 2 && W.endsWith(suf)) {
      const stem = W.slice(0, -suf.length);
      if (isCommonStem(stem)) return true;
      if (isCommonStem(stem + "E")) return true; // MAKING -> MAKE
      // RUNNING -> RUN (doubled final consonant)
      if (stem.length > 2 && stem[stem.length - 1] === stem[stem.length - 2] &&
          isCommonStem(stem.slice(0, -1))) return true;
      if (stem.endsWith("I") && isCommonStem(stem.slice(0, -1) + "Y")) return true; // TRIED -> TRY
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Completion
// ---------------------------------------------------------------------------
export function complete(prefix, n = 3) {
  const P = prefix.toUpperCase();
  if (!P) return [];
  // Your own words come first: they're the ones you're most likely spelling.
  const out = personalWords()
    .map(([w]) => w)
    .filter((w) => w.length > P.length && w.startsWith(P))
    .slice(0, n);
  if (out.length >= n) return out;
  if (P.length === 1) {
    for (const w of WORDS) {
      if (w.length > 1 && w[0] === P && !out.includes(w)) {
        out.push(w);
        if (out.length >= n) break;
      }
    }
    return out;
  }
  const bucket = BY_PREFIX.get(P.slice(0, 2));
  if (!bucket) return out;
  for (const w of bucket) {
    if (w.length > P.length && w.startsWith(P) && !out.includes(w)) {
      out.push(w);
      if (out.length >= n) break;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Correction
// ---------------------------------------------------------------------------
// Returns { word, cost, margin } for the best correction target, or null.
// margin is how far the runner-up sits behind the winner; a small margin means
// the fix is a coin-flip and shouldn't be applied automatically.
function search(W, wide = false) {
  const budget = budgetFor(W.length);
  // Widest length gap still affordable, capped: dropping or doubling more than
  // three letters of one fingerspelled word isn't a realistic misread, and the
  // cap keeps the scan off the video loop's frame budget.
  const span = Math.min(3, Math.floor(budget / REPEAT_EDIT));
  let best = null, bestCost = Infinity, bestRank = Infinity, secondCost = Infinity;

  // Candidates start with the same first letter, or one this recognizer could
  // have misread it as. `wide` is the rare fallback that scans everything.
  const firsts = wide ? null : [W[0], ...(CONFUSABLE.get(W[0]) ?? [])];
  const buckets = [];
  for (let len = Math.max(1, W.length - span); len <= W.length + span; len++) {
    if (wide) {
      const b = BY_LEN.get(len);
      if (b) buckets.push(b);
    } else {
      for (const f of firsts) {
        const b = BY_FIRST_LEN.get(f + "|" + len);
        if (b) buckets.push(b);
      }
    }
  }

  // Your own words are always in the running, even if the corpus never had
  // them, so a misread name can be recovered once it's been seen.
  const own = [...personal.keys()].filter((w) => Math.abs(w.length - W.length) <= span);
  if (own.length) buckets.push(own);

  for (const bucket of buckets) {
    for (const cand of bucket) {
      let d = weightedDistance(W, cand, budget);
      if (d === Infinity) continue;
      // The first letter of a fingerspelled word is signed deliberately and is
      // rarely lost, so a candidate that starts differently has to earn it.
      // This is what stops DEBUGGING from collapsing into BUGGING.
      if (W[0] !== cand[0]) d += 0.5 * subCost(W[0], cand[0]);
      if (d > budget) continue;

      const rank = rankOf(cand); // words you've used win ties over the corpus
      const better = d < bestCost - 1e-9 ||
        (Math.abs(d - bestCost) < 1e-9 && rank < bestRank);
      if (better) {
        if (best && Math.abs(d - bestCost) > 1e-9) secondCost = bestCost;
        best = cand; bestCost = d; bestRank = rank;
      } else if (d < secondCost - 1e-9 && Math.abs(d - bestCost) > 1e-9) {
        secondCost = d;
      }
      // A near-perfect match (a single known confusion) can't be meaningfully
      // beaten, and it's accepted on cost alone, so stop looking.
      if (bestCost <= 0.3) return { word: best, cost: bestCost, margin: secondCost - bestCost };
    }
  }
  // Nothing plausible started with a believable letter — fall back to the full
  // scan once, so an unusual first-letter miss can still be caught.
  if (!best && !wide) return search(W, true);
  return best ? { word: best, cost: bestCost, margin: secondCost - bestCost } : null;
}

export function correct(word) {
  const W = word.toUpperCase();
  if (W.length < 2 || isWord(W)) return null;
  const r = search(W);
  return r ? r.word : null;
}

// ---------------------------------------------------------------------------
// Public helpers used by the app
// ---------------------------------------------------------------------------

// Suggestion bar: completions first, then a correction if what's spelled so far
// isn't already a word.
export function candidates(word, n = 3) {
  const W = word.toUpperCase();
  if (!W) return [];
  const list = complete(W, n);
  if (list.length < n && !SET.has(W) && W.length >= 2) {
    const c = correct(W);
    if (c && !list.includes(c)) list.push(c);
  }
  return list.slice(0, n);
}

// Applied when a word is finalized (space / pause). Conservative on purpose:
// a real word is never touched, and an unrecognized spelling is only changed
// when one candidate clearly wins. Otherwise it stays exactly as signed.
export function bestWord(word) {
  const W = word.toUpperCase();
  if (W.length < 2) return W;
  // A word that's actually in the vocabulary, or one you've used before, is
  // sacred and never touched.
  if (SET.has(W) || personal.has(W)) return W;

  const r = search(W);
  // Otherwise it may only be "valid" through the suffix rule (LET + ER), which
  // is soft evidence: a stem-plus-ending guess yields to a near-certain fix
  // (LETER -> LETTER) but still protects real derived words, since nothing that
  // cheap exists near DEPLOYMENT or OPTIMIZING.
  if (isWord(W)) return r && r.cost <= 0.5 ? r.word : W;
  if (r) {
    // Accept only a clear winner. A cheap fix is one explained by this
    // recognizer's known letter confusions (those swaps cost a fraction), so it
    // goes through even when several letters changed. Anything pricier is an
    // arbitrary guess and needs to be both small and decisively ahead of the
    // runner-up, which keeps gibberish from being "corrected" into a word.
    const cheap = r.cost <= 0.9;
    const plausible = r.cost <= 1.15 && W.length >= 5 && r.margin >= 0.4;
    if (cheap || plausible) return r.word;
  }
  // No confident fix: finish an obvious prefix, else leave it alone.
  const comp = complete(W, 1)[0];
  if (comp && comp.length - W.length <= 2) return comp;
  return W;
}
