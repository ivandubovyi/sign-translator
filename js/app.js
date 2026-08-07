import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

import { classifyLetter, poseSignature } from "./recognizer.js";
import { vecDistance, handScale, preprocessKeypoint } from "./landmarks.js";
import { renderGuide, LETTERS, letterFigureSVG } from "./handfigure.js";
import { FACTORY } from "./aslmodel.js";
import { candidates, bestWord, learnWord } from "./wordsuggest.js";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const statusEl = $("status");
const bigLetter = $("bigLetter");
const ring = $("dwellRing");
const confFill = $("confFill");
const recentEl = $("recent");
const textEl = $("text");
const suggestEl = $("suggestions");
const startBtn = $("startBtn");
const debugEl = $("debug");
const teachBadge = $("teachBadge");

let wordAssist = true; // turn fingerspelled letters into real words

const RING_LEN = 2 * Math.PI * ring.r.baseVal.value;
ring.style.strokeDasharray = `${RING_LEN}`;
setDwell(0);

let handLandmarker = null;
let running = false;
let lastVideoTime = -1;
let drawer = null;
let latestVec = null;

// ---------------------------------------------------------------------------
// Text state: committed sentence + the word currently being spelled.
// ---------------------------------------------------------------------------
let sentence = "";
let word = "";
const recent = [];

function renderText() {
  const empty = !sentence && !word;
  textEl.classList.toggle("empty", empty);
  if (!empty) {
    textEl.innerHTML = "";
    if (sentence) textEl.append(document.createTextNode(sentence));
    if (word) {
      const b = document.createElement("span");
      b.className = "word";
      b.textContent = word;
      textEl.append(b);
    }
  } else {
    textEl.textContent = "";
  }
  updateSuggestions();
}
function commitLetter(letter) {
  word += letter;
  recent.unshift(letter);
  if (recent.length > 9) recent.pop();
  renderRecent();
  renderText();
}
function addSpace() {
  if (!word && sentence.endsWith(" ")) return;
  // Finalize the word as a real word (fix a misread letter / finish a prefix),
  // and remember it so your own vocabulary ranks ahead of the corpus next time.
  const finalWord = wordAssist && word ? bestWord(word) : word;
  if (finalWord) learnWord(finalWord);
  sentence += finalWord + " ";
  word = "";
  renderText();
}

// Live suggestion bar: tap a word to accept it. Also how you "type" faster than
// spelling every letter.
function updateSuggestions() {
  if (!suggestEl) return;
  const list = wordAssist && word ? candidates(word, 3) : [];
  suggestEl.classList.toggle("empty", list.length === 0);
  suggestEl.innerHTML = "";
  for (const w of list) {
    const chip = document.createElement("button");
    chip.className = "sug" + (w.toUpperCase() === word.toUpperCase() ? " exact" : "");
    chip.textContent = w;
    chip.addEventListener("click", () => acceptWord(w));
    suggestEl.append(chip);
  }
}
function acceptWord(w) {
  word = w;
  addSpace(); // bestWord(w) returns w unchanged since it's a real word
  lockedLetter = null; // let the next sign commit cleanly
}
function backspace() {
  if (word) word = word.slice(0, -1);
  else sentence = sentence.replace(/\s?\S*\s?$/, "");
  renderText();
}
function clearAll() {
  sentence = "";
  word = "";
  recent.length = 0;
  renderRecent();
  renderText();
}
function renderRecent() {
  recentEl.innerHTML = "";
  if (!recent.length) {
    recentEl.classList.add("empty");
    return;
  }
  recentEl.classList.remove("empty");
  recent.forEach((l, i) => {
    const chip = document.createElement("span");
    chip.className = "chip" + (i === 0 ? " fresh" : "");
    chip.textContent = l;
    recentEl.append(chip);
  });
}

// ---------------------------------------------------------------------------
// Temporal smoothing: blend the last few frames so a flickery guess can't
// commit. Confidence = per-frame confidence × how consistent the window is.
// ---------------------------------------------------------------------------
const VOTE_WINDOW = 6;
const votes = [];
function smooth(raw) {
  votes.push(raw);
  if (votes.length > VOTE_WINDOW) votes.shift();
  const tally = {};
  for (const v of votes) {
    if (!v.letter) continue;
    (tally[v.letter] ||= { n: 0, sum: 0 }).n++;
    tally[v.letter].sum += v.confidence;
  }
  const ranked = Object.entries(tally).sort((a, b) => b[1].n - a[1].n);
  if (!ranked.length) return { letter: null, confidence: 0 };
  const [best, bt] = ranked[0];
  const secondN = ranked[1] ? ranked[1][1].n : 0;
  const agreement = bt.n / votes.length; // how much of the window agrees
  const margin = (bt.n - secondN) / votes.length; // how clear the winner is
  // Blend average per-frame confidence with agreement and a margin factor, so
  // a flickery near-tie can't build enough confidence to commit.
  const confidence = (bt.sum / bt.n) * agreement * (0.6 + 0.4 * margin);
  return { letter: best, confidence };
}

// ---------------------------------------------------------------------------
// Stabilizer: hold a letter steadily past the dwell time to type it, then lock
// until the pose changes so one held sign = one letter. A pause inserts a space.
// ---------------------------------------------------------------------------
const DWELL_MS = 600;
const SPACE_MS = 1300;
const MIN_CONF = 0.45;
let candidate = null;
let candidateSince = 0;
let lockedLetter = null;
let handGoneSince = 0;
let spaceInserted = false;

function updateStabilizer(pred, now, suppressCommit = false) {
  const letter = pred && pred.confidence >= MIN_CONF ? pred.letter : null;
  setConfidence(pred?.confidence || 0);

  if (letter == null) {
    candidate = null;
    setBigLetter(null);
    setDwell(0);
    return;
  }
  setBigLetter(letter);

  if (letter !== candidate) {
    candidate = letter;
    candidateSince = now;
  }
  const held = now - candidateSince;
  const frac = Math.min(1, held / DWELL_MS);
  setDwell(letter === lockedLetter ? 1 : frac);

  // suppressCommit holds the letter mid-air while a J/Z motion may be forming.
  if (!suppressCommit && held >= DWELL_MS && letter !== lockedLetter) {
    commitLetter(letter);
    lockedLetter = letter;
    flashCommitted();
  }
}

// ---------------------------------------------------------------------------
// Motion letters (J, Z). These start from a static shape (I / D) and move, so
// we track the active fingertip and, when a gesture is recognized, type J/Z —
// replacing a just-typed I/D if the motion followed one. A still hand never
// trips this (the speed gate stays low), so plain I and D are unaffected.
// ---------------------------------------------------------------------------
const trail = [];
let lastMotionCommit = 0;
const MOVE_SPEED = 1.7; // hand-widths per second that counts as "moving"

function pushTrail(lm, now) {
  const s = handScale(lm) || 1e-6;
  const w = lm[0];
  trail.push({
    t: now,
    ix: (lm[8].x - w.x) / s, iy: (lm[8].y - w.y) / s, // index tip
    px: (lm[20].x - w.x) / s, py: (lm[20].y - w.y) / s, // pinky tip
  });
  while (trail.length && now - trail[0].t > 750) trail.shift();
}
function tipSpeed(which) {
  if (trail.length < 3) return 0;
  const b = trail[trail.length - 1];
  const a = trail[trail.length - 3];
  const dt = (b.t - a.t) / 1000 || 1e-3;
  const dx = which === "pinky" ? b.px - a.px : b.ix - a.ix;
  const dy = which === "pinky" ? b.py - a.py : b.iy - a.iy;
  return Math.hypot(dx, dy) / dt;
}
function detectMotionLetter(shape) {
  if (trail.length < 6) return null;
  if (shape === "I") {
    // J: the pinky sweeps down and hooks to the side.
    const py = trail.map((p) => p.py);
    const px = trail.map((p) => p.px);
    if (Math.max(...py) - Math.min(...py) > 0.5 && Math.max(...px) - Math.min(...px) > 0.35)
      return "J";
  }
  if (shape === "D") {
    // Z: the index tip zig-zags — count sizable horizontal reversals.
    const xs = trail.map((p) => p.ix);
    let dir = 0, reversals = 0, lastExtreme = xs[0];
    for (let i = 1; i < xs.length; i++) {
      const d = xs[i] - xs[i - 1];
      if (Math.abs(d) < 0.02) continue;
      const nd = Math.sign(d);
      if (dir && nd !== dir && Math.abs(xs[i - 1] - lastExtreme) > 0.25) {
        reversals++;
        lastExtreme = xs[i - 1];
      }
      dir = nd;
    }
    if (reversals >= 2 && Math.max(...xs) - Math.min(...xs) > 0.4) return "Z";
  }
  return null;
}
function commitMotion(letter, now) {
  const base = letter === "J" ? "I" : "D";
  if (lockedLetter === base && word.endsWith(base)) backspace(); // upgrade I→J / D→Z
  commitLetter(letter);
  lockedLetter = letter;
  lastMotionCommit = now;
  flashCommitted();
  trail.length = 0;
}

function noteHandPresent(present, now) {
  if (present) {
    handGoneSince = 0;
    spaceInserted = false;
  } else {
    if (handGoneSince === 0) handGoneSince = now;
    lockedLetter = null;
    candidate = null;
    if (!spaceInserted && now - handGoneSince >= SPACE_MS) {
      addSpace();
      spaceInserted = true;
    }
  }
}

// ---------------------------------------------------------------------------
// Reading-circle visuals.
// ---------------------------------------------------------------------------
function setBigLetter(letter) {
  bigLetter.textContent = letter || "·";
  bigLetter.classList.toggle("idle", !letter);
}
function setDwell(frac) {
  ring.style.strokeDashoffset = `${RING_LEN * (1 - frac)}`;
  ring.classList.toggle("full", frac >= 1);
}
function setConfidence(c) {
  confFill.style.width = `${Math.round(c * 100)}%`;
}
function flashCommitted() {
  bigLetter.classList.remove("pop");
  void bigLetter.offsetWidth;
  bigLetter.classList.add("pop");
}

// ---------------------------------------------------------------------------
// Teach mode (KNN): record your own hand for a label, then match live poses.
// Overrides the rule-based guess when confident; supports whole-word labels.
// ---------------------------------------------------------------------------
const STORE_KEY = "sign-translator-samples-v2"; // v2 = 42-D keypoint features
let samples = loadSamples();
let teaching = null;
let trainerActive = false;

function loadSamples() {
  try {
    return JSON.parse(localStorage.getItem(STORE_KEY)) || [];
  } catch {
    return [];
  }
}
function saveSamples() {
  localStorage.setItem(STORE_KEY, JSON.stringify(samples));
  updateTeachBadge();
}
function updateTeachBadge() {
  const labels = new Set(samples.map((s) => s.label));
  teachBadge.textContent = samples.length
    ? `built-in model + your ${labels.size} fine-tuned sign${labels.size === 1 ? "" : "s"}`
    : "built-in model active";
}

// The bundled factory model + any user-taught samples share one k-NN pool, all
// in the 42-D keypoint feature space. The factory model covers A-I and K-Y;
// J and Z (motion) are handled by the motion tracker, not here.
const FACTORY_POOL = FACTORY.map(([label, vec]) => ({ label, vec }));
const KNN_K = 5;
const KNN_MAX_DIST = 0.85; // ignore matches farther than this
const KNN_SOFT = 0.95; // distance at which match confidence fades to ~0
// (tuned for cross-person distances: a different hand than the training set
// lands ~0.3-0.55 away for a correct match, vs ~0.1 within-set.)

function knnClassify(vec) {
  const pool = samples.length ? FACTORY_POOL.concat(samples) : FACTORY_POOL;
  const near = [];
  for (const s of pool) {
    const d = vecDistance(vec, s.vec);
    if (d < KNN_MAX_DIST) near.push({ label: s.label, d });
  }
  if (!near.length) return null;
  near.sort((a, b) => a.d - b.d);
  const top = near.slice(0, KNN_K);
  // Distance-weighted vote among the k nearest.
  const weight = {};
  for (const s of top) weight[s.label] = (weight[s.label] || 0) + 1 / (s.d + 0.03);
  const ranked = Object.entries(weight).sort((a, b) => b[1] - a[1]);
  const total = ranked.reduce((t, [, w]) => t + w, 0);
  const [label, w] = ranked[0];
  const closeness = Math.max(0, 1 - top[0].d / KNN_SOFT);
  const confidence = Math.min(1, (w / total) * closeness);
  return { letter: label, confidence, d: top[0].d };
}

// ---------------------------------------------------------------------------
// Detection loop.
// ---------------------------------------------------------------------------
function loop() {
  if (!running) return;
  const now = performance.now();

  if (video.currentTime !== lastVideoTime && video.videoWidth > 0) {
    lastVideoTime = video.currentTime;
    const result = handLandmarker.detectForVideo(video, now);
    const has = result.landmarks && result.landmarks.length > 0;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    noteHandPresent(has, now);

    if (has) {
      const lm = result.landmarks[0];
      latestVec = preprocessKeypoint(lm, canvas.width, canvas.height);
      drawHand(lm);

      if (teaching || trainerActive) {
        setBigLetter(null);
        setDwell(0);
      } else {
        pushTrail(lm, now);
        // Hybrid: trust the model when it's a confident match, otherwise fall
        // back to the geometric rules so a poor model match never blocks them.
        const knn = knnClassify(latestVec);
        const raw = knn && knn.confidence >= 0.35 ? knn : classifyLetter(lm);
        const pred = smooth(raw);

        // Motion letters take priority over their static base shape.
        const motion =
          (pred.letter === "I" || pred.letter === "D") && detectMotionLetter(pred.letter);
        if (motion && now - lastMotionCommit > 900) {
          commitMotion(motion, now);
        } else {
          const moving =
            (pred.letter === "I" || pred.letter === "D") &&
            Math.max(tipSpeed("index"), tipSpeed("pinky")) > MOVE_SPEED;
          updateStabilizer(pred, now, moving);
        }
        writeDebug(lm, raw, pred, knn);
      }
    } else if (!teaching && !trainerActive) {
      updateStabilizer(null, now);
      trail.length = 0;
      debugEl.textContent = running ? "no hand in view" : "";
    }
  }
  requestAnimationFrame(loop);
}

function drawHand(lm) {
  drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, {
    color: "rgba(255,255,255,0.85)",
    lineWidth: 3,
  });
  drawer.drawLandmarks(lm, { color: "#e8613c", radius: 3.5, lineWidth: 1 });
}

function writeDebug(lm, raw, pred, knn) {
  if (debugEl.offsetParent === null) return; // hidden — skip the work
  const knnStr = knn ? `model ${knn.letter} d=${knn.d.toFixed(2)}` : "model –";
  debugEl.textContent =
    `${knnStr} · using ${raw.letter || "–"} · reads ${pred.letter || "–"} ` +
    `${Math.round(pred.confidence * 100)}%`;
}

// ---------------------------------------------------------------------------
// Setup / camera.
// ---------------------------------------------------------------------------
async function init() {
  setStatus("Warming up the hand-tracking model…");
  try {
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 1,
    });
    drawer = new DrawingUtils(ctx);
    setStatus("Ready when you are. Turn on your camera to begin.");
    startBtn.disabled = false;
  } catch (err) {
    setStatus(`Couldn't load the model (${err.message}). Check your connection and reload.`, true);
  }
}

async function startCamera() {
  if (running) return stopCamera();
  setStatus("Asking your browser for the camera…");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    running = true;
    lastVideoTime = -1;
    document.body.classList.add("live");
    startBtn.querySelector(".label").textContent = "Stop camera";
    setStatus("You're live. Spell a letter and hold it for a beat.");
    loop();
  } catch (err) {
    const msg =
      err.name === "NotAllowedError"
        ? "Camera blocked. Allow camera access in your browser, then try again."
        : err.name === "NotFoundError"
        ? "No camera found on this device."
        : `Camera error: ${err.message}`;
    setStatus(msg, true);
  }
}

function stopCamera() {
  running = false;
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  document.body.classList.remove("live");
  startBtn.querySelector(".label").textContent = "Start camera";
  setBigLetter(null);
  setDwell(0);
  setConfidence(0);
  debugEl.textContent = "";
  setStatus("Camera off.");
}

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle("error", isError);
}

// ---------------------------------------------------------------------------
// UI wiring.
// ---------------------------------------------------------------------------
startBtn.addEventListener("click", startCamera);
$("spaceBtn").addEventListener("click", addSpace);
$("deleteBtn").addEventListener("click", backspace);
$("clearBtn").addEventListener("click", clearAll);
$("copyBtn").addEventListener("click", async () => {
  const t = (sentence + word).trim();
  if (!t) return;
  try {
    await navigator.clipboard.writeText(t);
    const b = $("copyBtn");
    const prev = b.querySelector(".label").textContent;
    b.querySelector(".label").textContent = "Copied";
    setTimeout(() => (b.querySelector(".label").textContent = prev), 1200);
  } catch {
    setStatus("Couldn't access the clipboard.", true);
  }
});

// Keyboard shortcuts for editing.
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, textarea")) return;
  if (e.code === "Space") {
    e.preventDefault();
    addSpace();
  } else if (e.code === "Backspace") {
    e.preventDefault();
    backspace();
  }
});

// Detection-details toggle.
$("detailsToggle").addEventListener("change", (e) => {
  debugEl.classList.toggle("hidden", !e.target.checked);
});

// Word-assist toggle: on = turn fingerspelled letters into real words.
$("wordToggle").addEventListener("change", (e) => {
  wordAssist = e.target.checked;
  updateSuggestions();
});

// Teach mode.
const teachLabelInput = $("teachLabel");
$("teachStartBtn").addEventListener("click", () => {
  const label = teachLabelInput.value.trim().toUpperCase();
  if (!label) return teachLabelInput.focus();
  if (!running) return setStatus("Turn the camera on first, then record.", true);
  teaching = label;
  $("teachStartBtn").classList.add("hidden");
  $("teachActive").classList.remove("hidden");
  $("teachLabelShown").textContent = label;
  setStatus(`Teaching “${label}”. Hold the sign and tap Capture a few times, from slightly different angles.`);
});
$("captureBtn").addEventListener("click", () => {
  if (!teaching || !latestVec)
    return setStatus("Hold your hand in view, then tap Capture.", true);
  samples.push({ label: teaching, vec: latestVec });
  saveSamples();
  const n = samples.filter((s) => s.label === teaching).length;
  $("captureCount").textContent = `${n} sample${n === 1 ? "" : "s"} of “${teaching}”`;
});
$("teachDoneBtn").addEventListener("click", () => {
  teaching = null;
  teachLabelInput.value = "";
  $("captureCount").textContent = "";
  $("teachStartBtn").classList.remove("hidden");
  $("teachActive").classList.add("hidden");
  setStatus(running ? "Back to reading your signs." : "Camera off.");
});
$("resetSamplesBtn").addEventListener("click", () => {
  if (!samples.length) return;
  if (!confirm("Delete everything you've taught?")) return;
  samples = [];
  saveSamples();
});

// ---------------------------------------------------------------------------
// Guided "train the alphabet" walkthrough: step through every letter, capture
// a burst of samples for each, and let KNN take over — tuned to your own hand,
// which is how the ambiguous letters (E, M, N, T...) become reliable.
// ---------------------------------------------------------------------------
// Fine-tuning covers the 24 static letters. J and Z are motion, so static
// samples would only confuse their base shapes (I and D) — skip them.
const TRAINABLE = LETTERS.filter((s) => s.letter !== "J" && s.letter !== "Z");
let trainIndex = 0;
let capturing = false;

function showTrainLetter() {
  const s = TRAINABLE[trainIndex];
  $("trStep").textContent = trainIndex + 1;
  $("trTotal").textContent = TRAINABLE.length;
  $("trFig").innerHTML = letterFigureSVG(s);
  $("trLetter").textContent = s.letter;
  $("trDesc").textContent = s.desc;
  $("trBar").style.width = `${((trainIndex + 1) / TRAINABLE.length) * 100}%`;
  updateTrainCount();
}
function updateTrainCount() {
  const label = TRAINABLE[trainIndex].letter;
  const n = samples.filter((s) => s.label === label).length;
  $("trCount").textContent = n ? `${n} captured ✓` : "not captured yet";
}
function startTrainer() {
  if (!running) return setStatus("Turn the camera on first, then start training.", true);
  trainerActive = true;
  trainIndex = 0;
  $("trainCta").classList.add("hidden");
  $("manualTeach").classList.add("hidden");
  $("trainer").classList.remove("hidden");
  showTrainLetter();
  setStatus("Training: hold each sign and tap Capture, then move to the next.");
}
function endTrainer() {
  trainerActive = false;
  $("trainer").classList.add("hidden");
  $("trainCta").classList.remove("hidden");
  $("manualTeach").classList.remove("hidden");
  const taught = new Set(samples.map((s) => s.label)).size;
  setStatus(taught ? `Trained ${taught} signs. It'll now match your hand first.` : "Training closed.");
}
$("trainAllBtn").addEventListener("click", startTrainer);
$("trExit").addEventListener("click", endTrainer);
$("trPrev").addEventListener("click", () => {
  trainIndex = (trainIndex - 1 + TRAINABLE.length) % TRAINABLE.length;
  showTrainLetter();
});
$("trSkip").addEventListener("click", nextTrainLetter);
function nextTrainLetter() {
  if (trainIndex >= TRAINABLE.length - 1) return endTrainer();
  trainIndex++;
  showTrainLetter();
}
$("trCapture").addEventListener("click", () => {
  if (capturing) return;
  if (!latestVec) return setStatus("Hold your hand in view, then Capture.", true);
  capturing = true;
  const label = TRAINABLE[trainIndex].letter;
  const btn = $("trCapture");
  btn.classList.add("busy");
  let n = 0;
  const grab = () => {
    if (latestVec) {
      samples.push({ label, vec: latestVec });
      n++;
      updateTrainCount();
    }
  };
  grab();
  const id = setInterval(() => {
    grab();
    if (n >= 6) {
      clearInterval(id);
      saveSamples();
      capturing = false;
      btn.classList.remove("busy");
      setTimeout(() => trainerActive && nextTrainLetter(), 350); // auto-advance
    }
  }, 70);
});

renderRecent();
renderText();
updateTeachBadge();
renderGuide(document.getElementById("alphaGrid"));
init();
