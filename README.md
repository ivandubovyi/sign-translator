# Sign Reader — ASL fingerspelling translator

Turn on your camera, fingerspell in American Sign Language, and it types out the
words in real time. Runs entirely in your browser — the video never leaves your
machine.

## Run it

The camera needs a "secure context," so open it through a local server (not by
double-clicking the file):

```bash
cd ~/Downloads/sign-translator
python3 -m http.server 5178
```

Then open **http://localhost:5178** and click **Start camera**.

## How it works

- **[MediaPipe Hand Landmarker](https://developers.google.com/mediapipe)** tracks
  21 points on your hand, live, in the browser.
- A **rule-based recognizer** (`js/recognizer.js`) maps the hand pose to an ASL
  letter from finger positions and geometry.
- A **stabilizer** (`js/app.js`) waits until you hold a letter steady before
  committing it, so one held pose = one letter. Dropping your hand inserts a
  space between words.
- **Teach mode** records examples of your own hand and matches new poses with
  k-nearest-neighbors, which overrides the rule-based guess when confident. This
  is how you get an accurate full alphabet — and you can teach whole-word signs
  too (e.g. record `HELLO`). Samples are stored in your browser's localStorage.

## Honest scope

This reads **fingerspelling** (the manual alphabet), not full conversational
ASL. Real ASL carries meaning through facial expression, body movement, and
spatial grammar all at once, and translating it is still an open research
problem — not something a single-camera web app solves reliably.

Out of the box it reads the visually distinct letters well (B, I, L, V, W, Y, U,
F, D, O, A, C, S). The fist-family letters (M, N, T, E) look nearly identical to
a camera, and J and Z require motion — use **Teach mode** to pin those down for
your own hand.

## Files

| File                 | Purpose                                            |
| -------------------- | -------------------------------------------------- |
| `index.html`         | Page structure                                     |
| `styles.css`         | Styling                                            |
| `js/landmarks.js`    | Landmark geometry + normalization helpers          |
| `js/recognizer.js`   | Rule-based ASL letter classifier                   |
| `js/app.js`          | Camera, detection loop, stabilizer, teach mode, UI |
