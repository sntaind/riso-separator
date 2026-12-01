// Riso Color Separator — optical density ink unmixing & plate master studio.
// Models artwork as transparent inks overprinted on white paper, solves per-pixel
// ink strengths with registration-safe single-ink snapping, and builds print-ready
// greyscale PDF plates named after RISO inks.

// 24 colours of the popurri.kr "24 Risograph Colors" chart (#01 – #24)
const INKS = [
  ["Light Lime", 235, 254, 64],
  ["Yellow", 254, 255, 11],
  ["Sunflower", 252, 182, 32],
  ["Bisque", 252, 214, 183],
  ["Bubble Gum", 249, 131, 198],
  ["Fluo Pink", 250, 50, 207],
  ["Fluo Orange", 249, 94, 94],
  ["Bright Red", 251, 18, 38],
  ["Orange", 251, 92, 9],
  ["Metallic Gold", 155, 135, 106],
  ["Brown", 51, 20, 10],
  ["Violet", 90, 66, 212],
  ["Federal Blue", 13, 5, 93],
  ["Green", 26, 119, 67],
  ["Kelly Green", 58, 159, 60],
  ["Fluo Green", 130, 251, 143],
  ["Mint", 56, 195, 223],
  ["Sea Foam", 75, 188, 165],
  ["Teal", 13, 30, 108],
  ["Cornflower", 64, 129, 248],
  ["Aqua Blue", 55, 168, 250],
  ["Blue", 19, 51, 227],
  ["Light Grey", 125, 137, 152],
  ["Black", 18, 8, 15],
].map(([name, r, g, b], index) => ({
  index,
  code: String(index + 1).padStart(2, "0"),
  name,
  rgb: [r, g, b],
}));

const INK_ORIGINAL = -1; // detected colour as-is
const INK_NONE = -2; // do not print
const INK_CUSTOM = -3; // user-picked custom colour
const INK_MATCH_DE = 12;

const SAMPLE_MAX = 520;
const MAX_CHANNELS = 12;
const PAPER_DE = 8;

/* ---------- State ---------- */

const srcImg = document.getElementById("digimg");
const fileButton = document.getElementById("fileButton");
const dlButton = document.getElementById("dlBtn");
const dlButtonComp = document.getElementById("dlBtn-comp");
const dlAllPagesBtn = document.getElementById("dlAllPagesBtn");
const channelList = document.getElementById("channelList");
const countInput = document.getElementById("channelCount");
const exportStatus = document.getElementById("exportStatus");

let imageName = "image";
let imageReady = false;
let currentObjectUrl = null;
let srcSurface = srcImg; // HTMLImageElement for images, HTMLCanvasElement for PDFs

const srcWidth = () => (srcSurface === srcImg ? srcImg.naturalWidth : srcSurface.width) || 1;
const srcHeight = () => (srcSurface === srcImg ? srcImg.naturalHeight : srcSurface.height) || 1;

function setStageLoading(title, sub = "") {
  const el = document.getElementById("stageLoading");
  if (!el) return;
  if (!title) {
    el.classList.add("hidden");
    return;
  }
  document.getElementById("stageLoadingTitle").textContent = title;
  document.getElementById("stageLoadingSub").textContent = sub;
  el.classList.remove("hidden");
}

// Analysis sample raster + colour histogram + paper adjacency mask
let sample = null;

// channels[0] is paper; channels[1..] are inks
let channels = [];
let noiseFloor = 1;
let snapDE = 8; // single-ink registration snap threshold (0 = off, 8 = standard, 13 = strong)
let maxInksPerPixel = 0; // 0 = unlimited, 1 or 2 = cap inks per pixel
let requestedCount = 5;
let lut = null;

// Stage view state
let viewMode = "composite"; // "composite" | "compare" | "grid" | "plate" | "3d"
let selectedPlateIndex = 0;
let plateTinted = false; // false = greyscale master (black=100%), true = RISO ink colour
let compareSplit = 0.5;
let spacePeekingOriginal = false;
let zoomFactor = 1;
let paletteAutoFitTone = false;

/* ---------- Browser Canvas Area Detection (Safari 16MP safe) ---------- */

let cachedMaxCanvasPixels = 0;
function getMaxCanvasPixels() {
  if (cachedMaxCanvasPixels) return cachedMaxCanvasPixels;
  try {
    const test = document.createElement("canvas");
    test.width = 5000;
    test.height = 4000; // 20 MP > WebKit's 16,777,216 limit
    const ctx = test.getContext("2d");
    let ok = false;
    if (ctx) {
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, 1, 1);
      ok = ctx.getImageData(0, 0, 1, 1).data[3] === 255;
    }
    test.width = 1;
    test.height = 1;
    cachedMaxCanvasPixels = ok ? 24_000_000 : 16_000_000;
  } catch {
    cachedMaxCanvasPixels = 16_000_000;
  }
  return cachedMaxCanvasPixels;
}

/* ---------- Colour Maths ---------- */

const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
const TO_SRGB = new Uint8Array(4097);
for (let i = 0; i <= 4096; i++) {
  const c = i / 4096;
  TO_SRGB[i] = Math.round(
    255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055)
  );
}
const linToByte = (v) => TO_SRGB[Math.max(0, Math.min(4096, Math.round(v * 4096)))];

function linToLab(R, G, B) {
  let x = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047;
  let y = R * 0.2126 + G * 0.7152 + B * 0.0722;
  let z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  x = f(x);
  y = f(y);
  z = f(z);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}
const rgbToLab = (r, g, b) => linToLab(LIN[r], LIN[g], LIN[b]);

function dist2(a, b) {
  const dl = a[0] - b[0],
    da = a[1] - b[1],
    db = a[2] - b[2];
  return dl * dl + da * da + db * db;
}

const WHITE_LAB = [100, 0, 0];
const INK_LABS = INKS.map((ink) => rgbToLab(...ink.rgb));
const rgbCss = (rgb) => `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
const rgbHex = (rgb) =>
  "#" + rgb.map((v) => Math.max(0, Math.min(255, v | 0)).toString(16).padStart(2, "0")).join("");

function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
  return m ? [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)] : [0, 0, 0];
}

function defaultInkFor(ch) {
  if (ch.paper) return INK_NONE;
  let best = 0,
    bestD = Infinity;
  INK_LABS.forEach((l, i) => {
    const d = dist2(l, ch.lab);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  });
  return bestD <= INK_MATCH_DE * INK_MATCH_DE ? best : INK_ORIGINAL;
}

function inkRgb(ch) {
  if (ch.ink === INK_ORIGINAL) return ch.rgb;
  if (ch.ink === INK_CUSTOM) return ch.customRgb || ch.rgb;
  if (ch.ink >= 0 && INKS[ch.ink]) return INKS[ch.ink].rgb;
  return null;
}

function makeChannel(lin, extra = {}) {
  const l = lin.map((v) => Math.max(1e-4, Math.min(1, v)));
  const rgb = l.map(linToByte);
  const lab = linToLab(l[0], l[1], l[2]);
  const ch = {
    rgb,
    lin: l,
    lab,
    paper: dist2(lab, WHITE_LAB) < PAPER_DE * PAPER_DE,
    opacity: 1,
    visible: true,
    solid: false,
    coverage: 0,
    customRgb: rgb.slice(),
    ...extra,
  };
  if (ch.ink === undefined) ch.ink = defaultInkFor(ch);
  return ch;
}

const paperChannel = () => makeChannel([1, 1, 1], { paper: true, ink: INK_NONE });

/* ---------- Optical Density Ink Unmixing Model ---------- */

const DMIN = 1e-3;
const LAMBDA = 0.004;

function inkBasis(chs) {
  return chs.map((ch) => {
    const D = ch.lin.map((v) => -Math.log(Math.max(DMIN, v)));
    const Y = 0.2126 * ch.lin[0] + 0.7152 * ch.lin[1] + 0.0722 * ch.lin[2];
    return { D, DD: D[0] * D[0] + D[1] * D[1] + D[2] * D[2], Y };
  });
}

const CHART_INK_BASIS = inkBasis(
  INKS.map((ink) => ({ lin: ink.rgb.map((v) => Math.max(1e-4, LIN[v])) }))
);

function unmix(R, G, B, basis, s) {
  const d0 = -Math.log(Math.max(DMIN, R)),
    d1 = -Math.log(Math.max(DMIN, G)),
    d2 = -Math.log(Math.max(DMIN, B));
  let r0 = d0,
    r1 = d1,
    r2 = d2;
  const K = basis.length;
  for (let k = 0; k < K; k++) s[k] = 0;
  if (d0 + d1 + d2 < 0.035) return s;
  for (let sweep = 0; sweep < 400; sweep++) {
    let change = 0;
    for (let k = 0; k < K; k++) {
      const b = basis[k];
      if (b.DD < 1e-6) continue;
      const old = s[k];
      let v = (r0 * b.D[0] + r1 * b.D[1] + r2 * b.D[2] + old * b.DD - LAMBDA) / b.DD;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      if (v !== old) {
        const dv = v - old;
        r0 -= dv * b.D[0];
        r1 -= dv * b.D[1];
        r2 -= dv * b.D[2];
        s[k] = v;
        change = Math.max(change, Math.abs(dv));
      }
    }
    if (change < 1e-5) break;
  }
  return s;
}

function coverage(s, b) {
  if (s <= 0) return 0;
  if (b.Y > 0.995) return s;
  return (1 - Math.pow(b.Y, s)) / (1 - b.Y);
}

function unmixError(lin, basis, s) {
  let e0 = 0,
    e1 = 0,
    e2 = 0;
  for (let k = 0; k < basis.length; k++) {
    e0 += s[k] * basis[k].D[0];
    e1 += s[k] * basis[k].D[1];
    e2 += s[k] * basis[k].D[2];
  }
  return dist2(
    linToLab(lin[0], lin[1], lin[2]),
    linToLab(Math.exp(-e0), Math.exp(-e1), Math.exp(-e2))
  );
}

// Compute optimal plate opacity (0.05..1) if printing detected colour `ch` using RISO `rgb`
function optimalToneOpacityForRgb(ch, targetRgb) {
  if (!targetRgb) return 1;
  const tLin = targetRgb.map((v) => Math.max(1e-4, LIN[v]));
  const b = inkBasis([{ lin: tLin }])[0];
  if (b.DD < 1e-6) return 1;
  const D = ch.lin.map((v) => -Math.log(Math.max(DMIN, v)));
  const s = Math.max(0.05, Math.min(1, (D[0] * b.D[0] + D[1] * b.D[1] + D[2] * b.D[2]) / b.DD));
  return Math.max(0.05, Math.min(1, coverage(s, b)));
}

/* ---------- Automatic Ink Analysis ---------- */

function buildSample() {
  const sw = srcWidth(),
    sh = srcHeight();
  const sc = Math.min(1, SAMPLE_MAX / Math.max(sw, sh));
  const w = Math.max(1, Math.round(sw * sc));
  const h = Math.max(1, Math.round(sh * sc));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(srcSurface, 0, 0, w, h);
  const rgb = ctx.getImageData(0, 0, w, h).data;

  const counts = new Map();
  const pixKey = new Int32Array(w * h);
  for (let p = 0, i = 0; p < w * h; p++, i += 4) {
    const key = ((rgb[i] >> 2) << 12) | ((rgb[i + 1] >> 2) << 6) | (rgb[i + 2] >> 2);
    pixKey[p] = key;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const n = counts.size;
  const weight = new Float32Array(n);
  const lin = new Float32Array(n * 3);
  const keyToIdx = new Map();
  let j = 0;
  for (const [key, cnt] of counts) {
    keyToIdx.set(key, j);
    weight[j] = cnt;
    lin[j * 3] = LIN[((key >> 12) << 2) + 2];
    lin[j * 3 + 1] = LIN[(((key >> 6) & 63) << 2) + 2];
    lin[j * 3 + 2] = LIN[((key & 63) << 2) + 2];
    j++;
  }
  const pixIdx = new Int32Array(w * h);
  const isPaperPix = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) {
    const idx = keyToIdx.get(pixKey[p]);
    pixIdx[p] = idx;
    const lab = linToLab(lin[idx * 3], lin[idx * 3 + 1], lin[idx * 3 + 2]);
    if (dist2(lab, WHITE_LAB) < PAPER_DE * PAPER_DE) isPaperPix[p] = 1;
  }
  sample = { w, h, rgb, weight, lin, n, total: w * h, pixIdx, isPaperPix };
}

const histLin = (j) => [sample.lin[j * 3], sample.lin[j * 3 + 1], sample.lin[j * 3 + 2]];

function unmixHistogram(inks) {
  const basis = inkBasis(inks);
  const K = inks.length;
  const S = new Float32Array(sample.n * K);
  const s = new Float32Array(K);
  for (let j = 0; j < sample.n; j++) {
    unmix(sample.lin[j * 3], sample.lin[j * 3 + 1], sample.lin[j * 3 + 2], basis, s);
    S.set(s, j * K);
  }
  return { S, basis, K };
}

// Next ink to add: the colour region that carries the most unexplained error *mass*
// (pixel area × ΔE), not the single most extreme colour. Overprints are always darker
// than the inks that make them, so "most extreme colour" picks an overprint (e.g. brown
// key over green) as an ink and the real flat key colour — often 10 %+ of the page —
// never gets a turn. Mass is pooled on a coarse Lab grid so a flat ink's antialiased
// edges and grain count toward the same peak.
const SEED_CELL = 5; // ΔE per Lab grid cell
const SEED_MIN_DE = 4;
function worstExplained(inks) {
  const { S, basis, K } = unmixHistogram(inks);
  const n = sample.n;
  const de = new Float32Array(n);
  const cell = new Int32Array(n);
  const mass = new Map();
  const cellKey = (L, a, b) => (L + 64) * 1048576 + (a + 256) * 1024 + (b + 256);
  for (let j = 0; j < n; j++) {
    const lin = histLin(j);
    const e = Math.sqrt(unmixError(lin, basis, S.subarray(j * K, j * K + K)));
    de[j] = e;
    if (e < SEED_MIN_DE) {
      cell[j] = -1;
      continue;
    }
    const lab = linToLab(lin[0], lin[1], lin[2]);
    const key = cellKey(
      Math.floor(lab[0] / SEED_CELL),
      Math.floor(lab[1] / SEED_CELL),
      Math.floor(lab[2] / SEED_CELL)
    );
    cell[j] = key;
    mass.set(key, (mass.get(key) || 0) + sample.weight[j] * e);
  }
  if (!mass.size) return null;

  // Score each occupied cell with its 3×3×3 neighbourhood.
  let bestKey = -1,
    bestScore = 0;
  for (const key of mass.keys()) {
    let sum = 0;
    for (let dL = -1; dL <= 1; dL++)
      for (let da = -1; da <= 1; da++)
        for (let db = -1; db <= 1; db++) {
          sum += mass.get(key + dL * 1048576 + da * 1024 + db) || 0;
        }
    if (sum > bestScore) {
      bestScore = sum;
      bestKey = key;
    }
  }
  // Ignore specks: the region must cover at least 0.05 % of the image at full error.
  if (bestScore < sample.total * 0.0005 * 6) return null;

  // Seed = the most populated colour in that neighbourhood (the flat ink itself,
  // not the average with its edges).
  const near = new Set();
  for (let dL = -1; dL <= 1; dL++)
    for (let da = -1; da <= 1; da++)
      for (let db = -1; db <= 1; db++) near.add(bestKey + dL * 1048576 + da * 1024 + db);
  let best = -1,
    bestW = 0,
    sumW = 0,
    sumDe = 0;
  for (let j = 0; j < n; j++) {
    if (cell[j] < 0 || !near.has(cell[j])) continue;
    const wt = sample.weight[j];
    sumW += wt;
    sumDe += wt * de[j];
    if (wt > bestW) {
      bestW = wt;
      best = j;
    }
  }
  return best < 0 ? null : { lin: histLin(best), de: sumDe / sumW };
}

function refineInks(inks, iterations) {
  for (let it = 0; it < iterations; it++) {
    const { S, K, basis } = unmixHistogram(inks);
    const acc = inks.map(() => [0, 0, 0, 0]);
    for (let j = 0; j < sample.n; j++) {
      const row = S.subarray(j * K, j * K + K);
      let top = -1,
        others = 0;
      for (let k = 0; k < K; k++) {
        if (row[k] >= 0.9 && top < 0) top = k;
        else others = Math.max(others, row[k]);
      }
      if (top < 0 || others > 0.12) continue;
      // A darker overprint clips to s = 1 on one ink; it is not that ink's colour.
      if (unmixError(histLin(j), basis, row) > 36) continue;
      const a = acc[top],
        wt = sample.weight[j];
      a[0] += sample.lin[j * 3] * wt;
      a[1] += sample.lin[j * 3 + 1] * wt;
      a[2] += sample.lin[j * 3 + 2] * wt;
      a[3] += wt;
    }
    let moved = 0;
    inks.forEach((ch, k) => {
      const a = acc[k];
      if (a[3] < 1) return;
      const next = makeChannel([a[0] / a[3], a[1] / a[3], a[2] / a[3]], { ink: ch.ink });
      moved = Math.max(moved, dist2(next.lab, ch.lab));
      Object.assign(ch, { rgb: next.rgb, lin: next.lin, lab: next.lab });
    });
    if (moved < 0.25) break;
  }
}

function inkCoverage(inks) {
  const { S, basis, K } = unmixHistogram(inks);
  const cov = new Array(K).fill(0);
  for (let j = 0; j < sample.n; j++) {
    for (let k = 0; k < K; k++) {
      cov[k] += coverage(S[j * K + k], basis[k]) * sample.weight[j];
    }
  }
  return cov.map((c) => c / sample.total);
}

// Count pixels where ink `idx` prints alone right next to bare white paper.
// Real dedicated plates (text, outlines, spot shapes) sit directly on white paper;
// accidental overprint intersections only sit between two other inks.
function soloPaperBorderCount(inks, idx) {
  if (!sample || !sample.pixIdx) return 0;
  const { S, K } = unmixHistogram(inks);
  const soloHist = new Uint8Array(sample.n);
  for (let j = 0; j < sample.n; j++) {
    const row = S.subarray(j * K, j * K + K);
    if (row[idx] < 0.45) continue;
    let oth = 0;
    for (let k = 0; k < K; k++) if (k !== idx && row[k] > oth) oth = row[k];
    if (oth <= 0.12) soloHist[j] = 1;
  }
  const { w, h, pixIdx, isPaperPix } = sample;
  let border = 0;
  for (let y = 1; y < h - 1; y++) {
    const rowOff = y * w;
    for (let x = 1; x < w - 1; x++) {
      const p = rowOff + x;
      if (!soloHist[pixIdx[p]]) continue;
      if (
        isPaperPix[p - 1] ||
        isPaperPix[p + 1] ||
        isPaperPix[p - w] ||
        isPaperPix[p + w] ||
        isPaperPix[p - w - 1] ||
        isPaperPix[p - w + 1] ||
        isPaperPix[p + w - 1] ||
        isPaperPix[p + w + 1]
      ) {
        border++;
      }
    }
  }
  return border;
}

function redundantInk(inks) {
  for (let i = inks.length - 1; i >= 0; i--) {
    const others = inks.filter((_, j) => j !== i);
    if (!others.length) continue;
    // 1. Direct near-duplicate of a single existing ink (ΔE < 7)
    if (others.some((o) => dist2(o.lab, inks[i].lab) < 49)) return i;

    const basis = inkBasis(others);
    const s = unmix(
      inks[i].lin[0],
      inks[i].lin[1],
      inks[i].lin[2],
      basis,
      new Float32Array(others.length)
    );
    if (unmixError(inks[i].lin, basis, s) >= 36) continue;

    // 2. Never replace a dedicated neutral/key ink with a 3-drum overprint soup
    let active = 0,
      sumS = 0;
    for (let k = 0; k < s.length; k++) {
      if (s[k] > 0.12) active++;
      sumS += s[k];
    }
    if (active >= 3 || sumS > 1.75) continue;

    // 3. Keep standalone spot inks that print isolated next to bare paper
    if (soloPaperBorderCount(inks, i) > Math.max(12, sample.total * 0.0015)) continue;

    return i;
  }
  return -1;
}

function analyze(k) {
  k = Math.max(2, Math.min(MAX_CHANNELS, k | 0));
  const inks = [];
  while (inks.length < k - 1) {
    const w = worstExplained(inks);
    if (!w || w.de < 6) break;
    const ch = makeChannel(w.lin);
    if (ch.paper) break;
    inks.push(ch);
    refineInks(inks, 8);
    const r = redundantInk(inks);
    if (r >= 0) {
      inks.splice(r, 1);
      refineInks(inks, 8);
      if (r === inks.length) break;
    }
  }
  refineInks(inks, 20);

  const kept = inks;
  for (let pass = 0; pass < 8; pass++) {
    const r = redundantInk(kept);
    if (r >= 0) {
      kept.splice(r, 1);
      refineInks(kept, 10);
      continue;
    }
    const cov = inkCoverage(kept);
    const tiny = cov.findIndex((c) => c <= 0.0005);
    if (tiny >= 0 && kept.length > 1) {
      kept.splice(tiny, 1);
      refineInks(kept, 10);
      continue;
    }
    break;
  }

  const cov2 = inkCoverage(kept);
  kept.forEach((ch, i) => {
    ch.coverage = cov2[i];
    ch.ink = defaultInkFor(ch);
  });
  kept.sort((a, b) => b.coverage - a.coverage);
  channels = [paperChannel(), ...kept];
  lut = null;
}

/* ---------- Channel Editing ---------- */

const inkChannels = () => channels.filter((c) => !c.paper);

function addAutoChannel() {
  if (!sample || channels.length >= MAX_CHANNELS) return;
  const inks = inkChannels();
  const w = worstExplained(inks);
  if (!w) return;
  const ch = makeChannel(w.lin);
  if (ch.paper) return;
  const keep = inks.map((c) => ({ ink: c.ink, opacity: c.opacity, solid: c.solid, customRgb: c.customRgb }));
  inks.push(ch);
  refineInks(inks, 10);
  inks.forEach((c, i) => {
    if (i < keep.length) {
      c.ink = keep[i].ink;
      c.opacity = keep[i].opacity;
      c.solid = keep[i].solid;
      c.customRgb = keep[i].customRgb;
    } else {
      c.ink = defaultInkFor(c);
    }
  });
  channels = [channels[0], ...inks];
  lut = null;
  afterChannelsChanged();
}

function addChannelFromColor(rgb) {
  if (channels.length >= MAX_CHANNELS) return;
  const ch = makeChannel([LIN[rgb[0]], LIN[rgb[1]], LIN[rgb[2]]]);
  if (ch.paper) return;
  channels.push(ch);
  lut = null;
  afterChannelsChanged();
}

function removeChannel(i) {
  if (channels[i].paper || inkChannels().length <= 1) return;
  channels.splice(i, 1);
  lut = null;
  afterChannelsChanged();
}

function afterChannelsChanged(userEdit = true) {
  if (userEdit) requestedCount = channels.length;
  countInput.value = requestedCount;
  renderChannelList();
  schedulePreview();
}

/* ---------- Channel List & 24-Ink Palette UI ---------- */

function inkLabel(ch) {
  if (ch.ink === INK_ORIGINAL) return `감지색 ${rgbHex(ch.rgb)}`;
  if (ch.ink === INK_CUSTOM) return `지정색 ${rgbHex(ch.customRgb || ch.rgb)}`;
  if (ch.ink === INK_NONE) return "인쇄 안 함";
  return `#${INKS[ch.ink].code} ${INKS[ch.ink].name}`;
}

function nearestSolidInk(ch) {
  let best = 0,
    bestD = Infinity;
  INK_LABS.forEach((l, i) => {
    const d = dist2(l, ch.lab);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  });
  return { index: best, de: Math.sqrt(bestD) };
}

function nearestTintInk(ch) {
  const D = ch.lin.map((v) => -Math.log(Math.max(DMIN, v)));
  let best = 0,
    bestDe = Infinity,
    bestPct = 100;
  INKS.forEach((_, i) => {
    const b = CHART_INK_BASIS[i];
    const s = Math.max(0.08, Math.min(1, (D[0] * b.D[0] + D[1] * b.D[1] + D[2] * b.D[2]) / b.DD));
    const recLab = linToLab(Math.exp(-s * b.D[0]), Math.exp(-s * b.D[1]), Math.exp(-s * b.D[2]));
    const de = Math.sqrt(dist2(ch.lab, recLab));
    if (de < bestDe) {
      bestDe = de;
      best = i;
      bestPct = Math.round(coverage(s, b) * 100);
    }
  });
  return { index: best, de: bestDe, pct: bestPct };
}

function paintChip(chip, ch) {
  const rgb = inkRgb(ch);
  const dot = chip.querySelector(".chip-dot");
  dot.style.background = rgb ? rgbCss(rgb) : "";
  dot.classList.toggle("none", !rgb);
  chip.querySelector(".chip-name").textContent = inkLabel(ch);
}

function renderChannelList() {
  channelList.innerHTML = "";
  if (!channels.length) {
    channelList.innerHTML = `<div class="channel-placeholder">파일을 열면 감지된 잉크 판이 여기에 표시됩니다.</div>`;
    return;
  }

  let n = 0;
  channels.forEach((ch, i) => {
    const row = document.createElement("div");
    if (ch.paper) {
      row.className = "channel-row paper-row";
      row.innerHTML = `
        <div class="paper-left">
          <span class="swatch" style="background:#fff" title="종이 바탕"></span>
          <div class="channel-meta">
            <p class="channel-name">종이 바탕</p>
          </div>
        </div>
        <p class="channel-cov" data-ch-cov="${i}">여백 ${(ch.coverage * 100).toFixed(1)}%</p>
      `;
      channelList.appendChild(row);
      return;
    }

    const inkIdx = n++;
    const label = `잉크 ${inkIdx + 1}`;
    row.className = "channel-row";
    row.dataset.inkIndex = String(inkIdx);

    const assignedRgb = inkRgb(ch);
    const suggestedOp = assignedRgb ? Math.round(optimalToneOpacityForRgb(ch, assignedRgb) * 100) : 100;
    const showToneFit = ch.ink >= 0 && suggestedOp < 92 && Math.abs(Math.round(ch.opacity * 100) - suggestedOp) >= 4;

    row.innerHTML = `
      <div class="channel-top">
        <label class="vis" title="합본 미리보기에서 보이기/숨기기">
          <input type="checkbox" ${ch.visible ? "checked" : ""} />
          <span class="swatch" style="background:${rgbCss(ch.rgb)}" title="감지된 원본 색 ${rgbHex(ch.rgb)}"></span>
        </label>
        <div class="channel-meta">
          <p class="channel-name">${label}</p>
          <p class="channel-cov" data-ch-cov="${i}">${(ch.coverage * 100).toFixed(1)}%</p>
        </div>
        <button class="ink-chip" type="button" title="리소 24색 차트에서 잉크 고르기">
          <span class="chip-dot"></span>
          <span class="chip-name"></span>
          <span class="chip-caret">▾</span>
        </button>
        <div class="row-actions">
          <button class="row-icon-btn inspect-btn" type="button" title="이 판의 인쇄 마스터 크게 보기">
            <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7">
              <rect x="3" y="4" width="14" height="12" rx="2" />
              <circle cx="10" cy="10" r="2.5" />
            </svg>
          </button>
          <button class="row-icon-btn remove" type="button" title="이 채널 삭제" ${inkChannels().length <= 1 ? "disabled" : ""}>×</button>
        </div>
      </div>
      <div class="channel-bottom">
        <div class="tone-toggle" role="group" aria-label="판 농도 방식">
          <button type="button" data-solid="0" class="${ch.solid ? "" : "on"}" title="픽셀별 농도를 회색조(망점)로 유지">농도</button>
          <button type="button" data-solid="1" class="${ch.solid ? "on" : ""}" title="잉크가 찍히는 영역을 모두 100% 솔리드로 출력">100%</button>
        </div>
        <div class="opacity-wrap">
          <input class="studio-range opacity" type="range" min="5" max="100" value="${Math.round(ch.opacity * 100)}" title="판 전체 농도 비율" />
          <span class="op-val">${Math.round(ch.opacity * 100)}%</span>
        </div>
        <button type="button" class="fit-tone-btn ${showToneFit ? "" : "hidden"}" title="선택한 리소 잉크가 원본 밝기(${rgbHex(ch.rgb)})와 비슷하게 보이도록 농도를 ${suggestedOp}%로 맞춥니다">
          톤 맞춤 ${suggestedOp}%
        </button>
      </div>
    `;
    channelList.appendChild(row);

    const chip = row.querySelector(".ink-chip");
    paintChip(chip, ch);
    chip.addEventListener("click", () =>
      openPalette(ch, label, (pickedInk, customColor) => {
        ch.ink = pickedInk;
        if (pickedInk === INK_CUSTOM && customColor) ch.customRgb = customColor;
        if (paletteAutoFitTone && pickedInk >= 0) {
          ch.opacity = optimalToneOpacityForRgb(ch, INKS[pickedInk].rgb);
        }
        renderChannelList();
        schedulePreview();
      })
    );

    row.querySelector(".vis input").addEventListener("change", (e) => {
      ch.visible = e.target.checked;
      schedulePreview();
    });

    row.querySelector(".inspect-btn").addEventListener("click", () => {
      inspectChannelPlate(ch);
    });

    row.querySelector(".remove").addEventListener("click", () => removeChannel(i));

    row.querySelectorAll(".tone-toggle button").forEach((b) =>
      b.addEventListener("click", () => {
        ch.solid = b.dataset.solid === "1";
        row.querySelectorAll(".tone-toggle button").forEach((x) => x.classList.toggle("on", x === b));
        schedulePreview();
      })
    );

    const opSlider = row.querySelector(".opacity");
    const opVal = row.querySelector(".op-val");
    const fitBtn = row.querySelector(".fit-tone-btn");
    opSlider.addEventListener("input", () => {
      ch.opacity = parseInt(opSlider.value, 10) / 100;
      opVal.textContent = `${opSlider.value}%`;
      schedulePreview();
    });
    fitBtn.addEventListener("click", () => {
      const rgb = inkRgb(ch);
      if (!rgb) return;
      ch.opacity = optimalToneOpacityForRgb(ch, rgb);
      renderChannelList();
      schedulePreview();
    });
  });

  document.getElementById("addChannelBtn").disabled = !imageReady || channels.length >= MAX_CHANNELS;
  document.getElementById("allToneBtn").disabled = !imageReady;
  document.getElementById("allSolidBtn").disabled = !imageReady;
}

/* ---------- 24 Risograph Chart Modal ---------- */

const palette = document.getElementById("inkPalette");

function closePalette() {
  palette.classList.add("hidden");
  palette.innerHTML = "";
}

function openPalette(ch, label, onPick) {
  const solidNear = nearestSolidInk(ch);
  const tintNear = nearestTintInk(ch);

  const tile = (ink, i) => {
    const de = Math.sqrt(dist2(INK_LABS[i], ch.lab));
    const optPct = Math.round(optimalToneOpacityForRgb(ch, ink.rgb) * 100);
    let badge = "";
    if (i === solidNear.index) {
      badge = `<span class="tile-badge">원색 최근접</span>`;
    } else if (i === tintNear.index && tintNear.de < solidNear.de - 2) {
      badge = `<span class="tile-badge tint">추천 · 농도 ${tintNear.pct}%</span>`;
    }
    return `
      <button type="button" class="ink-tile${ch.ink === i ? " current" : ""}" data-ink="${i}">
        <span class="tile-swatch" style="background:${rgbCss(ink.rgb)}">
          <span class="tile-num">#${ink.code}</span>
        </span>
        ${badge}
        <span class="tile-name">${ink.name}</span>
        <span class="tile-sub">${rgbHex(ink.rgb)} · ΔE ${de.toFixed(1)}${optPct < 94 ? ` · 톤 ${optPct}%` : ""}</span>
      </button>`;
  };

  palette.innerHTML = `
    <div class="palette-panel" role="dialog" aria-modal="true" aria-label="${label} 잉크 고르기">
      <div class="palette-head">
        <span class="palette-detected" style="background:${rgbCss(ch.rgb)}"></span>
        <div class="palette-title-wrap">
          <h3>${label} — 리소 24색 차트에서 잉크 선택</h3>
          <p>감지된 색 ${rgbHex(ch.rgb)} · 같은 잉크로 지정한 채널들은 내보낼 때 한 판으로 합쳐집니다.</p>
        </div>
        <label class="palette-auto-tone" title="어두운 원색 잉크를 고를 때 원본의 밝기에 맞춰 판 농도(%)를 자동으로 조절합니다">
          <input type="checkbox" id="paletteAutoFit" ${paletteAutoFitTone ? "checked" : ""} />
          <span>원본 밝기에 농도 자동 맞춤</span>
        </label>
        <button type="button" class="palette-close" title="닫기">×</button>
      </div>
      <div class="palette-grid">
        ${INKS.map((ink, i) => tile(ink, i)).join("")}
      </div>
      <div class="palette-extra">
        <button type="button" class="ink-tile${ch.ink === INK_ORIGINAL ? " current" : ""}" data-ink="${INK_ORIGINAL}">
          <span class="tile-swatch" style="background:${rgbCss(ch.rgb)}"></span>
          <span class="tile-name">감지된 색 그대로</span>
          <span class="tile-sub">${rgbHex(ch.rgb)} 이름으로 분판 출력</span>
        </button>
        <div class="custom-color-box${ch.ink === INK_CUSTOM ? " current" : ""}">
          <input type="color" id="customInkPicker" value="${rgbHex(ch.customRgb || ch.rgb)}" aria-label="사용자 지정 잉크 색" />
          <div class="custom-color-copy">
            <strong>직접 잉크 색 지정</strong>
            <span>차트 외 별색 드럼 사용 시 선택</span>
          </div>
          <button type="button" class="ghost-btn" id="applyCustomInkBtn">적용</button>
        </div>
        <button type="button" class="ink-tile${ch.ink === INK_NONE ? " current" : ""}" data-ink="${INK_NONE}">
          <span class="tile-swatch none"></span>
          <span class="tile-name">인쇄 안 함 (판 제외)</span>
          <span class="tile-sub">미리보기와 PDF 출력에서 뺍니다</span>
        </button>
      </div>
    </div>`;

  palette.classList.remove("hidden");

  const autoFitInput = palette.querySelector("#paletteAutoFit");
  autoFitInput.addEventListener("change", () => {
    paletteAutoFitTone = autoFitInput.checked;
  });

  palette.querySelectorAll(".ink-tile[data-ink]").forEach((b) =>
    b.addEventListener("click", () => {
      onPick(parseInt(b.dataset.ink, 10));
      closePalette();
    })
  );

  const customPicker = palette.querySelector("#customInkPicker");
  const applyCustom = () => {
    onPick(INK_CUSTOM, hexToRgb(customPicker.value));
    closePalette();
  };
  palette.querySelector("#applyCustomInkBtn").addEventListener("click", applyCustom);
  customPicker.addEventListener("change", applyCustom);
  palette.querySelector(".palette-close").addEventListener("click", closePalette);
}

palette.addEventListener("click", (e) => {
  if (e.target === palette) closePalette();
});

/* ---------- Full-Raster Separation Engine ---------- */

function coverageLookup(inks) {
  const K = inks.length;
  if (
    !lut ||
    lut.K !== K ||
    lut.snapDE !== snapDE ||
    lut.maxInks !== maxInksPerPixel
  ) {
    lut = {
      K,
      snapDE,
      maxInks: maxInksPerPixel,
      done: new Uint8Array(1 << 18),
      t: new Uint8Array((1 << 18) * K),
    };
  }
  const basis = inkBasis(inks);
  const s = new Float32Array(K);

  return (r, g, b) => {
    const key = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
    const o = key * K;
    if (!lut.done[key]) {
      const R = LIN[r >= 252 ? 255 : (r & 252) + 2],
        G = LIN[g >= 252 ? 255 : (g & 252) + 2],
        B = LIN[b >= 252 ? 255 : (b & 252) + 2];
      unmix(R, G, B, basis, s);

      // Single-ink registration snap: keep text/linework on one drum when a single ink fits closely
      if (snapDE > 0 || maxInksPerPixel === 1) {
        const d0 = -Math.log(Math.max(DMIN, R)),
          d1 = -Math.log(Math.max(DMIN, G)),
          d2 = -Math.log(Math.max(DMIN, B));
        if (d0 + d1 + d2 >= 0.02) {
          const targetLab = linToLab(R, G, B);
          let bestK = -1,
            bestS = 0,
            bestErr = Infinity;
          for (let k = 0; k < K; k++) {
            const bk = basis[k];
            if (bk.DD < 1e-6) continue;
            const sk = Math.max(
              0,
              Math.min(1, (d0 * bk.D[0] + d1 * bk.D[1] + d2 * bk.D[2]) / bk.DD)
            );
            const err = dist2(
              targetLab,
              linToLab(Math.exp(-sk * bk.D[0]), Math.exp(-sk * bk.D[1]), Math.exp(-sk * bk.D[2]))
            );
            if (err < bestErr) {
              bestErr = err;
              bestK = k;
              bestS = sk;
            }
          }
          const singleDe = Math.sqrt(bestErr);
          const multiDe = Math.sqrt(unmixError([R, G, B], basis, s));
          if (
            maxInksPerPixel === 1 ||
            (bestK >= 0 && singleDe <= snapDE && singleDe - multiDe <= snapDE * 0.85)
          ) {
            s.fill(0);
            if (bestK >= 0) s[bestK] = bestS;
          }
        }
      }

      // Optional per-pixel ink count limit (e.g., max 2 drums per pixel)
      if (maxInksPerPixel > 1 && maxInksPerPixel < K) {
        let activeCount = 0;
        for (let k = 0; k < K; k++) if (s[k] > 0) activeCount++;
        if (activeCount > maxInksPerPixel) {
          const order = Array.from({ length: K }, (_, k) => k).sort((a, b) => s[b] - s[a]);
          const topIdx = order.slice(0, maxInksPerPixel).filter((k) => s[k] > 0);
          const subBasis = topIdx.map((k) => basis[k]);
          const subS = unmix(R, G, B, subBasis, new Float32Array(topIdx.length));
          s.fill(0);
          topIdx.forEach((k, idx) => {
            s[k] = subS[idx];
          });
        }
      }

      for (let k = 0; k < K; k++) {
        lut.t[o + k] = Math.round(255 * coverage(s[k], basis[k]));
      }
      lut.done[key] = 1;
    }
    return o;
  };
}

function separate(w, h) {
  const maxPx = getMaxCanvasPixels();
  if (w * h > maxPx) {
    const sc = Math.sqrt(maxPx / (w * h));
    w = Math.max(1, Math.floor(w * sc));
    h = Math.max(1, Math.floor(h * sc));
  }
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(srcSurface, 0, 0, w, h);
  const srcData = ctx.getImageData(0, 0, w, h).data;
  const inks = inkChannels();
  const K = inks.length;
  const look = coverageLookup(inks);
  const n = w * h;
  const t = new Uint8Array(n * K);
  const floor = Math.round((noiseFloor / 100) * 255);
  const solid = inks.map((ch) => !!ch.solid);
  for (let p = 0, i = 0; p < n; p++, i += 4) {
    const o = look(srcData[i], srcData[i + 1], srcData[i + 2]);
    for (let k = 0; k < K; k++) {
      let v = lut.t[o + k];
      if (v < floor) v = 0;
      else if (solid[k]) v = v >= 128 ? 255 : 0;
      t[p * K + k] = v;
    }
  }
  return { t, K, inks, w, h, srcCanvas: c, srcData };
}

function compositeCanvas(sep) {
  const { w, h, K, inks, t } = sep;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  const ink = inks.map((ch) => {
    const rgb = ch.visible ? inkRgb(ch) : null;
    return rgb ? [1 - LIN[rgb[0]], 1 - LIN[rgb[1]], 1 - LIN[rgb[2]], ch.opacity / 255] : null;
  });
  for (let p = 0, i = 0; p < w * h; p++, i += 4) {
    let R = 1,
      G = 1,
      B = 1;
    for (let k = 0; k < K; k++) {
      const v = t[p * K + k];
      const q = ink[k];
      if (!v || !q) continue;
      const a = v * q[3];
      R *= 1 - a * q[0];
      G *= 1 - a * q[1];
      B *= 1 - a * q[2];
    }
    d[i] = linToByte(R);
    d[i + 1] = linToByte(G);
    d[i + 2] = linToByte(B);
    d[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function layerCanvas(sep, k, rgb) {
  const { w, h, K, t } = sep;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  const op = sep.inks[k].opacity;
  for (let p = 0, i = 0; p < w * h; p++, i += 4) {
    const v = t[p * K + k];
    if (v) {
      d[i] = rgb[0];
      d[i + 1] = rgb[1];
      d[i + 2] = rgb[2];
      d[i + 3] = Math.round(v * op);
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function inkDisplayName(ch) {
  if (ch.ink === INK_ORIGINAL) return rgbHex(ch.rgb);
  if (ch.ink === INK_CUSTOM) return rgbHex(ch.customRgb || ch.rgb);
  return INKS[ch.ink].name;
}

// Build print plates: channels assigned to the same RISO ink merge onto one drum.
// `gray[p]` follows print master convention: 0 = 100% solid ink (black), 255 = paper (white).
function buildPlates(sep, includeHidden = true) {
  const groups = new Map();
  sep.inks.forEach((ch, k) => {
    if (ch.ink === INK_NONE) return;
    if (!includeHidden && !ch.visible) return;
    const name = inkDisplayName(ch);
    if (!groups.has(name)) {
      groups.set(name, { name, rgb: inkRgb(ch), ks: [], solidOnly: true });
    }
    const g = groups.get(name);
    g.ks.push(k);
    if (!ch.solid) g.solidOnly = false;
  });

  const n = sep.w * sep.h,
    K = sep.K;
  const plates = [];
  for (const g of groups.values()) {
    const gray = new Uint8Array(n);
    let inkSum = 0;
    for (let p = 0; p < n; p++) {
      let keep = 1;
      for (const k of g.ks) {
        keep *= 1 - (sep.t[p * K + k] / 255) * sep.inks[k].opacity;
      }
      const gv = Math.round(255 * keep);
      gray[p] = gv;
      inkSum += 255 - gv;
    }
    plates.push({
      name: g.name,
      rgb: g.rgb,
      ks: g.ks,
      solidOnly: g.solidOnly,
      gray,
      coverage: inkSum / (255 * n),
    });
  }
  return plates;
}

function plateToCanvas(plate, w, h, tinted = false) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  const rgb = plate.rgb || [0, 0, 0];
  const n = w * h;
  if (!tinted) {
    for (let p = 0, i = 0; p < n; p++, i += 4) {
      const g = plate.gray[p];
      d[i] = g;
      d[i + 1] = g;
      d[i + 2] = g;
      d[i + 3] = 255;
    }
  } else {
    const cR = 1 - LIN[rgb[0]],
      cG = 1 - LIN[rgb[1]],
      cB = 1 - LIN[rgb[2]];
    for (let p = 0, i = 0; p < n; p++, i += 4) {
      const cov = (255 - plate.gray[p]) / 255;
      d[i] = linToByte(1 - cov * cR);
      d[i + 1] = linToByte(1 - cov * cG);
      d[i + 2] = linToByte(1 - cov * cB);
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function computeMeanDeltaE(srcData, compCanvas, step = 4) {
  const w = compCanvas.width,
    h = compCanvas.height;
  const compData = compCanvas.getContext("2d").getImageData(0, 0, w, h).data;
  let sum = 0,
    cnt = 0;
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const i = (y * w + x) * 4;
      sum += Math.sqrt(
        dist2(
          rgbToLab(srcData[i], srcData[i + 1], srcData[i + 2]),
          rgbToLab(compData[i], compData[i + 1], compData[i + 2])
        )
      );
      cnt++;
    }
  }
  return cnt ? sum / cnt : 0;
}

/* ---------- Stage Preview Rendering ---------- */

let rafToken = 0;
function schedulePreview() {
  if (rafToken) cancelAnimationFrame(rafToken);
  rafToken = requestAnimationFrame(() => {
    rafToken = 0;
    renderPreview();
  });
}

function previewSize() {
  const vp = document.getElementById("stageViewport");
  const padW = Math.max(240, vp.clientWidth - 68);
  const padH = Math.max(240, vp.clientHeight - 68);
  const sw = srcWidth(),
    sh = srcHeight();
  const fitScale = Math.min(padW / sw, padH / sh);
  const s = fitScale * zoomFactor;
  const cssW = Math.max(1, Math.round(sw * s));
  const cssH = Math.max(1, Math.round(sh * s));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  // Compute separation at capped preview raster for snappy live interaction
  const maxPrevDim = 1500;
  const rs = Math.min(1, maxPrevDim / Math.max(cssW * dpr, cssH * dpr));
  return {
    cssW,
    cssH,
    w: Math.max(1, Math.round(cssW * dpr * rs)),
    h: Math.max(1, Math.round(cssH * dpr * rs)),
  };
}

function inspectChannelPlate(ch) {
  if (!imageReady || ch.ink === INK_NONE) return;
  const targetName = inkDisplayName(ch);
  const sep = separate(64, 64);
  const plates = buildPlates(sep);
  const idx = plates.findIndex((p) => p.name === targetName);
  if (idx >= 0) {
    selectedPlateIndex = idx;
    setViewMode("plate");
  }
}

function setViewMode(mode) {
  viewMode = mode;
  document.querySelectorAll("#viewTabs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === mode);
  });
  document.getElementById("card").classList.toggle("perspective", mode === "3d");
  renderPreview();
}

function renderPreview() {
  if (!imageReady || !channels.length) return;

  document.getElementById("stageEmpty").classList.add("hidden");
  document.getElementById("stageContent").classList.remove("hidden");

  const { cssW, cssH, w, h } = previewSize();
  const sep = separate(w, h);
  const plates = buildPlates(sep);

  if (selectedPlateIndex >= plates.length) {
    selectedPlateIndex = Math.max(0, plates.length - 1);
  }

  // Update per-channel coverage readouts
  const n = w * h;
  const cov = new Array(sep.K).fill(0);
  let bare = 0;
  for (let p = 0; p < n; p++) {
    let any = false;
    for (let k = 0; k < sep.K; k++) {
      const v = sep.t[p * sep.K + k];
      cov[k] += v;
      if (v) any = true;
    }
    if (!any) bare++;
  }
  sep.inks.forEach((ch, k) => {
    ch.coverage = cov[k] / 255 / n;
  });
  channels[0].coverage = bare / n;

  channelList.querySelectorAll("[data-ch-cov]").forEach((el) => {
    const idx = parseInt(el.dataset.chCov, 10);
    const ch = channels[idx];
    if (!ch) return;
    el.textContent = ch.paper
      ? `여백 ${(ch.coverage * 100).toFixed(1)}%`
      : `${(ch.coverage * 100).toFixed(1)}%`;
  });

  // Highlight active plate row in sidebar when in single-plate view
  const activePlate = plates[selectedPlateIndex] || null;
  channelList.querySelectorAll(".channel-row[data-ink-index]").forEach((row) => {
    const k = parseInt(row.dataset.inkIndex, 10);
    const on = viewMode === "plate" && activePlate && activePlate.ks.includes(k);
    row.classList.toggle("inspecting", !!on);
    const btn = row.querySelector(".inspect-btn");
    if (btn) btn.classList.toggle("active", !!on);
  });

  // Plate count badge on primary export button
  const badge = document.getElementById("plateCountBadge");
  badge.textContent = `${plates.length}판`;
  badge.classList.toggle("hidden", plates.length === 0);

  // Plate sub-toolbar visibility
  const plateSubbar = document.getElementById("plateSubbar");
  const platePills = document.getElementById("platePills");
  const showPlateSub = viewMode === "grid" || viewMode === "plate";
  plateSubbar.classList.toggle("hidden", !showPlateSub);
  platePills.classList.toggle("hidden", viewMode !== "plate");

  if (viewMode === "plate") {
    platePills.innerHTML = plates
      .map(
        (p, idx) => `
        <button type="button" class="plate-pill${idx === selectedPlateIndex ? " active" : ""}" data-pidx="${idx}">
          <span class="plate-pill-dot" style="background:${rgbCss(p.rgb)}"></span>
          <span>판 ${idx + 1}: ${p.name}</span>
        </button>`
      )
      .join("");
    platePills.querySelectorAll(".plate-pill").forEach((b) =>
      b.addEventListener("click", () => {
        selectedPlateIndex = parseInt(b.dataset.pidx, 10);
        renderPreview();
      })
    );
  }

  // Quality badge (mean ΔE against source)
  const comp = compositeCanvas(sep);
  const meanDe = computeMeanDeltaE(sep.srcData, comp, 4);
  const qBadge = document.getElementById("qualityBadge");
  qBadge.textContent = `색차 ΔE ${meanDe.toFixed(1)} · 인쇄 ${plates.length}판`;
  qBadge.classList.remove("hidden");

  const cardEl = document.getElementById("card");
  const layer0 = document.getElementById("layer0");
  const platesGrid = document.getElementById("platesGrid");

  if (viewMode === "grid") {
    cardEl.classList.add("hidden");
    platesGrid.classList.remove("hidden");
    platesGrid.innerHTML = "";
    plates.forEach((plate, idx) => {
      const pc = plateToCanvas(plate, w, h, plateTinted);
      const card = document.createElement("div");
      card.className = "plate-card";
      card.innerHTML = `
        <div class="plate-card-head">
          <span class="plate-card-dot" style="background:${rgbCss(plate.rgb)}"></span>
          <div class="plate-card-title">
            <strong>판 ${idx + 1} · ${plate.name}</strong>
            <span>덮임률 ${(plate.coverage * 100).toFixed(1)}% · ${plate.solidOnly ? "100% 솔리드" : "망점 농도"}</span>
          </div>
          <button type="button" class="plate-card-btn solo-btn">크게 보기</button>
          <button type="button" class="plate-card-btn dl-single-btn" title="이 판만 원본 해상도 PDF로 내보내기">PDF</button>
        </div>
        <div class="plate-card-body" title="클릭하여 크게 보기">
          <img alt="${plate.name} 판 미리보기" src="${pc.toDataURL()}" />
        </div>
      `;
      card.querySelector(".solo-btn").addEventListener("click", () => {
        selectedPlateIndex = idx;
        setViewMode("plate");
      });
      card.querySelector(".plate-card-body").addEventListener("click", () => {
        selectedPlateIndex = idx;
        setViewMode("plate");
      });
      card.querySelector(".dl-single-btn").addEventListener("click", () => {
        downloadSinglePlate(plate.name);
      });
      platesGrid.appendChild(card);
    });
  } else {
    platesGrid.classList.add("hidden");
    cardEl.classList.remove("hidden");

    layer0.innerHTML = "";
    layer0.classList.add("border", "white");
    layer0.style.width = cssW + 20 + "px";
    layer0.style.height = cssH + 20 + "px";

    const place = (canvas, cls) => {
      const img = document.createElement("img");
      img.src = canvas.toDataURL();
      img.style.width = cssW + "px";
      img.style.height = cssH + "px";
      const div = document.createElement("div");
      div.className = cls;
      div.appendChild(img);
      layer0.appendChild(div);
      return div;
    };

    if (viewMode === "composite") {
      place(spacePeekingOriginal ? sep.srcCanvas : comp, "image flat");
      if (spacePeekingOriginal) {
        const tag = document.createElement("span");
        tag.className = "compare-tag left";
        tag.textContent = "원본 (Space 누르는 중)";
        layer0.appendChild(tag);
      }
    } else if (viewMode === "compare") {
      place(comp, "image flat");
      const origWrap = place(sep.srcCanvas, "image flat compare-overlay");
      const divider = document.createElement("div");
      divider.className = "compare-divider";
      divider.innerHTML = `<span class="compare-handle">◀ 원본 · 합본 ▶</span>`;
      const leftTag = document.createElement("span");
      leftTag.className = "compare-tag left";
      leftTag.textContent = "원본";
      const rightTag = document.createElement("span");
      rightTag.className = "compare-tag right";
      rightTag.textContent = "리소 합본";
      layer0.appendChild(leftTag);
      layer0.appendChild(rightTag);
      layer0.appendChild(divider);

      const applySplit = (ratio) => {
        compareSplit = Math.max(0.02, Math.min(0.98, ratio));
        const pct = (compareSplit * 100).toFixed(2);
        origWrap.style.clipPath = `inset(0 ${(100 - compareSplit * 100).toFixed(2)}% 0 0)`;
        divider.style.left = `${pct}%`;
      };
      applySplit(compareSplit);

      const onMove = (clientX) => {
        const rect = layer0.getBoundingClientRect();
        applySplit((clientX - rect.left - 10) / cssW);
      };
      layer0.onpointerdown = (ev) => {
        layer0.setPointerCapture(ev.pointerId);
        onMove(ev.clientX);
        layer0.onpointermove = (mv) => onMove(mv.clientX);
        layer0.onpointerup = () => {
          layer0.onpointermove = null;
        };
      };
    } else if (viewMode === "plate") {
      layer0.onpointerdown = null;
      if (activePlate) {
        place(plateToCanvas(activePlate, w, h, plateTinted), "image flat");
      }
    } else if (viewMode === "3d") {
      layer0.onpointerdown = null;
      let z = 0;
      sep.inks.forEach((ch, k) => {
        const rgb = inkRgb(ch);
        if (!rgb || !ch.visible) return;
        const div = place(layerCanvas(sep, k, rgb), "image stack blending");
        div.style.transform = `translateZ(${(z += 40)}px)`;
      });
    }
  }

  // Enable controls once ready
  dlButton.disabled = plates.length === 0;
  dlButtonComp.disabled = false;
  document.querySelectorAll("#viewTabs button").forEach((b) => {
    b.disabled = false;
  });
  document.getElementById("zoomInBtn").disabled = false;
  document.getElementById("zoomOutBtn").disabled = false;
  document.getElementById("zoomResetBtn").disabled = false;
  if (pdfDoc && pdfDoc.numPages > 1) {
    dlAllPagesBtn.classList.remove("hidden");
    dlAllPagesBtn.disabled = false;
  } else {
    dlAllPagesBtn.classList.add("hidden");
  }
}

/* ---------- PDF Export (Original Print Dimensions) ---------- */

let pageSizePt = null;
function exportPageSize(w, h) {
  return pageSizePt || [(w * 72) / 300, (h * 72) / 300];
}

function setExportProgress(msg) {
  if (!msg) {
    exportStatus.classList.add("hidden");
    exportStatus.textContent = "";
  } else {
    exportStatus.textContent = msg;
    exportStatus.classList.remove("hidden");
  }
}

async function nextPaint() {
  return new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
}

async function deflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function imagePdf(pixels, w, h, colorSpace, pageW, pageH) {
  const enc = new TextEncoder();
  const data = await deflate(pixels);
  const content = enc.encode(`q ${pageW.toFixed(3)} 0 0 ${pageH.toFixed(3)} 0 0 cm /Im0 Do Q`);
  const parts = [];
  const offsets = [];
  let length = 0;
  const push = (x) => {
    const b = typeof x === "string" ? enc.encode(x) : x;
    parts.push(b);
    length += b.length;
  };
  const obj = (n, head, stream) => {
    offsets[n] = length;
    push(`${n} 0 obj\n${head}\n`);
    if (stream) {
      push("stream\n");
      push(stream);
      push("\nendstream\n");
    }
    push("endobj\n");
  };
  push("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
  obj(1, "<< /Type /Catalog /Pages 2 0 R >>");
  obj(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
  obj(
    3,
    `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pageW.toFixed(3)} ${pageH.toFixed(
      3
    )}] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>`
  );
  obj(4, `<< /Length ${content.length} >>`, content);
  obj(
    5,
    `<< /Type /XObject /Subtype /Image /Width ${w} /Height ${h} /ColorSpace /${colorSpace} /BitsPerComponent 8 /Filter /FlateDecode /Length ${data.length} >>`,
    data
  );
  const xref = length;
  let table = `xref\n0 6\n0000000000 65535 f \n`;
  for (let n = 1; n <= 5; n++) table += String(offsets[n]).padStart(10, "0") + " 00000 n \n";
  push(table + `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(parts, { type: "application/pdf" });
}

function saveBlob(blob, filename) {
  return new Promise((resolve) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
      resolve();
    }, 350);
  });
}

const safeName = (s) => s.replace(/[\\/:*?"<>|]+/g, "-").trim();

function fullSizeSeparation() {
  return separate(srcWidth(), srcHeight());
}

async function downloadSinglePlate(plateName) {
  try {
    setExportProgress(`원본 해상도 분판 계산 중 (${plateName})…`);
    await nextPaint();
    const sep = fullSizeSeparation();
    const plate = buildPlates(sep).find((p) => p.name === plateName);
    if (!plate) return;
    const [pw, ph] = exportPageSize(srcWidth(), srcHeight());
    const pdf = await imagePdf(plate.gray, sep.w, sep.h, "DeviceGray", pw, ph);
    await saveBlob(pdf, safeName(`${imageName}_${plate.name}`) + ".pdf");
  } finally {
    setExportProgress("");
  }
}

async function downloadFiles() {
  try {
    dlButton.disabled = true;
    setExportProgress("원본 해상도에서 분판을 계산하는 중…");
    await nextPaint();
    const sep = fullSizeSeparation();
    const plates = buildPlates(sep);
    const [pw, ph] = exportPageSize(srcWidth(), srcHeight());
    for (let i = 0; i < plates.length; i++) {
      const plate = plates[i];
      setExportProgress(`PDF 내보내는 중 (${i + 1}/${plates.length}): ${plate.name}`);
      await nextPaint();
      const pdf = await imagePdf(plate.gray, sep.w, sep.h, "DeviceGray", pw, ph);
      await saveBlob(pdf, safeName(`${imageName}_${plate.name}`) + ".pdf");
    }
  } finally {
    setExportProgress("");
    dlButton.disabled = false;
  }
}

async function downloadComposite() {
  try {
    dlButtonComp.disabled = true;
    setExportProgress("합본 PDF 생성 중…");
    await nextPaint();
    const sep = fullSizeSeparation();
    const data = compositeCanvas(sep).getContext("2d").getImageData(0, 0, sep.w, sep.h).data;
    const rgb = new Uint8Array(sep.w * sep.h * 3);
    for (let p = 0, i = 0, j = 0; p < sep.w * sep.h; p++, i += 4, j += 3) {
      rgb[j] = data[i];
      rgb[j + 1] = data[i + 1];
      rgb[j + 2] = data[i + 2];
    }
    const [pw, ph] = exportPageSize(srcWidth(), srcHeight());
    const pdf = await imagePdf(rgb, sep.w, sep.h, "DeviceRGB", pw, ph);
    await saveBlob(pdf, safeName(`${imageName}_합본`) + ".pdf");
  } finally {
    setExportProgress("");
    dlButtonComp.disabled = false;
  }
}

async function downloadAllPdfPages() {
  if (!pdfDoc) return;
  const origPage = pdfPageSel.value;
  try {
    dlAllPagesBtn.disabled = true;
    dlButton.disabled = true;
    for (let pNo = 1; pNo <= pdfDoc.numPages; pNo++) {
      pdfPageSel.value = String(pNo);
      setExportProgress(`쪽 렌더링 중 (${pNo}/${pdfDoc.numPages})…`);
      await renderPdfPage();
      const sep = fullSizeSeparation();
      const plates = buildPlates(sep);
      const [pw, ph] = exportPageSize(srcWidth(), srcHeight());
      for (let i = 0; i < plates.length; i++) {
        const plate = plates[i];
        setExportProgress(
          `${pNo}/${pdfDoc.numPages}쪽 내보내는 중 (${i + 1}/${plates.length}): ${plate.name}`
        );
        await nextPaint();
        const pdf = await imagePdf(plate.gray, sep.w, sep.h, "DeviceGray", pw, ph);
        await saveBlob(pdf, safeName(`${imageName}_${plate.name}`) + ".pdf");
      }
    }
  } finally {
    pdfPageSel.value = origPage;
    await renderPdfPage();
    setExportProgress("");
    dlAllPagesBtn.disabled = false;
    dlButton.disabled = false;
  }
}

/* ---------- PDF & Image Input ---------- */

const pdfBar = document.getElementById("pdfBar");
const pdfPageSel = document.getElementById("pdfPage");
const pdfDpiSel = document.getElementById("pdfDpi");
const pdfStatus = document.getElementById("pdfStatus");
const pdfPrevBtn = document.getElementById("pdfPrevBtn");
const pdfNextBtn = document.getElementById("pdfNextBtn");

let pdfDoc = null;
let pdfBaseName = "image";
let pdfRenderToken = 0;
let pendingImgResolve = null;

function ensurePdfJs() {
  if (window.pdfjsLib) return Promise.resolve(window.pdfjsLib);
  return new Promise((resolve) => {
    window.addEventListener("pdfjs-ready", () => resolve(window.pdfjsLib), { once: true });
  });
}

function isPdf(file) {
  return file.type === "application/pdf" || /\.pdf$/i.test(file.name);
}

function updatePdfNavButtons() {
  if (!pdfDoc) return;
  const cur = parseInt(pdfPageSel.value, 10) || 1;
  pdfPrevBtn.disabled = cur <= 1;
  pdfNextBtn.disabled = cur >= pdfDoc.numPages;
}

async function openPdf(data, baseName, sizeMb = "") {
  pdfBar.classList.remove("hidden");
  pdfStatus.textContent = "PDF 분석 중…";
  setStageLoading("PDF 문서를 분석하는 중…", sizeMb ? `${baseName}.pdf (${sizeMb} MB)` : `${baseName}.pdf`);
  await nextPaint();
  const pdfjs = await ensurePdfJs();
  if (pdfDoc) {
    try {
      await pdfDoc.destroy();
    } catch (_) {}
  }
  pdfDoc = await pdfjs.getDocument({ data }).promise;
  pdfBaseName = baseName;
  pdfPageSel.innerHTML = "";
  for (let i = 1; i <= pdfDoc.numPages; i++) {
    pdfPageSel.insertAdjacentHTML("beforeend", `<option value="${i}">${i} / ${pdfDoc.numPages}</option>`);
  }
  updatePdfNavButtons();
  await renderPdfPage();
}

async function activateSource() {
  document.getElementById("sourceEmpty").classList.add("hidden");
  srcImg.classList.remove("hidden");
  document.getElementById("cardl").classList.add("has-image");
  document.getElementById("eyedropperTip").classList.remove("hidden");

  setStageLoading("리소 잉크 채널 분석 중…", `${srcWidth()}×${srcHeight()}px 이미지에서 잉크 추출 중`);
  await nextPaint();

  buildSample();
  imageReady = true;
  document.getElementById("analyzeBtn").disabled = false;
  analyze(requestedCount);
  requestedCount = channels.length;
  countInput.value = requestedCount;
  renderChannelList();
  renderPreview();
  setStageLoading("");
}

async function renderPdfPage() {
  if (!pdfDoc) return;
  const token = ++pdfRenderToken;
  updatePdfNavButtons();
  try {
    const pageNo = parseInt(pdfPageSel.value, 10) || 1;
    const page = await pdfDoc.getPage(pageNo);
    const base = page.getViewport({ scale: 1 });
    let scale = parseInt(pdfDpiSel.value, 10) / 72;
    const maxPx = getMaxCanvasPixels();
    const cap = Math.sqrt(maxPx / (base.width * base.height));
    if (scale > cap) scale = cap;
    const vp = page.getViewport({ scale });
    pageSizePt = [base.width, base.height];

    const w = Math.max(1, Math.round(vp.width));
    const h = Math.max(1, Math.round(vp.height));
    const effDpi = Math.round(scale * 72);
    pdfStatus.textContent = `렌더링 중 (${effDpi} dpi)…`;
    setStageLoading("PDF 페이지 렌더링 중…", `${w}×${h}px · ${effDpi} dpi (대용량 이미지는 수 초 소요)`);
    await nextPaint();

    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, c.width, c.height);
    await page.render({ canvasContext: ctx, viewport: vp, background: "#ffffff" }).promise;
    if (token !== pdfRenderToken) return;

    imageName = pdfDoc.numPages > 1 ? `${pdfBaseName}_p${pageNo}` : pdfBaseName;
    pdfStatus.textContent = `${c.width}×${c.height}px · ${effDpi} dpi`;

    // Keep full-res canvas directly in memory (avoids multi-second 60MB PNG encode/decode!)
    srcSurface = c;
    const tScale = Math.min(1, 440 / Math.max(c.width, c.height));
    const thumb = document.createElement("canvas");
    thumb.width = Math.max(1, Math.round(c.width * tScale));
    thumb.height = Math.max(1, Math.round(c.height * tScale));
    thumb.getContext("2d").drawImage(c, 0, 0, thumb.width, thumb.height);
    srcImg.dataset.thumbOnly = "1";
    srcImg.src = thumb.toDataURL("image/jpeg", 0.88);

    await activateSource();
  } catch (err) {
    console.error(err);
    setStageLoading("");
    pdfStatus.textContent = "렌더링 오류: " + err.message;
  }
}

function setSourceUrl(url) {
  if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
  currentObjectUrl = url;
  srcImg.dataset.thumbOnly = "";
  srcImg.src = url;
}

async function loadInputFile(file) {
  if (!file) return;
  const base = file.name ? file.name.replace(/\.[^.]+$/, "") || "image" : "image";
  const mb = (file.size / (1024 * 1024)).toFixed(1);
  if (isPdf(file)) {
    try {
      pdfBar.classList.remove("hidden");
      pdfStatus.textContent = `파일 읽는 중 (${mb} MB)…`;
      setStageLoading("PDF 파일을 읽는 중…", `${file.name} (${mb} MB)`);
      await nextPaint();
      const bytes = new Uint8Array(await file.arrayBuffer());
      await openPdf(bytes, base, mb);
    } catch (err) {
      console.error(err);
      setStageLoading("");
      pdfStatus.textContent = "PDF 열기 실패: " + err.message;
      pdfBar.classList.remove("hidden");
    }
    return;
  }
  if (pdfDoc) {
    try {
      await pdfDoc.destroy();
    } catch (_) {}
  }
  pdfDoc = null;
  pageSizePt = null;
  pdfBar.classList.add("hidden");
  imageName = base;
  setStageLoading("이미지를 불러오는 중…", `${file.name} (${mb} MB)`);
  setSourceUrl(URL.createObjectURL(file));
}

srcImg.addEventListener("load", () => {
  if (srcImg.dataset.thumbOnly === "1") return;
  srcSurface = srcImg;
  activateSource();
});

srcImg.addEventListener("error", () => {
  setStageLoading("");
});

fileButton.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    loadInputFile(e.target.files[0]);
    e.target.value = "";
  }
});

pdfPageSel.addEventListener("change", renderPdfPage);
pdfDpiSel.addEventListener("change", renderPdfPage);
pdfPrevBtn.addEventListener("click", () => {
  const cur = parseInt(pdfPageSel.value, 10) || 1;
  if (cur > 1) {
    pdfPageSel.value = String(cur - 1);
    renderPdfPage();
  }
});
pdfNextBtn.addEventListener("click", () => {
  const cur = parseInt(pdfPageSel.value, 10) || 1;
  if (pdfDoc && cur < pdfDoc.numPages) {
    pdfPageSel.value = String(cur + 1);
    renderPdfPage();
  }
});

/* ---------- Drag & Drop + Clipboard Paste ---------- */

const sourceDropzone = document.getElementById("cardl");
const stageViewport = document.getElementById("stageViewport");

[sourceDropzone, stageViewport].forEach((zone) => {
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", (e) => {
    if (!zone.contains(e.relatedTarget)) zone.classList.remove("dragover");
  });
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) loadInputFile(file);
  });
});

window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.kind === "file") {
      const f = item.getAsFile();
      if (f) {
        loadInputFile(f);
        break;
      }
    }
  }
});

/* ---------- Source Eyedropper ---------- */

function sampleSourceAtEvent(e) {
  if (!imageReady || !sample) return null;
  const r = srcImg.getBoundingClientRect();
  const sx = Math.floor(((e.clientX - r.left) / r.width) * sample.w);
  const sy = Math.floor(((e.clientY - r.top) / r.height) * sample.h);
  const acc = [0, 0, 0];
  let cnt = 0;
  for (let y = sy - 1; y <= sy + 1; y++) {
    for (let x = sx - 1; x <= sx + 1; x++) {
      if (x < 0 || y < 0 || x >= sample.w || y >= sample.h) continue;
      const i = (y * sample.w + x) * 4;
      acc[0] += sample.rgb[i];
      acc[1] += sample.rgb[i + 1];
      acc[2] += sample.rgb[i + 2];
      cnt++;
    }
  }
  return cnt ? acc.map((v) => Math.round(v / cnt)) : null;
}

const eyeBadge = document.getElementById("eyedropperBadge");
const eyeDot = document.getElementById("eyeDot");
const eyeHex = document.getElementById("eyeHex");

srcImg.addEventListener("mousemove", (e) => {
  const rgb = sampleSourceAtEvent(e);
  if (!rgb) return;
  eyeDot.style.background = rgbCss(rgb);
  eyeHex.textContent = rgbHex(rgb);
  eyeBadge.classList.remove("hidden");
});

srcImg.addEventListener("mouseleave", () => {
  eyeBadge.classList.add("hidden");
});

srcImg.addEventListener("click", (e) => {
  e.preventDefault();
  const rgb = sampleSourceAtEvent(e);
  if (rgb) addChannelFromColor(rgb);
});

/* ---------- Sidebar & Toolbar Controls ---------- */

function readRequestedCount() {
  requestedCount = Math.max(2, Math.min(MAX_CHANNELS, parseInt(countInput.value, 10) || 5));
  countInput.value = requestedCount;
}

countInput.addEventListener("change", readRequestedCount);
document.getElementById("countDecBtn").addEventListener("click", () => {
  countInput.value = Math.max(2, (parseInt(countInput.value, 10) || 5) - 1);
  readRequestedCount();
});
document.getElementById("countIncBtn").addEventListener("click", () => {
  countInput.value = Math.min(MAX_CHANNELS, (parseInt(countInput.value, 10) || 5) + 1);
  readRequestedCount();
});

document.getElementById("analyzeBtn").addEventListener("click", () => {
  if (!imageReady) return;
  readRequestedCount();
  analyze(requestedCount);
  afterChannelsChanged(false);
});

document.getElementById("addChannelBtn").addEventListener("click", addAutoChannel);

document.querySelectorAll("#snapGroup button").forEach((btn) =>
  btn.addEventListener("click", () => {
    snapDE = parseInt(btn.dataset.snap, 10) || 0;
    document.querySelectorAll("#snapGroup button").forEach((x) => x.classList.toggle("active", x === btn));
    lut = null;
    schedulePreview();
  })
);

document.querySelectorAll("#maxInksGroup button").forEach((btn) =>
  btn.addEventListener("click", () => {
    maxInksPerPixel = parseInt(btn.dataset.max, 10) || 0;
    document.querySelectorAll("#maxInksGroup button").forEach((x) => x.classList.toggle("active", x === btn));
    lut = null;
    schedulePreview();
  })
);

const floorSlider = document.getElementById("noiseFloor");
floorSlider.addEventListener("input", () => {
  noiseFloor = parseInt(floorSlider.value, 10);
  document.getElementById("noiseFloorValue").textContent = noiseFloor;
  schedulePreview();
});

document.getElementById("allToneBtn").addEventListener("click", () => setAllSolid(false));
document.getElementById("allSolidBtn").addEventListener("click", () => setAllSolid(true));

function setAllSolid(v) {
  inkChannels().forEach((ch) => {
    ch.solid = v;
  });
  renderChannelList();
  schedulePreview();
}

document.querySelectorAll("#viewTabs button").forEach((btn) =>
  btn.addEventListener("click", () => {
    setViewMode(btn.dataset.view);
  })
);

document.querySelectorAll("#plateColorToggle button").forEach((btn) =>
  btn.addEventListener("click", () => {
    plateTinted = btn.dataset.tinted === "1";
    document
      .querySelectorAll("#plateColorToggle button")
      .forEach((x) => x.classList.toggle("active", x === btn));
    renderPreview();
  })
);

/* ---------- Zoom & Keyboard Shortcuts ---------- */

function updateZoomLabel() {
  const btn = document.getElementById("zoomResetBtn");
  btn.textContent = Math.abs(zoomFactor - 1) < 0.01 ? "맞춤" : `${Math.round(zoomFactor * 100)}%`;
}

document.getElementById("zoomInBtn").addEventListener("click", () => {
  zoomFactor = Math.min(4, +(zoomFactor * 1.25).toFixed(2));
  updateZoomLabel();
  schedulePreview();
});

document.getElementById("zoomOutBtn").addEventListener("click", () => {
  zoomFactor = Math.max(0.4, +(zoomFactor / 1.25).toFixed(2));
  updateZoomLabel();
  schedulePreview();
});

document.getElementById("zoomResetBtn").addEventListener("click", () => {
  zoomFactor = 1;
  updateZoomLabel();
  schedulePreview();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !palette.classList.contains("hidden")) {
    closePalette();
    return;
  }
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (!imageReady) return;

  if (e.code === "Space" && viewMode === "composite" && !spacePeekingOriginal) {
    e.preventDefault();
    spacePeekingOriginal = true;
    renderPreview();
  } else if (e.key >= "1" && e.key <= "9") {
    const idx = parseInt(e.key, 10) - 1;
    selectedPlateIndex = idx;
    setViewMode("plate");
  } else if (e.key === "0") {
    setViewMode("composite");
  }
});

document.addEventListener("keyup", (e) => {
  if (e.code === "Space" && spacePeekingOriginal) {
    spacePeekingOriginal = false;
    renderPreview();
  }
});

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(renderPreview, 220);
});

/* ---------- 3D Stacked View (Vanilla JS) ---------- */

let pers = 1000;
let rX = 0,
  rY = 0;

function applyTilt(cardEl) {
  const layer0 = document.getElementById("layer0");
  layer0.style.transform = `perspective(${pers}px) rotateY(${rY}deg) rotateX(${-rX}deg)`;
}

(function init3dView() {
  const cardEl = document.getElementById("card");
  const layer0 = document.getElementById("layer0");

  cardEl.addEventListener("mousemove", (e) => {
    if (viewMode !== "3d") return;
    const rect = cardEl.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ny = (e.clientY - rect.top) / Math.max(1, rect.height);
    rY = Math.max(-38, Math.min(38, (nx - 0.5) * 76));
    rX = Math.max(-38, Math.min(38, (ny - 0.5) * 76));
    applyTilt(cardEl);
  });

  cardEl.addEventListener("mouseenter", () => {
    if (viewMode !== "3d") return;
    layer0.style.transition = "transform 0s linear";
  });

  cardEl.addEventListener("mouseleave", () => {
    if (viewMode !== "3d") return;
    layer0.style.transition = "transform 0.45s ease";
    layer0.style.transform = "none";
  });

  cardEl.addEventListener(
    "wheel",
    (e) => {
      if (viewMode !== "3d") return;
      e.preventDefault();
      pers = Math.max(350, Math.min(2200, pers + e.deltaY * 2));
      applyTilt(cardEl);
    },
    { passive: false }
  );
})();

/* ---------- Optional Same-Origin ?src= Preload ---------- */

(async function initFromQuery() {
  const srcParam = new URLSearchParams(window.location.search).get("src");
  if (!srcParam) return;
  try {
    const resolved = new URL(srcParam, window.location.href);
    if (resolved.origin !== window.location.origin) return;
    const fname = decodeURIComponent(resolved.pathname.split("/").pop() || "file");
    setStageLoading("파일을 불러오는 중…", fname);
    const res = await fetch(resolved.href);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const file = new File([blob], fname, {
      type: blob.type || (/\.pdf$/i.test(fname) ? "application/pdf" : ""),
    });
    await loadInputFile(file);
  } catch (err) {
    console.error(err);
    setStageLoading("");
  }
})();
