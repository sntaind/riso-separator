// Riso separator — colour-group channels.
// The image is split into groups of colours that look alike on screen
// (k-means in CIELAB). Each group becomes one channel (one printing plate)
// with its own ink. Channels can be added, picked from the image, or removed.

const INKS = [
  { name: "Yellow", file: "yellow", rgb: [255, 232, 0] },
  { name: "Fluo Pink", file: "pink", rgb: [255, 72, 176] },
  { name: "Green", file: "green", rgb: [0, 169, 80] },
  { name: "Blue", file: "blue", rgb: [0, 120, 191] },
  { name: "Bright Red", file: "brightRed", rgb: [241, 80, 96] },
  { name: "Black", file: "black", rgb: [5, 0, 5] },
  { name: "Fluo Orange", file: "fluoOrange", rgb: [255, 116, 119] },
  { name: "Fluo Green", file: "fluoGreen", rgb: [68, 214, 44] },
  { name: "Light Grey", file: "lightGrey", rgb: [136, 137, 138] },
  { name: "Md. Blue", file: "medBlue", rgb: [50, 85, 164] },
  { name: "Teal", file: "teal", rgb: [0, 131, 138] },
  { name: "Aqua", file: "aqua", rgb: [94, 200, 229] },
  { name: "Purple", file: "purple", rgb: [118, 91, 167] },
  { name: "Met. Gold", file: "metallicGold", rgb: [172, 147, 110] },
];
const INK_ORIGINAL = -1; // print with the detected colour itself
const INK_NONE = -2; // paper: no plate

const SAMPLE_MAX = 320; // analysis image is at most 320px on its long side
const MAX_CHANNELS = 16;
const PAPER_DE = 8; // a group this close to white is the paper itself

let srcImg = document.getElementById("digimg");
let imageName = "image";
let imageReady = false;

// analysis sample: small raster + weighted histogram of its colours
let sample = null;

// channels: { rgb, lin, lab, paper, ink, opacity, visible, coverage }
//   rgb/lin/lab = the group's solid colour; every pixel of the group is
//   modelled as that colour printed at some density t (0…1) on white paper
let channels = [];
let cleanupRadius = 1; // speckle cleanup radius in original-image pixels
let requestedCount = 4; // channel count the user asked for
let toneMode = "tone"; // "tone" = ink density per pixel, "solid" = on/off
let perspectiveEnabled = false;
let lutCache = null; // 18-bit colour key → packed (label, t), rebuilt when channels change

const fileButton = document.getElementById("fileButton");
const processButton = document.getElementById("processBtn");
const dlButton = document.getElementById("dlBtn");
const dlButton2 = document.getElementById("dlBtn-comp");
const channelList = document.getElementById("channelList");
const countInput = document.getElementById("channelCount");

/* ---------- colour maths ---------- */

const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
// linear (0…1, 4096 steps) → sRGB byte
const TO_SRGB = new Uint8Array(4097);
for (let i = 0; i <= 4096; i++) {
  const c = i / 4096;
  TO_SRGB[i] = Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055));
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
  return best;
}

function inkRgb(ch) {
  if (ch.ink === INK_ORIGINAL) return ch.rgb;
  if (ch.ink >= 0) return INKS[ch.ink].rgb;
  return null;
}

function rgbCss(rgb) {
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

function makeChannel(lin, extra = {}) {
  const rgb = [linToByte(lin[0]), linToByte(lin[1]), linToByte(lin[2])];
  const lab = linToLab(lin[0], lin[1], lin[2]);
  const ch = { rgb, lin: lin.slice(), lab, paper: dist2(lab, WHITE_LAB) < PAPER_DE * PAPER_DE, opacity: 1, visible: true, coverage: 0, ...extra };
  if (ch.ink === undefined) ch.ink = defaultInkFor(ch);
  return ch;
}

/* ---------- the colour model ----------
   A pixel p (linear RGB) is explained by channel k as ink c_k printed at
   density t on white: q = 1 - t·(1 - c_k). t is the projection of p onto
   that line, and the fit error is ΔE(p, q). The best-fitting channel wins. */

// returns packed: label | (t·255) << 8
function fitPixel(R, G, B, chs) {
  const pl = linToLab(R, G, B);
  const paperIdx = chs.findIndex((c) => c.paper);
  if (paperIdx >= 0 && dist2(pl, WHITE_LAB) <= 4) return paperIdx; // ΔE ≤ 2 from white
  let best = 0,
    bestD = Infinity,
    bestT = 0;
  for (let k = 0; k < chs.length; k++) {
    const ch = chs[k];
    let t, d;
    if (ch.paper) {
      t = 0;
      d = dist2(pl, WHITE_LAB);
    } else {
      const dx = 1 - ch.lin[0],
        dy = 1 - ch.lin[1],
        dz = 1 - ch.lin[2];
      const len = dx * dx + dy * dy + dz * dz;
      t = len > 1e-9 ? ((1 - R) * dx + (1 - G) * dy + (1 - B) * dz) / len : 1;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      d = dist2(pl, linToLab(1 - t * dx, 1 - t * dy, 1 - t * dz));
    }
    if (d < bestD - 1e-6) {
      bestD = d;
      best = k;
      bestT = t;
    }
  }
  return best | (Math.round(bestT * 255) << 8) | (Math.min(255, Math.round(bestD)) << 16);
}

// t of pixel under a given channel (used after speck cleanup relabels a pixel)
function densityFor(R, G, B, ch) {
  if (ch.paper) return 0;
  const dx = 1 - ch.lin[0],
    dy = 1 - ch.lin[1],
    dz = 1 - ch.lin[2];
  const len = dx * dx + dy * dy + dz * dz;
  const t = len > 1e-9 ? ((1 - R) * dx + (1 - G) * dy + (1 - B) * dz) / len : 1;
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

/* ---------- analysis ---------- */

function buildSample() {
  const s = Math.min(1, SAMPLE_MAX / Math.max(srcImg.naturalWidth, srcImg.naturalHeight));
  const w = Math.max(1, Math.round(srcImg.naturalWidth * s));
  const h = Math.max(1, Math.round(srcImg.naturalHeight * s));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff"; // transparent areas count as paper
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(srcImg, 0, 0, w, h);
  const rgb = ctx.getImageData(0, 0, w, h).data;

  // histogram on 6 bits per channel
  const keyOf = new Int32Array(w * h);
  const counts = new Map();
  for (let p = 0, i = 0; p < w * h; p++, i += 4) {
    const key = ((rgb[i] >> 2) << 12) | ((rgb[i + 1] >> 2) << 6) | (rgb[i + 2] >> 2);
    keyOf[p] = key;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const n = counts.size;
  const keys = new Int32Array(n),
    weight = new Float32Array(n),
    lin = new Float32Array(n * 3);
  let j = 0;
  for (const [key, cnt] of counts) {
    keys[j] = key;
    weight[j] = cnt;
    lin[j * 3] = LIN[((key >> 12) << 2) + 2];
    lin[j * 3 + 1] = LIN[(((key >> 6) & 63) << 2) + 2];
    lin[j * 3 + 2] = LIN[((key & 63) << 2) + 2];
    j++;
  }
  sample = { w, h, rgb, keyOf, keys, weight, lin, n, total: w * h };
}

const histLin = (j) => [sample.lin[j * 3], sample.lin[j * 3 + 1], sample.lin[j * 3 + 2]];

function fitHistogram(chs) {
  const out = new Int32Array(sample.n);
  for (let j = 0; j < sample.n; j++) out[j] = fitPixel(sample.lin[j * 3], sample.lin[j * 3 + 1], sample.lin[j * 3 + 2], chs);
  return out;
}

// the colour that today's channels explain worst (ignoring a handful of stray pixels)
function worstExplained(chs) {
  const fits = fitHistogram(chs);
  const minW = Math.max(1, sample.total * 0.0003);
  let best = -1,
    bestScore = 0;
  for (let j = 0; j < sample.n; j++) {
    const err = fits[j] >>> 16;
    const score = err * Math.min(1, sample.weight[j] / minW);
    if (score > bestScore) {
      bestScore = score;
      best = j;
    }
  }
  return best < 0 ? null : histLin(best);
}

// Lloyd-style refinement: each channel's solid colour becomes the mean of
// its members printed at (near) full density (t ≥ 0.9), so tints and soft edges of
// a colour stay on that ink instead of dragging it toward white
function refine(chs, iterations) {
  for (let it = 0; it < iterations; it++) {
    const fits = fitHistogram(chs);
    const acc = chs.map(() => [0, 0, 0, 0]);
    for (let j = 0; j < sample.n; j++) {
      const k = fits[j] & 255;
      if (chs[k].paper || ((fits[j] >> 8) & 255) < 230) continue;
      const wt = sample.weight[j];
      const a = acc[k];
      a[0] += sample.lin[j * 3] * wt;
      a[1] += sample.lin[j * 3 + 1] * wt;
      a[2] += sample.lin[j * 3 + 2] * wt;
      a[3] += wt;
    }
    let moved = 0;
    chs.forEach((ch, k) => {
      const a = acc[k];
      if (ch.paper || !a[3]) return;
      const next = makeChannel([a[0] / a[3], a[1] / a[3], a[2] / a[3]], { ink: ch.ink });
      moved = Math.max(moved, dist2(next.lab, ch.lab));
      Object.assign(ch, { rgb: next.rgb, lin: next.lin, lab: next.lab, paper: next.paper });
    });
    if (moved < 0.25) break;
  }
}

// per channel: sample pixels whose whole 3×3 block belongs to it
function interiorCounts(chs) {
  const fits = fitHistogram(chs);
  const idx = new Map();
  for (let j = 0; j < sample.n; j++) idx.set(sample.keys[j], fits[j] & 255);
  const { w, h, keyOf } = sample;
  const labels = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) labels[p] = idx.get(keyOf[p]);
  const out = new Array(chs.length).fill(0);
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const l = labels[y * w + x];
      let solid = true;
      for (let dy = -1; dy <= 1 && solid; dy++)
        for (let dx = -1; dx <= 1; dx++)
          if (labels[(y + dy) * w + x + dx] !== l) {
            solid = false;
            break;
          }
      if (solid) out[l]++;
    }
  return out;
}

function sampleCoverage(chs) {
  const fits = fitHistogram(chs);
  const cov = new Array(chs.length).fill(0);
  for (let j = 0; j < sample.n; j++) {
    const k = fits[j] & 255;
    const t = ((fits[j] >> 8) & 255) / 255;
    cov[k] += sample.weight[j] * (chs[k].paper ? 1 : t);
  }
  return cov.map((c) => c / sample.total);
}

// full automatic analysis with up to k channels
function analyze(k) {
  k = Math.max(1, Math.min(MAX_CHANNELS, k | 0));
  const chs = [makeChannel([1, 1, 1])]; // paper
  while (chs.length < k) {
    const c = worstExplained(chs);
    if (!c) break;
    const next = makeChannel(c);
    if (next.paper) break; // nothing left but paper-white
    chs.push(next);
    refine(chs, 6);
  }
  refine(chs, 20);

  // drop groups that are only soft edges between two others, or empty
  const interior = interiorCounts(chs);
  const minPixels = Math.max(1, sample.total * 0.0002);
  let kept = chs.filter((ch, i) => (ch.paper ? i === chs.findIndex((c) => c.paper) : interior[i] >= minPixels));
  // and solids that ended up on top of each other
  kept = kept.filter((ch, i) => !kept.some((o, j) => j < i && dist2(o.lab, ch.lab) < 25));
  if (kept.length < chs.length) refine(kept, 10);

  const cov = sampleCoverage(kept);
  kept.forEach((ch, i) => {
    ch.coverage = cov[i];
    ch.ink = defaultInkFor(ch);
  });
  // paper first, then by ink coverage
  channels = kept.sort((a, b) => (b.paper - a.paper) || b.coverage - a.coverage);
  lutCache = null;
}

/* ---------- channel editing ---------- */

function addAutoChannel() {
  if (!sample || channels.length >= MAX_CHANNELS) return;
  const c = worstExplained(channels);
  if (!c) return;
  const inks = channels.map((ch) => ch.ink);
  channels.push(makeChannel(c));
  refine(channels, 10);
  channels.forEach((ch, i) => {
    if (i < inks.length) ch.ink = inks[i];
    else ch.ink = defaultInkFor(ch);
  });
  lutCache = null;
  afterChannelsChanged();
}

function addChannelFromColor(rgb) {
  if (channels.length >= MAX_CHANNELS) return;
  channels.push(makeChannel([LIN[rgb[0]], LIN[rgb[1]], LIN[rgb[2]]]));
  lutCache = null;
  afterChannelsChanged();
}

function removeChannel(i) {
  if (channels.length <= 1) return;
  channels.splice(i, 1);
  lutCache = null;
  afterChannelsChanged();
}

function afterChannelsChanged(userEdit = true) {
  if (userEdit) requestedCount = channels.length;
  countInput.value = requestedCount;
  renderChannelList();
  renderPreview();
}

/* ---------- channel list UI ---------- */

function inkOptionsHtml(selected) {
  let html = `<option value="${INK_ORIGINAL}"${selected === INK_ORIGINAL ? " selected" : ""}>감지된 색 그대로</option>`;
  INKS.forEach((ink, i) => {
    html += `<option value="${i}"${selected === i ? " selected" : ""}>${ink.name}</option>`;
  });
  html += `<option value="${INK_NONE}"${selected === INK_NONE ? " selected" : ""}>None (종이)</option>`;
  return html;
}

function renderChannelList() {
  channelList.innerHTML = "";
  channels.forEach((ch, i) => {
    const row = document.createElement("div");
    row.className = "channel-row";
    row.innerHTML = `
      <label class="vis" title="미리보기에서 보이기/숨기기">
        <input type="checkbox" ${ch.visible ? "checked" : ""} />
        <span class="swatch" style="background:${rgbCss(ch.rgb)}"></span>
      </label>
      <div class="channel-meta">
        <p class="channel-name">${ch.paper ? "종이" : "채널 " + i}</p>
        <p class="channel-cov">${(ch.coverage * 100).toFixed(1)}%</p>
      </div>
      <select class="ink-select">${inkOptionsHtml(ch.ink)}</select>
      <button class="remove" title="채널 삭제" ${channels.length <= 1 ? "disabled" : ""}>×</button>
      <input class="opacity" type="range" min="1" max="100" value="${Math.round(ch.opacity * 100)}" title="농도" />
    `;
    const select = row.querySelector(".ink-select");
    select.addEventListener("change", () => {
      ch.ink = parseInt(select.value, 10);
      paintInkLabel(row, ch);
      renderPreview();
    });
    row.querySelector(".vis input").addEventListener("change", (e) => {
      ch.visible = e.target.checked;
      renderPreview();
    });
    row.querySelector(".remove").addEventListener("click", () => removeChannel(i));
    const op = row.querySelector(".opacity");
    op.addEventListener("input", () => (ch.opacity = op.value / 100));
    op.addEventListener("change", renderPreview);
    channelList.appendChild(row);
    NiceSelect.bind(select, { searchable: false });
    paintInkLabel(row, ch);
  });
  document.getElementById("addChannelBtn").disabled = !imageReady || channels.length >= MAX_CHANNELS;
}

function paintInkLabel(row, ch) {
  const current = row.querySelector(".nice-select .current");
  if (!current) return;
  const rgb = inkRgb(ch);
  const dark = !rgb || rgbToLab(...rgb)[0] < 15;
  current.style.color = dark ? "white" : rgbCss(rgb);
}

/* ---------- separation of a full raster ---------- */

function fitter() {
  if (!lutCache) lutCache = new Int32Array(1 << 18).fill(-1);
  const lut = lutCache;
  const chs = channels;
  return (r, g, b) => {
    const key = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
    let v = lut[key];
    if (v < 0) v = lut[key] = fitPixel(LIN[(r & 252) + 2], LIN[(g & 252) + 2], LIN[(b & 252) + 2], chs);
    return v;
  };
}

// majority (mode) filter on labels: stray specks join the surrounding blob
function cleanupLabels(labels, w, h, radius, k) {
  if (radius < 1) return labels;
  const bestCount = new Int32Array(w * h);
  const out = new Uint8Array(labels);
  const sat = new Int32Array((w + 1) * (h + 1));
  for (let lab = 0; lab < k; lab++) {
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      for (let x = 0; x < w; x++) {
        rowSum += labels[y * w + x] === lab ? 1 : 0;
        sat[(y + 1) * (w + 1) + x + 1] = sat[y * (w + 1) + x + 1] + rowSum;
      }
    }
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - radius),
        y1 = Math.min(h, y + radius + 1);
      for (let x = 0; x < w; x++) {
        const x0 = Math.max(0, x - radius),
          x1 = Math.min(w, x + radius + 1);
        const c = sat[y1 * (w + 1) + x1] - sat[y0 * (w + 1) + x1] - sat[y1 * (w + 1) + x0] + sat[y0 * (w + 1) + x0];
        const p = y * w + x;
        if (c > bestCount[p]) {
          bestCount[p] = c;
          out[p] = lab;
        }
      }
    }
  }
  return out;
}

// draws the source at w×h → { labels, t } where t = ink density 0…255
function separate(w, h, radius) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(srcImg, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  const fit = fitter();
  const n = w * h;
  let labels = new Uint8Array(n);
  const t = new Uint8Array(n);
  for (let p = 0, i = 0; p < n; p++, i += 4) {
    const v = fit(data[i], data[i + 1], data[i + 2]);
    labels[p] = v & 255;
    t[p] = (v >> 8) & 255;
  }
  const cleaned = cleanupLabels(labels, w, h, radius, channels.length);
  if (cleaned !== labels) {
    for (let p = 0, i = 0; p < n; p++, i += 4) {
      if (cleaned[p] !== labels[p])
        t[p] = Math.round(255 * densityFor(LIN[data[i]], LIN[data[i + 1]], LIN[data[i + 2]], channels[cleaned[p]]));
    }
    labels = cleaned;
  }
  if (toneMode === "solid") for (let p = 0; p < n; p++) t[p] = t[p] >= 128 ? 255 : 0;
  return { labels, t, w, h };
}

// ink amount (0…1) of channel i at pixel p
function inkAmount(sep, p, i) {
  return sep.labels[p] === i ? (sep.t[p] / 255) * channels[i].opacity : 0;
}

// composite of all visible inks on white paper (multiply in linear light)
function compositeCanvas(sep) {
  const { w, h } = sep;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  const inks = channels.map((ch) => {
    const rgb = ch.visible ? inkRgb(ch) : null;
    return rgb ? [1 - LIN[rgb[0]], 1 - LIN[rgb[1]], 1 - LIN[rgb[2]]] : null;
  });
  for (let p = 0, i = 0; p < w * h; p++, i += 4) {
    const k = sep.labels[p];
    const ink = inks[k];
    const a = ink ? (sep.t[p] / 255) * channels[k].opacity : 0;
    d[i] = linToByte(1 - a * (ink ? ink[0] : 0));
    d[i + 1] = linToByte(1 - a * (ink ? ink[1] : 0));
    d[i + 2] = linToByte(1 - a * (ink ? ink[2] : 0));
    d[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

// one channel as ink with alpha = density (3D view)
function layerCanvas(sep, idx, rgb) {
  const { w, h } = sep;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let p = 0, i = 0; p < w * h; p++, i += 4) {
    const a = inkAmount(sep, p, idx);
    if (a > 0) {
      d[i] = rgb[0];
      d[i + 1] = rgb[1];
      d[i + 2] = rgb[2];
      d[i + 3] = Math.round(255 * a);
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

/* ---------- preview ---------- */

function previewSize() {
  const wide = window.innerWidth > 768;
  const boxW = (wide ? window.innerWidth * 0.75 : window.innerWidth) * 0.85;
  const boxH = window.innerHeight * 0.85;
  const s = Math.min(boxW / srcImg.naturalWidth, boxH / srcImg.naturalHeight);
  const cssW = Math.max(1, Math.round(srcImg.naturalWidth * s));
  const cssH = Math.max(1, Math.round(srcImg.naturalHeight * s));
  const dpr = window.devicePixelRatio || 1;
  return { cssW, cssH, w: Math.round(cssW * dpr), h: Math.round(cssH * dpr) };
}

function renderPreview() {
  if (!imageReady || !channels.length) return;
  const { cssW, cssH, w, h } = previewSize();
  const sep = separate(w, h, Math.round((cleanupRadius * w) / srcImg.naturalWidth));

  // coverage = average ink density (paper: share of untouched pixels)
  const cov = new Array(channels.length).fill(0);
  for (let p = 0; p < sep.labels.length; p++) {
    const k = sep.labels[p];
    cov[k] += channels[k].paper ? 1 : sep.t[p] / 255;
  }
  channels.forEach((ch, i) => (ch.coverage = cov[i] / sep.labels.length));
  channelList.querySelectorAll(".channel-cov").forEach((el, i) => {
    el.textContent = (channels[i].coverage * 100).toFixed(1) + "%";
  });

  const layer0 = document.getElementById("layer0");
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

  if (!perspectiveEnabled) {
    // one flat image, composited in JS exactly like the download
    place(compositeCanvas(sep), "image flat");
  } else {
    // separate plates lifted apart for the 3D view
    let z = 0;
    channels.forEach((ch, i) => {
      const rgb = inkRgb(ch);
      if (!rgb || !ch.visible) return;
      const div = place(layerCanvas(sep, i, rgb), "image stack blending");
      div.style.transform = `translateZ(${(z += 40)}px)`;
    });
  }

  dlButton.disabled = false;
  dlButton2.disabled = false;
  document.getElementById("perspectiveButton").disabled = false;
}

function process() {
  renderPreview();
}

/* ---------- PDF export (original size) ---------- */

// page size in PostScript points; PDFs keep their page size, images are 300 dpi
let pageSizePt = null;
function exportPageSize(w, h) {
  return pageSizePt || [(w * 72) / 300, (h * 72) / 300];
}

async function deflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// minimal single-page PDF holding one Flate-compressed image that fills the page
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
  obj(3, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pageW.toFixed(3)} ${pageH.toFixed(3)}] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>`);
  obj(4, `<< /Length ${content.length} >>`, content);
  obj(5, `<< /Type /XObject /Subtype /Image /Width ${w} /Height ${h} /ColorSpace /${colorSpace} /BitsPerComponent 8 /Filter /FlateDecode /Length ${data.length} >>`, data);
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
    }, 400);
  });
}

function safeName(s) {
  return s.replace(/[\\/:*?"<>|]+/g, "-").trim();
}

function inkDisplayName(ch) {
  if (ch.ink === INK_ORIGINAL) return "#" + ch.rgb.map((v) => v.toString(16).padStart(2, "0")).join("");
  return INKS[ch.ink].name;
}

function fullSizeSeparation() {
  return separate(srcImg.naturalWidth, srcImg.naturalHeight, cleanupRadius);
}

// one plate per ink (channels sharing an ink print on the same drum),
// greyscale: black = full ink, grey = partial density
function buildPlates(sep) {
  const groups = new Map();
  channels.forEach((ch, i) => {
    if (ch.ink === INK_NONE) return;
    const name = inkDisplayName(ch);
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(i);
  });
  const n = sep.w * sep.h;
  const plates = [];
  for (const [name, idxs] of groups) {
    const amount = new Float32Array(channels.length);
    idxs.forEach((i) => (amount[i] = channels[i].opacity));
    const gray = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
      const k = sep.labels[p];
      gray[p] = Math.round(255 * (1 - (amount[k] * sep.t[p]) / 255));
    }
    plates.push({ name, gray });
  }
  return plates;
}

async function downloadFiles() {
  const sep = fullSizeSeparation();
  const [pw, ph] = exportPageSize(sep.w, sep.h);
  for (const plate of buildPlates(sep)) {
    const pdf = await imagePdf(plate.gray, sep.w, sep.h, "DeviceGray", pw, ph);
    await saveBlob(pdf, safeName(`${imageName}_${plate.name}`) + ".pdf");
  }
}

async function downloadComposite() {
  const sep = fullSizeSeparation();
  const data = compositeCanvas(sep).getContext("2d").getImageData(0, 0, sep.w, sep.h).data;
  const rgb = new Uint8Array(sep.w * sep.h * 3);
  for (let p = 0, i = 0, j = 0; p < sep.w * sep.h; p++, i += 4, j += 3) {
    rgb[j] = data[i];
    rgb[j + 1] = data[i + 1];
    rgb[j + 2] = data[i + 2];
  }
  const [pw, ph] = exportPageSize(sep.w, sep.h);
  const pdf = await imagePdf(rgb, sep.w, sep.h, "DeviceRGB", pw, ph);
  await saveBlob(pdf, safeName(`${imageName}_composite`) + ".pdf");
}

/* ---------- inputs ---------- */

/* ---------- PDF input ---------- */

const PDF_MAX_PIXELS = 20e6; // keep page rasters at or under ~20 MP
const pdfBar = document.getElementById("pdfBar");
const pdfPageSel = document.getElementById("pdfPage");
const pdfDpiSel = document.getElementById("pdfDpi");
const pdfStatus = document.getElementById("pdfStatus");
let pdfDoc = null;
let pdfBaseName = "image";
let pdfRenderToken = 0;

// pdf.js 4 is loaded as a module in index.html (3.x drew large
// Separation JPEGs only partway down the page)

function isPdf(file) {
  return file.type === "application/pdf" || /\.pdf$/i.test(file.name);
}

async function openPdf(data, baseName) {
  pdfDoc = await pdfjsLib.getDocument({ data }).promise;
  pdfBaseName = baseName;
  pdfPageSel.innerHTML = "";
  for (let i = 1; i <= pdfDoc.numPages; i++) {
    pdfPageSel.insertAdjacentHTML("beforeend", `<option value="${i}">${i} / ${pdfDoc.numPages}</option>`);
  }
  pdfBar.classList.remove("hidden");
  await renderPdfPage();
}

// rasterise the chosen page on white paper and feed it in like an image
async function renderPdfPage() {
  if (!pdfDoc) return;
  const token = ++pdfRenderToken;
  const pageNo = parseInt(pdfPageSel.value, 10) || 1;
  const page = await pdfDoc.getPage(pageNo);
  const base = page.getViewport({ scale: 1 }); // 72 dpi
  let scale = parseInt(pdfDpiSel.value, 10) / 72;
  const cap = Math.sqrt(PDF_MAX_PIXELS / (base.width * base.height));
  if (scale > cap) scale = cap;
  const vp = page.getViewport({ scale });
  pageSizePt = [base.width, base.height];
  pdfStatus.textContent = "렌더링 중…";
  const c = document.createElement("canvas");
  c.width = Math.round(vp.width);
  c.height = Math.round(vp.height);
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, c.width, c.height);
  await page.render({ canvasContext: ctx, viewport: vp, background: "#ffffff" }).promise;
  if (token !== pdfRenderToken) return; // a newer render superseded this one
  const blob = await new Promise((r) => c.toBlob(r, "image/png"));
  imageName = pdfDoc.numPages > 1 ? `${pdfBaseName}_p${pageNo}` : pdfBaseName;
  const effDpi = Math.round(scale * 72);
  pdfStatus.textContent = `${c.width}×${c.height}px · ${effDpi} dpi`;
  srcImg.src = URL.createObjectURL(blob);
}

pdfPageSel.addEventListener("change", renderPdfPage);
pdfDpiSel.addEventListener("change", renderPdfPage);

fileButton.addEventListener("change", async function (e) {
  const file = e.target.files[0];
  if (!file) return;
  const base = file.name.split(".").slice(0, -1).join(".") || "image";
  if (isPdf(file)) {
    try {
      await openPdf(new Uint8Array(await file.arrayBuffer()), base);
    } catch (err) {
      console.error(err);
      pdfStatus.textContent = "PDF를 열지 못했습니다: " + err.message;
      pdfBar.classList.remove("hidden");
    }
    return;
  }
  pdfDoc = null;
  pageSizePt = null;
  pdfBar.classList.add("hidden");
  imageName = base;
  srcImg.src = URL.createObjectURL(file);
});

// called by <img onload>
function imgLoaded() {
  document.getElementById("labelForFile").classList.add("uploaded");
  buildSample();
  imageReady = true;
  processButton.disabled = false;
  document.getElementById("analyzeBtn").disabled = false;
  analyze(requestedCount);
  afterChannelsChanged(false);
}

// click the source thumbnail to add a channel with that colour
srcImg.addEventListener("click", (e) => {
  if (!imageReady) return;
  e.preventDefault();
  const r = srcImg.getBoundingClientRect();
  const sx = Math.floor(((e.clientX - r.left) / r.width) * sample.w);
  const sy = Math.floor(((e.clientY - r.top) / r.height) * sample.h);
  const acc = [0, 0, 0];
  let n = 0;
  for (let y = sy - 1; y <= sy + 1; y++)
    for (let x = sx - 1; x <= sx + 1; x++) {
      if (x < 0 || y < 0 || x >= sample.w || y >= sample.h) continue;
      const i = (y * sample.w + x) * 4;
      acc[0] += sample.rgb[i];
      acc[1] += sample.rgb[i + 1];
      acc[2] += sample.rgb[i + 2];
      n++;
    }
  addChannelFromColor(acc.map((v) => Math.round(v / n)));
});

function readRequestedCount() {
  requestedCount = Math.max(1, Math.min(MAX_CHANNELS, parseInt(countInput.value, 10) || 4));
  countInput.value = requestedCount;
}

countInput.addEventListener("change", readRequestedCount);

document.getElementById("analyzeBtn").addEventListener("click", () => {
  if (!imageReady) return;
  readRequestedCount();
  analyze(requestedCount);
  afterChannelsChanged(false);
});

document.getElementById("addChannelBtn").addEventListener("click", addAutoChannel);

const cleanupSlider = document.getElementById("cleanup");
cleanupSlider.addEventListener("input", () => {
  cleanupRadius = parseInt(cleanupSlider.value, 10);
  document.getElementById("cleanupValue").textContent = cleanupRadius;
});
cleanupSlider.addEventListener("change", renderPreview);

document.querySelectorAll('input[name="toneMode"]').forEach((el) =>
  el.addEventListener("change", () => {
    toneMode = el.value;
    renderPreview();
  })
);

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(renderPreview, 300);
});

/* ---------- 3D view ---------- */

function enablePerspective() {
  perspectiveEnabled = !perspectiveEnabled;
  document.getElementById("perspectiveButton").classList.toggle("pressed");
  document.getElementById("card").classList.toggle("perspective");
  renderPreview();
}

let pers = 1000;
let rX = 0,
  rY = 0;
const mobileDevice = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);

function mapnumbers(x, in_min, in_max, out_min, out_max) {
  return ((x - in_min) * (out_max - out_min)) / (in_max - in_min) + out_min;
}

function applyTilt(card) {
  $(card)
    .children(".image")
    .css("transform", `perspective(${pers}px) rotateY(${rY}deg) rotateX(${-rX}deg)`);
}

(function ($) {
  if (mobileDevice) return;
  const card = $(".card");
  card.on("mousemove", function (e) {
    if (!perspectiveEnabled) return;
    const x = e.clientX - $(this).offset().left + $(window).scrollLeft();
    const y = e.clientY - $(this).offset().top + $(window).scrollTop();
    rY = Math.max(-40, Math.min(40, mapnumbers(x, 0, $(this).width(), -40, 40)));
    rX = Math.max(-40, Math.min(40, mapnumbers(y, 0, $(this).height(), -40, 40)));
    applyTilt(this);
  });
  card.on("mouseenter", function () {
    if (!perspectiveEnabled) return;
    $(this).children(".image").css({ transition: "transform 0s linear" });
    document.querySelectorAll(".image.stack").forEach((el) => el.classList.remove("blending"));
  });
  card.on("mouseleave", function () {
    if (!perspectiveEnabled) return;
    $(this).children(".image").css({ transition: "transform 0.5s linear" });
    document.querySelectorAll(".image.stack").forEach((el) => el.classList.add("blending"));
    $(this).children().css("transform", "none");
  });
  document.addEventListener(
    "wheel",
    function (event) {
      const cardEl = document.getElementById("card");
      if (!perspectiveEnabled || !cardEl.matches(":hover")) return;
      event.preventDefault();
      pers = Math.max(300, Math.min(2000, pers + event.deltaY * 2));
      applyTilt(cardEl);
    },
    { passive: false }
  );
})(jQuery);
