// Riso separator — ink unmixing.
// The image is treated as several transparent inks printed on top of each
// other on white paper (multiply). The app finds those inks and, for every
// pixel, how much of each ink is there. Each ink becomes one plate.

// RISO inks: the 24 colours of the popurri.kr "24 Risograph Colors" chart,
// sampled from the solid end of each printed swatch bar in a scan of it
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
].map(([name, r, g, b]) => ({ name, rgb: [r, g, b] }));

const INK_ORIGINAL = -1; // print with the detected colour itself
const INK_NONE = -2; // paper: no plate
const INK_MATCH_DE = 12; // only suggest a RISO ink this close to the detected colour

const SAMPLE_MAX = 320; // analysis image is at most 320px on its long side
const MAX_CHANNELS = 12;
const PAPER_DE = 8; // a colour this close to white is paper

let srcImg = document.getElementById("digimg");
let imageName = "image";
let imageReady = false;

// analysis sample: small raster + weighted histogram of its colours
let sample = null;

// channels[0] is always the paper; the rest are inks
//   { rgb, lin, lab, paper, ink, opacity, visible, coverage }
let channels = [];
let noiseFloor = 1; // ink densities under this % are dropped
let requestedCount = 5; // channel count the user asked for (paper included)
let perspectiveEnabled = false;
let lut = null; // per 18-bit colour key: densities of every ink, rebuilt when inks change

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
  return bestD <= INK_MATCH_DE * INK_MATCH_DE ? best : INK_ORIGINAL;
}

function inkRgb(ch) {
  if (ch.ink === INK_ORIGINAL) return ch.rgb;
  if (ch.ink >= 0) return INKS[ch.ink].rgb;
  return null;
}

const rgbCss = (rgb) => `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;

function makeChannel(lin, extra = {}) {
  const l = lin.map((v) => Math.max(1e-4, Math.min(1, v)));
  const rgb = l.map(linToByte);
  const lab = linToLab(l[0], l[1], l[2]);
  const ch = { rgb, lin: l, lab, paper: dist2(lab, WHITE_LAB) < PAPER_DE * PAPER_DE, opacity: 1, visible: true, coverage: 0, ...extra };
  if (ch.ink === undefined) ch.ink = defaultInkFor(ch);
  return ch;
}

const paperChannel = () => makeChannel([1, 1, 1], { paper: true, ink: INK_NONE });

/* ---------- the ink model ----------
   Optical density D = -ln(reflectance) adds up when transparent inks are
   stacked, so a pixel's density is Σ s_k · D_k with s_k ∈ [0,1] the
   strength of ink k. s is solved per colour with bounded coordinate
   descent and a small sparsity penalty (prefer fewer inks). For the
   plate, s is turned into dot coverage t so that a single ink at t on
   paper reflects the same light: 1 - t(1 - c) = c^s. */

const DMIN = 1e-3;

function inkBasis(chs) {
  return chs.map((ch) => {
    const D = ch.lin.map((v) => -Math.log(Math.max(DMIN, v)));
    const Y = 0.2126 * ch.lin[0] + 0.7152 * ch.lin[1] + 0.0722 * ch.lin[2];
    return { D, DD: D[0] * D[0] + D[1] * D[1] + D[2] * D[2], Y };
  });
}

const LAMBDA = 0.004;

// writes strengths into s (Float32Array length = basis.length), returns them
function unmix(R, G, B, basis, s) {
  const d0 = -Math.log(Math.max(DMIN, R)),
    d1 = -Math.log(Math.max(DMIN, G)),
    d2 = -Math.log(Math.max(DMIN, B));
  let r0 = d0,
    r1 = d1,
    r2 = d2;
  const K = basis.length;
  for (let k = 0; k < K; k++) s[k] = 0;
  if (d0 + d1 + d2 < 0.02) return s; // paper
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

// strength → dot coverage for the plate
function coverage(s, b) {
  if (s <= 0) return 0;
  if (b.Y > 0.995) return s;
  return (1 - Math.pow(b.Y, s)) / (1 - b.Y);
}

// ΔE² between a colour and its reconstruction from the inks
function unmixError(lin, basis, s) {
  let e0 = 0,
    e1 = 0,
    e2 = 0;
  for (let k = 0; k < basis.length; k++) {
    e0 += s[k] * basis[k].D[0];
    e1 += s[k] * basis[k].D[1];
    e2 += s[k] * basis[k].D[2];
  }
  return dist2(linToLab(lin[0], lin[1], lin[2]), linToLab(Math.exp(-e0), Math.exp(-e1), Math.exp(-e2)));
}

/* ---------- analysis ---------- */

function buildSample() {
  const sc = Math.min(1, SAMPLE_MAX / Math.max(srcImg.naturalWidth, srcImg.naturalHeight));
  const w = Math.max(1, Math.round(srcImg.naturalWidth * sc));
  const h = Math.max(1, Math.round(srcImg.naturalHeight * sc));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff"; // transparent areas count as paper
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(srcImg, 0, 0, w, h);
  const rgb = ctx.getImageData(0, 0, w, h).data;
  const counts = new Map();
  for (let i = 0; i < rgb.length; i += 4) {
    const key = ((rgb[i] >> 2) << 12) | ((rgb[i + 1] >> 2) << 6) | (rgb[i + 2] >> 2);
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const n = counts.size;
  const weight = new Float32Array(n),
    lin = new Float32Array(n * 3);
  let j = 0;
  for (const [key, cnt] of counts) {
    weight[j] = cnt;
    lin[j * 3] = LIN[((key >> 12) << 2) + 2];
    lin[j * 3 + 1] = LIN[(((key >> 6) & 63) << 2) + 2];
    lin[j * 3 + 2] = LIN[((key & 63) << 2) + 2];
    j++;
  }
  sample = { w, h, rgb, weight, lin, n, total: w * h };
}

const histLin = (j) => [sample.lin[j * 3], sample.lin[j * 3 + 1], sample.lin[j * 3 + 2]];

// strengths of every histogram colour under the given inks: Float32Array n×K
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

// the colour the current inks explain worst (stray pixels count less)
function worstExplained(inks) {
  const { S, basis, K } = unmixHistogram(inks);
  const minW = Math.max(1, sample.total * 0.0005);
  let best = -1,
    bestScore = 0,
    bestErr = 0;
  for (let j = 0; j < sample.n; j++) {
    const err = unmixError(histLin(j), basis, S.subarray(j * K, j * K + K));
    const score = Math.sqrt(err) * Math.min(1, sample.weight[j] / minW);
    if (score > bestScore) {
      bestScore = score;
      best = j;
      bestErr = err;
    }
  }
  return best < 0 ? null : { lin: histLin(best), de: Math.sqrt(bestErr) };
}

// each ink's colour becomes the mean of the pixels where it is printed
// (almost) solid and (almost) alone
function refineInks(inks, iterations) {
  for (let it = 0; it < iterations; it++) {
    const { S, K } = unmixHistogram(inks);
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

// share of the sample each ink covers (mean dot coverage)
function inkCoverage(inks) {
  const { S, basis, K } = unmixHistogram(inks);
  const cov = new Array(K).fill(0);
  for (let j = 0; j < sample.n; j++)
    for (let k = 0; k < K; k++) cov[k] += coverage(S[j * K + k], basis[k]) * sample.weight[j];
  return cov.map((c) => c / sample.total);
}

// inks whose own colour is just a mix of the others
function redundantInk(inks) {
  for (let i = inks.length - 1; i >= 0; i--) {
    const others = inks.filter((_, j) => j !== i);
    if (!others.length) continue;
    const basis = inkBasis(others);
    const s = unmix(inks[i].lin[0], inks[i].lin[1], inks[i].lin[2], basis, new Float32Array(others.length));
    if (unmixError(inks[i].lin, basis, s) < 36) return i; // ΔE < 6
  }
  return -1;
}

// full automatic analysis: up to k channels including paper
function analyze(k) {
  k = Math.max(2, Math.min(MAX_CHANNELS, k | 0));
  const inks = [];
  while (inks.length < k - 1) {
    const w = worstExplained(inks);
    if (!w || w.de < 6) break; // everything is explained
    const ch = makeChannel(w.lin);
    if (ch.paper) break;
    inks.push(ch);
    refineInks(inks, 8);
    if (redundantInk(inks) >= 0) {
      inks.splice(redundantInk(inks), 1);
      refineInks(inks, 8);
      break; // the extra ink only re-found an existing one
    }
  }
  refineInks(inks, 20);
  // prune until stable: inks that are a mix of the others (or duplicates),
  // and inks that barely print anything
  let kept = inks;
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

/* ---------- channel editing ---------- */

const inkChannels = () => channels.filter((c) => !c.paper);

function addAutoChannel() {
  if (!sample || channels.length >= MAX_CHANNELS) return;
  const inks = inkChannels();
  const w = worstExplained(inks);
  if (!w) return;
  const ch = makeChannel(w.lin);
  if (ch.paper) return;
  const keep = inks.map((c) => c.ink);
  inks.push(ch);
  refineInks(inks, 10);
  inks.forEach((c, i) => (c.ink = i < keep.length ? keep[i] : defaultInkFor(c)));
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
  renderPreview();
}

/* ---------- channel list UI ---------- */

function inkLabel(ch) {
  if (ch.ink === INK_ORIGINAL) return "감지된 색 그대로";
  if (ch.ink === INK_NONE) return "인쇄 안 함";
  return INKS[ch.ink].name;
}

function nearestInk(ch) {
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

function paintChip(chip, ch) {
  const rgb = inkRgb(ch);
  chip.querySelector(".chip-dot").style.background = rgb ? rgbCss(rgb) : "transparent";
  chip.querySelector(".chip-dot").classList.toggle("none", !rgb);
  chip.querySelector(".chip-name").textContent = inkLabel(ch);
}

function renderChannelList() {
  channelList.innerHTML = "";
  let n = 0;
  channels.forEach((ch, i) => {
    const row = document.createElement("div");
    row.className = "channel-row" + (ch.paper ? " paper-row" : "");
    const label = ch.paper ? "종이" : `잉크 ${++n}`;
    row.innerHTML = ch.paper
      ? `<span class="swatch" style="background:#fff"></span>
         <div class="channel-meta"><p class="channel-name">${label}</p><p class="channel-cov">${(ch.coverage * 100).toFixed(1)}%</p></div>`
      : `
      <label class="vis" title="미리보기에서 보이기/숨기기">
        <input type="checkbox" ${ch.visible ? "checked" : ""} />
        <span class="swatch" style="background:${rgbCss(ch.rgb)}" title="감지된 색"></span>
      </label>
      <div class="channel-meta">
        <p class="channel-name">${label}</p>
        <p class="channel-cov">${(ch.coverage * 100).toFixed(1)}%</p>
      </div>
      <button class="ink-chip" type="button" title="잉크 고르기"><span class="chip-dot"></span><span class="chip-name"></span></button>
      <button class="remove" title="채널 삭제" ${inkChannels().length <= 1 ? "disabled" : ""}>×</button>
      <div class="tone-toggle" role="group" aria-label="이 판의 농도">
        <button type="button" data-solid="0" class="${ch.solid ? "" : "on"}" title="픽셀마다 농도를 살려 회색(망점)으로">농도</button>
        <button type="button" data-solid="1" class="${ch.solid ? "on" : ""}" title="잉크가 있는 곳은 전부 100%로">100%</button>
      </div>
      <input class="opacity" type="range" min="1" max="100" value="${Math.round(ch.opacity * 100)}" title="농도" />
    `;
    channelList.appendChild(row);
    if (ch.paper) return;
    const chip = row.querySelector(".ink-chip");
    paintChip(chip, ch);
    chip.addEventListener("click", () =>
      openPalette(ch, label, (ink) => {
        ch.ink = ink;
        paintChip(chip, ch);
        renderPreview();
      })
    );
    row.querySelector(".vis input").addEventListener("change", (e) => {
      ch.visible = e.target.checked;
      renderPreview();
    });
    row.querySelector(".remove").addEventListener("click", () => removeChannel(i));
    row.querySelectorAll(".tone-toggle button").forEach((b) =>
      b.addEventListener("click", () => {
        ch.solid = b.dataset.solid === "1";
        row.querySelectorAll(".tone-toggle button").forEach((x) => x.classList.toggle("on", x === b));
        renderPreview();
      })
    );
    const op = row.querySelector(".opacity");
    op.addEventListener("input", () => (ch.opacity = op.value / 100));
    op.addEventListener("change", renderPreview);
  });
  document.getElementById("addChannelBtn").disabled = !imageReady || channels.length >= MAX_CHANNELS;
}

/* ---------- ink palette: every ink at once ---------- */

const palette = document.getElementById("inkPalette");

function closePalette() {
  palette.classList.add("hidden");
  palette.innerHTML = "";
}

function openPalette(ch, label, onPick) {
  const near = nearestInk(ch);
  const tile = (value, rgb, name, extra = "") => `
    <button type="button" class="ink-tile${ch.ink === value ? " current" : ""}" data-ink="${value}">
      <span class="tile-swatch${rgb ? "" : " none"}" style="${rgb ? "background:" + rgbCss(rgb) : ""}"></span>
      <span class="tile-name">${name}</span>${extra}
    </button>`;
  palette.innerHTML = `
    <div class="palette-panel" role="dialog" aria-label="잉크 고르기">
      <div class="palette-head">
        <span class="palette-detected" style="background:${rgbCss(ch.rgb)}"></span>
        <h3>${label} 잉크 고르기</h3>
        <button type="button" class="palette-close" title="닫기">×</button>
      </div>
      <div class="palette-grid">
        ${INKS.map((ink, i) => tile(i, ink.rgb, ink.name, i === near ? '<span class="tile-badge">가장 가까움</span>' : "")).join("")}
      </div>
      <div class="palette-grid palette-extra">
        ${tile(INK_ORIGINAL, ch.rgb, "감지된 색 그대로")}
        ${tile(INK_NONE, null, "인쇄 안 함")}
      </div>
    </div>`;
  palette.classList.remove("hidden");
  palette.querySelectorAll(".ink-tile").forEach((b) =>
    b.addEventListener("click", () => {
      onPick(parseInt(b.dataset.ink, 10));
      closePalette();
    })
  );
  palette.querySelector(".palette-close").addEventListener("click", closePalette);
}

palette.addEventListener("click", (e) => {
  if (e.target === palette) closePalette();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !palette.classList.contains("hidden")) closePalette();
});

/* ---------- separation of a full raster ---------- */

// per 18-bit colour key → dot coverage (0…255) of every ink, memoised
function coverageLookup(inks) {
  const K = inks.length;
  if (!lut || lut.K !== K) lut = { K, done: new Uint8Array(1 << 18), t: new Uint8Array((1 << 18) * K) };
  const basis = inkBasis(inks);
  const s = new Float32Array(K);
  return (r, g, b) => {
    const key = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
    const o = key * K;
    if (!lut.done[key]) {
      unmix(LIN[(r & 252) + 2], LIN[(g & 252) + 2], LIN[(b & 252) + 2], basis, s);
      for (let k = 0; k < K; k++) lut.t[o + k] = Math.round(255 * coverage(s[k], basis[k]));
      lut.done[key] = 1;
    }
    return o;
  };
}

// draws the source at w×h → { t: dot coverage per pixel per ink (0…255), K, inks }
function separate(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(srcImg, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  const inks = inkChannels();
  const K = inks.length;
  const look = coverageLookup(inks);
  const n = w * h;
  const t = new Uint8Array(n * K);
  const floor = Math.round((noiseFloor / 100) * 255);
  const solid = inks.map((ch) => !!ch.solid); // per plate: 100 % instead of density
  for (let p = 0, i = 0; p < n; p++, i += 4) {
    const o = look(data[i], data[i + 1], data[i + 2]);
    for (let k = 0; k < K; k++) {
      let v = lut.t[o + k];
      if (v < floor) v = 0;
      else if (solid[k]) v = v >= 128 ? 255 : 0;
      t[p * K + k] = v;
    }
  }
  return { t, K, inks, w, h };
}

// all visible inks on white paper; a dot area t of ink c reflects 1 - t(1-c)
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

// one ink with alpha = coverage (3D view)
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
  const sep = separate(w, h);

  // coverage: mean dot coverage per ink; paper = pixels with no ink at all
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
  sep.inks.forEach((ch, k) => (ch.coverage = cov[k] / 255 / n));
  channels[0].coverage = bare / n;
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
    place(compositeCanvas(sep), "image flat");
  } else {
    let z = 0;
    sep.inks.forEach((ch, k) => {
      const rgb = inkRgb(ch);
      if (!rgb || !ch.visible) return;
      const div = place(layerCanvas(sep, k, rgb), "image stack blending");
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

const safeName = (s) => s.replace(/[\\/:*?"<>|]+/g, "-").trim();

function inkDisplayName(ch) {
  if (ch.ink === INK_ORIGINAL) return "#" + ch.rgb.map((v) => v.toString(16).padStart(2, "0")).join("");
  return INKS[ch.ink].name;
}

function fullSizeSeparation() {
  return separate(srcImg.naturalWidth, srcImg.naturalHeight);
}

// one plate per ink (inks given the same RISO colour print on one drum),
// greyscale: black = full ink, grey = partial dot coverage
function buildPlates(sep) {
  const groups = new Map();
  sep.inks.forEach((ch, k) => {
    if (ch.ink === INK_NONE) return;
    const name = inkDisplayName(ch);
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(k);
  });
  const n = sep.w * sep.h,
    K = sep.K;
  const plates = [];
  for (const [name, ks] of groups) {
    const gray = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
      let keep = 1; // overlapping same-ink channels add up as dot area
      for (const k of ks) keep *= 1 - (sep.t[p * K + k] / 255) * sep.inks[k].opacity;
      gray[p] = Math.round(255 * keep);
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
  // same decoding path in every browser: no native JPEG decoder, no
  // OffscreenCanvas image resizing (both differ between Safari and Chrome)
  pdfDoc = await pdfjsLib.getDocument({ data, isImageDecoderSupported: false, isOffscreenCanvasSupported: false }).promise;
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
  requestedCount = Math.max(2, Math.min(MAX_CHANNELS, parseInt(countInput.value, 10) || 5));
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

const floorSlider = document.getElementById("noiseFloor");
floorSlider.addEventListener("input", () => {
  noiseFloor = parseInt(floorSlider.value, 10);
  document.getElementById("noiseFloorValue").textContent = noiseFloor;
});
floorSlider.addEventListener("change", renderPreview);

document.getElementById("allToneBtn").addEventListener("click", () => setAllSolid(false));
document.getElementById("allSolidBtn").addEventListener("click", () => setAllSolid(true));

function setAllSolid(v) {
  inkChannels().forEach((ch) => (ch.solid = v));
  renderChannelList();
  renderPreview();
}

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
