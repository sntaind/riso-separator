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

let srcImg = document.getElementById("digimg");
let imageName = "image";
let imageReady = false;

// analysis sample (small)
let sample = null; // { w, h, rgb: Uint8ClampedArray, lab: Float32Array }

// channels: { lab:[L,a,b], rgb:[r,g,b], ink, opacity, visible, coverage }
let channels = [];
let cleanupRadius = 1; // speckle cleanup radius in original-image pixels
let requestedCount = 4; // channel count the user asked for
let perspectiveEnabled = false;
let lutCache = null; // Map from 18-bit rgb key → label, rebuilt when centres change

const fileButton = document.getElementById("fileButton");
const processButton = document.getElementById("processBtn");
const dlButton = document.getElementById("dlBtn");
const dlButton2 = document.getElementById("dlBtn-comp");
const channelList = document.getElementById("channelList");
const countInput = document.getElementById("channelCount");

/* ---------- colour maths ---------- */

function srgbToLinear(c) {
  c /= 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function rgbToLab(r, g, b) {
  const R = srgbToLinear(r),
    G = srgbToLinear(g),
    B = srgbToLinear(b);
  let x = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047;
  let y = R * 0.2126 + G * 0.7152 + B * 0.0722;
  let z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  x = f(x);
  y = f(y);
  z = f(z);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

function dist2(a, b) {
  const dl = a[0] - b[0],
    da = a[1] - b[1],
    db = a[2] - b[2];
  return dl * dl + da * da + db * db;
}

const INK_LABS = INKS.map((ink) => rgbToLab(...ink.rgb));

function defaultInkFor(lab) {
  const chroma = Math.hypot(lab[1], lab[2]);
  if (lab[0] > 90 && chroma < 8) return INK_NONE; // near-white → paper
  let best = 0,
    bestD = Infinity;
  INK_LABS.forEach((l, i) => {
    const d = dist2(l, lab);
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

/* ---------- analysis (k-means on a small sample) ---------- */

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
  const lab = new Float32Array(w * h * 3);
  for (let i = 0, j = 0; i < rgb.length; i += 4, j += 3) {
    const L = rgbToLab(rgb[i], rgb[i + 1], rgb[i + 2]);
    lab[j] = L[0];
    lab[j + 1] = L[1];
    lab[j + 2] = L[2];
  }
  sample = { w, h, rgb, lab };
}

function sampleLab(i) {
  return [sample.lab[i * 3], sample.lab[i * 3 + 1], sample.lab[i * 3 + 2]];
}

// sample index farthest from every given centre (deterministic farthest point)
function farthestSample(centres) {
  const n = sample.w * sample.h;
  let best = 0,
    bestD = -1;
  for (let i = 0; i < n; i++) {
    const p = sampleLab(i);
    let d = Infinity;
    for (const c of centres) d = Math.min(d, dist2(p, c));
    if (d > bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}

// most common colour (coarse histogram) — deterministic first seed
function dominantSampleLab() {
  const counts = new Map();
  const n = sample.w * sample.h;
  let bestKey = 0,
    bestCount = 0;
  for (let i = 0; i < n; i++) {
    const r = sample.rgb[i * 4] >> 4,
      g = sample.rgb[i * 4 + 1] >> 4,
      b = sample.rgb[i * 4 + 2] >> 4;
    const key = (r << 8) | (g << 4) | b;
    const c = (counts.get(key) || 0) + 1;
    counts.set(key, c);
    if (c > bestCount) {
      bestCount = c;
      bestKey = key;
    }
  }
  return rgbToLab(((bestKey >> 8) << 4) + 8, (((bestKey >> 4) & 15) << 4) + 8, ((bestKey & 15) << 4) + 8);
}

// Lloyd iterations; refines centres in place, returns per-sample labels
function refine(centres, iterations) {
  const n = sample.w * sample.h;
  const labels = new Int32Array(n);
  for (let it = 0; it < iterations; it++) {
    const sums = centres.map(() => [0, 0, 0, 0]);
    for (let i = 0; i < n; i++) {
      const p = sampleLab(i);
      let best = 0,
        bestD = Infinity;
      centres.forEach((c, k) => {
        const d = dist2(p, c);
        if (d < bestD) {
          bestD = d;
          best = k;
        }
      });
      labels[i] = best;
      const s = sums[best];
      s[0] += p[0];
      s[1] += p[1];
      s[2] += p[2];
      s[3]++;
    }
    let moved = 0;
    centres.forEach((c, k) => {
      const s = sums[k];
      if (!s[3]) return;
      const nc = [s[0] / s[3], s[1] / s[3], s[2] / s[3]];
      moved = Math.max(moved, dist2(nc, c));
      centres[k] = nc;
    });
    if (moved < 0.01) break;
  }
  return labels;
}

// mean RGB and coverage of each group in the sample
function describeGroups(centres, labels) {
  const n = sample.w * sample.h;
  const acc = centres.map(() => [0, 0, 0, 0]);
  for (let i = 0; i < n; i++) {
    const a = acc[labels[i]];
    a[0] += sample.rgb[i * 4];
    a[1] += sample.rgb[i * 4 + 1];
    a[2] += sample.rgb[i * 4 + 2];
    a[3]++;
  }
  return acc.map((a) => ({
    rgb: a[3] ? [a[0] / a[3], a[1] / a[3], a[2] / a[3]].map(Math.round) : [255, 255, 255],
    coverage: a[3] / n,
  }));
}

function labelsFor(centres) {
  const n = sample.w * sample.h;
  const labels = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const p = sampleLab(i);
    let best = 0,
      bestD = Infinity;
    centres.forEach((c, k) => {
      const d = dist2(p, c);
      if (d < bestD) {
        bestD = d;
        best = k;
      }
    });
    labels[i] = best;
  }
  return labels;
}

function updateDescriptions() {
  const centres = channels.map((c) => c.lab);
  const desc = describeGroups(centres, labelsFor(centres));
  channels.forEach((c, i) => {
    c.rgb = desc[i].rgb;
    c.coverage = desc[i].coverage;
  });
  lutCache = null;
}

// per group: pixels whose whole 3×3 neighbourhood is the same group
function interiorCounts(labels, w, h, k) {
  const out = new Array(k).fill(0);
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

// full automatic analysis with k groups (inks reset to their defaults)
function analyze(k) {
  k = Math.max(1, Math.min(MAX_CHANNELS, k | 0));
  const centres = [dominantSampleLab()];
  while (centres.length < k) centres.push(sampleLab(farthestSample(centres)));
  let labels = refine(centres, 20);
  // drop groups that are only edge blends: they never fill a solid 3×3 block
  const interior = interiorCounts(labels, sample.w, sample.h, centres.length);
  const minPixels = Math.max(1, sample.w * sample.h * 0.0002);
  const survivors = centres.filter((_, i) => interior[i] >= minPixels);
  if (survivors.length && survivors.length < centres.length) {
    centres.length = 0;
    centres.push(...survivors);
    labels = refine(centres, 20);
  }
  const desc = describeGroups(centres, labels);
  channels = centres
    .map((lab, i) => ({
      lab,
      rgb: desc[i].rgb,
      coverage: desc[i].coverage,
      ink: defaultInkFor(lab),
      opacity: 1,
      visible: true,
    }))
    .filter((c) => c.coverage > 0)
    .sort((a, b) => b.coverage - a.coverage);
  lutCache = null;
}

/* ---------- channel editing ---------- */

function addAutoChannel() {
  if (!sample || channels.length >= MAX_CHANNELS) return;
  const centres = channels.map((c) => c.lab);
  centres.push(sampleLab(farthestSample(centres)));
  refine(centres, 20);
  centres.forEach((lab, i) => {
    if (channels[i]) channels[i].lab = lab;
  });
  const lab = centres[centres.length - 1];
  channels.push({ lab, rgb: [0, 0, 0], coverage: 0, ink: defaultInkFor(lab), opacity: 1, visible: true });
  updateDescriptions();
  afterChannelsChanged();
}

function addChannelFromColor(rgb) {
  if (channels.length >= MAX_CHANNELS) return;
  const lab = rgbToLab(...rgb);
  channels.push({ lab, rgb, coverage: 0, ink: defaultInkFor(lab), opacity: 1, visible: true });
  updateDescriptions();
  afterChannelsChanged();
}

function removeChannel(i) {
  if (channels.length <= 1) return;
  channels.splice(i, 1);
  updateDescriptions();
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
        <p class="channel-name">채널 ${i + 1}</p>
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
  const light = !rgb || rgbToLab(...rgb)[0] < 15;
  current.style.color = light ? "white" : rgbCss(rgb);
}

/* ---------- per-pixel labelling ---------- */

// label for an RGB pixel, memoised on 6 bits per channel
function labeler() {
  if (!lutCache) lutCache = new Int16Array(1 << 18).fill(-1);
  const lut = lutCache;
  const centres = channels.map((c) => c.lab);
  return (r, g, b) => {
    const key = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
    let l = lut[key];
    if (l < 0) {
      const p = rgbToLab((r & 252) + 2, (g & 252) + 2, (b & 252) + 2);
      let bestD = Infinity;
      l = 0;
      for (let k = 0; k < centres.length; k++) {
        const d = dist2(p, centres[k]);
        if (d < bestD) {
          bestD = d;
          l = k;
        }
      }
      lut[key] = l;
    }
    return l;
  };
}

function labelImage(data, w, h) {
  const label = labeler();
  const out = new Uint8Array(w * h);
  for (let i = 0, p = 0; p < out.length; i += 4, p++) out[p] = label(data[i], data[i + 1], data[i + 2]);
  return out;
}

// majority (mode) filter: each pixel takes the most common group in its box,
// so stray anti-aliasing / JPEG specks join the surrounding blob
function cleanupLabels(labels, w, h, radius, k = channels.length) {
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

// draws the source at w×h and returns cleaned labels
function computeLabels(w, h, radius) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(srcImg, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  return cleanupLabels(labelImage(data, w, h), w, h, radius);
}

// one channel as an RGBA canvas: ink where the group is, transparent elsewhere
function layerCanvas(labels, w, h, idx, rgb, alpha) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  const d = img.data;
  const a = Math.round(255 * alpha);
  for (let p = 0, i = 0; p < labels.length; p++, i += 4) {
    if (labels[p] === idx) {
      d[i] = rgb[0];
      d[i + 1] = rgb[1];
      d[i + 2] = rgb[2];
      d[i + 3] = a;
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
  return { cssW, cssH, w: Math.round(cssW * dpr), h: Math.round(cssH * dpr), dpr };
}

function renderPreview() {
  if (!imageReady || !channels.length) return;
  const { cssW, cssH, w, h } = previewSize();
  const labels = computeLabels(w, h, Math.round((cleanupRadius * w) / srcImg.naturalWidth));

  // recount coverage from the real (cleaned) labels
  const counts = new Array(channels.length).fill(0);
  for (let p = 0; p < labels.length; p++) counts[labels[p]]++;
  channels.forEach((ch, i) => (ch.coverage = counts[i] / labels.length));
  channelList.querySelectorAll(".channel-cov").forEach((el, i) => {
    el.textContent = (channels[i].coverage * 100).toFixed(1) + "%";
  });

  const layer0 = document.getElementById("layer0");
  layer0.innerHTML = "";
  layer0.classList.add("border", "white");
  layer0.style.width = cssW + 20 + "px";
  layer0.style.height = cssH + 20 + "px";

  // nested stack so the 3D view separates the plates
  let parent = layer0;
  channels.forEach((ch, i) => {
    const rgb = inkRgb(ch);
    if (!rgb) return;
    const div = document.createElement("div");
    div.className = "image stack blending";
    div.dataset.channel = i;
    const img = document.createElement("img");
    img.src = layerCanvas(labels, w, h, i, rgb, ch.opacity).toDataURL();
    img.style.width = cssW + "px";
    img.style.height = cssH + "px";
    if (!ch.visible) div.classList.add("off");
    div.appendChild(img);
    parent.appendChild(div);
    parent = div;
  });

  dlButton.disabled = false;
  dlButton2.disabled = false;
  document.getElementById("perspectiveButton").disabled = false;
}

function process() {
  renderPreview();
}

/* ---------- downloads (original size) ---------- */

function saveCanvasAs(canvas, name) {
  return new Promise((resolve) => {
    canvas.toBlob(
      (blob) => {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = name + ".jpg";
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => {
          URL.revokeObjectURL(a.href);
          resolve();
        }, 250);
      },
      "image/jpeg",
      0.95
    );
  });
}

function fullSizeLabels() {
  const w = srcImg.naturalWidth,
    h = srcImg.naturalHeight;
  return { w, h, labels: computeLabels(w, h, cleanupRadius) };
}

// one greyscale plate per channel: black = ink, white = paper
async function downloadFiles() {
  const { w, h, labels } = fullSizeLabels();
  for (let i = 0; i < channels.length; i++) {
    const ch = channels[i];
    if (ch.ink === INK_NONE) continue;
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(w, h);
    const v = Math.round(255 - 255 * ch.opacity);
    for (let p = 0, j = 0; p < labels.length; p++, j += 4) {
      const g = labels[p] === i ? v : 255;
      img.data[j] = img.data[j + 1] = img.data[j + 2] = g;
      img.data[j + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const inkName = ch.ink === INK_ORIGINAL ? "original" : INKS[ch.ink].file;
    await saveCanvasAs(c, `${imageName}_${String(i + 1).padStart(2, "0")}_${inkName}`);
  }
}

async function downloadComposite() {
  const { w, h, labels } = fullSizeLabels();
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.globalCompositeOperation = "multiply";
  channels.forEach((ch, i) => {
    const rgb = inkRgb(ch);
    if (!rgb || !ch.visible) return;
    ctx.drawImage(layerCanvas(labels, w, h, i, rgb, ch.opacity), 0, 0);
  });
  await saveCanvasAs(out, imageName + "_composite");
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

if (window.pdfjsLib) {
  pdfjsLib.GlobalWorkerOptions.workerSrc = "lib/pdf.worker.min.js";
}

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
