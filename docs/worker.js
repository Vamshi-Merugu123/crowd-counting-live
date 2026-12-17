/* One model in a background thread, so the video stays smooth. The page starts this file twice:
   once for the crowd model (the trained CSRNet) and once for the person detector (YOLOX-tiny).
   Nothing is sent to a server: frames come in from the page and only numbers go back. */
importScripts("vendor/ort.wasm.min.js");

const CROWD_SIZE = 512, PERSON_SIZE = 416;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const PERSON_SCORE = 0.3, OVERLAP = 0.5;

ort.env.wasm.wasmPaths = new URL("vendor/", self.location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let role, model, canvas, context;

async function download(url, onProgress) {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`Could not download ${url} (${reply.status})`);
  const reader = reply.body.getReader(), parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); size += value.length; onProgress(size);
  }
  const all = new Uint8Array(size);
  let at = 0;
  for (const part of parts) { all.set(part, at); at += part.length; }
  return all;
}

async function load(which) {
  role = which;
  const url = role === "crowd" ? "models/csrnet.onnx" : "models/yolox_tiny.onnx";
  const bytes = await download(url, size => postMessage({ type: "progress", bytes: size }));
  model = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  postMessage({ type: "ready" });
}

/* Bilinear resize with anti-aliasing, the same method Pillow uses in training.
   The browser's own scaling gives slightly different pixels and therefore different counts. */
function weights(from, to) {
  const scale = from / to, reach = Math.max(scale, 1), list = [];
  for (let i = 0; i < to; i++) {
    const centre = (i + 0.5) * scale;
    const start = Math.max(0, Math.floor(centre - reach + 0.5)), end = Math.min(from, Math.floor(centre + reach + 0.5));
    const w = [];
    let sum = 0;
    for (let x = start; x < end; x++) { const v = Math.max(0, 1 - Math.abs((x + 0.5 - centre) / reach)); w.push(v); sum += v; }
    list.push([start, w.map(v => v / sum)]);
  }
  return list;
}
function resize(rgba, w, h, W, H) {
  const across = weights(w, W), down = weights(h, H);
  const middle = new Uint8ClampedArray(W * h * 3), out = new Uint8ClampedArray(W * H * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) {
    const [start, ws] = across[x];
    let r = 0, g = 0, b = 0;
    for (let k = 0, p = (y * w + start) * 4; k < ws.length; k++, p += 4) { r += rgba[p] * ws[k]; g += rgba[p + 1] * ws[k]; b += rgba[p + 2] * ws[k]; }
    const q = (y * W + x) * 3; middle[q] = r; middle[q + 1] = g; middle[q + 2] = b;
  }
  for (let y = 0; y < H; y++) {
    const [start, ws] = down[y];
    for (let x = 0; x < W * 3; x++) {
      let v = 0;
      for (let k = 0, p = start * W * 3 + x; k < ws.length; k++, p += W * 3) v += middle[p] * ws[k];
      out[y * W * 3 + x] = v;
    }
  }
  return out;
}

async function countCrowd(image) {
  const n = CROWD_SIZE, rgb = resize(image.data, image.width, image.height, n, n), input = new Float32Array(3 * n * n);
  for (let i = 0; i < n * n; i++) for (let c = 0; c < 3; c++) input[c * n * n + i] = (rgb[i * 3 + c] / 255 - MEAN[c]) / STD[c];
  const { density } = await model.run({ image: new ort.Tensor("float32", input, [1, 3, n, n]) });
  const map = Float32Array.from(density.data);
  return { count: map.reduce((a, b) => a + b, 0), map };
}

async function findPeople(image) {
  const n = PERSON_SIZE, ratio = Math.min(n / image.width, n / image.height);
  const w = Math.round(image.width * ratio), h = Math.round(image.height * ratio);
  const rgb = resize(image.data, image.width, image.height, w, h), input = new Float32Array(3 * n * n).fill(114);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++)
    input[c * n * n + y * n + x] = rgb[(y * w + x) * 3 + 2 - c];           // YOLOX expects BGR, 0-255
  const out = (await model.run({ images: new ort.Tensor("float32", input, [1, 3, n, n]) })).output.data;
  const found = [];
  let row = 0;
  for (const step of [8, 16, 32]) for (let gy = 0; gy < n / step; gy++) for (let gx = 0; gx < n / step; gx++, row++) {
    const p = row * 85, score = out[p + 4] * out[p + 5];                    // column 5 is the "person" class
    if (score < PERSON_SCORE) continue;
    const bw = Math.exp(out[p + 2]) * step, bh = Math.exp(out[p + 3]) * step;
    found.push({ score, x: (out[p] + gx) * step - bw / 2, y: (out[p + 1] + gy) * step - bh / 2, w: bw, h: bh });
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of found) if (kept.every(k => overlap(k, box) <= OVERLAP)) kept.push(box);
  // Positions as fractions of the picture, so the page can draw them at any size.
  return { count: kept.length, boxes: kept.map(b => ({ x: b.x / w, y: b.y / h, w: b.w / w, h: b.h / h })) };
}
function overlap(a, b) {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (w <= 0 || h <= 0) return 0;
  return w * h / (a.w * a.h + b.w * b.h - w * h);
}

function pixels(bitmap) {
  if (!canvas) { canvas = new OffscreenCanvas(1, 1); context = canvas.getContext("2d", { willReadFrequently: true }); }
  canvas.width = bitmap.width; canvas.height = bitmap.height;
  context.drawImage(bitmap, 0, 0);
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") { await load(data.role); return; }
    const start = performance.now(), image = pixels(data.bitmap);
    const found = role === "crowd" ? await countCrowd(image) : await findPeople(image);
    // The frame goes back too, so the page can show boxes on the exact picture they belong to.
    postMessage({ type: "result", id: data.id, ms: performance.now() - start, bitmap: data.bitmap, ...found }, [data.bitmap]);
  } catch (error) { postMessage({ type: "error", message: error.message }); }
};
