// YOLO11n-seg, fixed 640px ONNX export. All photo processing stays in this worker.
const SIZE = 640;
const MASK = 160;
const CHANNELS = 32;
const ANCHORS = 8400;
const CONFIDENCE = 0.35;
const NMS_IOU = 0.70;

async function loadModel() {
  const ort = await import('./ort/ort.wasm.min.mjs');
  // Single-threaded WASM also works on hosts without cross-origin isolation.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
  const session = await ort.InferenceSession.create(new URL('./tomato.onnx', import.meta.url).href, {
    executionProviders: ['wasm'],
  });
  return { ort, session };
}

export function letterbox(width, height) {
  const ratio = SIZE / Math.max(width, height);
  const w = Math.max(1, Math.round(width * ratio));
  const h = Math.max(1, Math.round(height * ratio));
  const left = Math.floor((SIZE - w) / 2);
  const top = Math.floor((SIZE - h) / 2);
  return {
    w, h, left, top,
    x: value => Math.max(0, Math.min(width, (value - left) * width / w)),
    y: value => Math.max(0, Math.min(height, (value - top) * height / h)),
  };
}

function preprocess(bitmap, frame) {
  const canvas = new OffscreenCanvas(SIZE, SIZE);
  const ctx = canvas.getContext('2d', { alpha: false });
  ctx.fillStyle = '#727272'; // Letterbox padding value 114.
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.drawImage(bitmap, frame.left, frame.top, frame.w, frame.h);
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const pixels = SIZE * SIZE;
  const input = new Float32Array(3 * pixels);
  for (let i = 0; i < pixels; i++) {
    input[i] = rgba[4 * i] / 255;
    input[i + pixels] = rgba[4 * i + 1] / 255;
    input[i + 2 * pixels] = rgba[4 * i + 2] / 255;
  }
  return input;
}

function overlaps([x1, y1, x2, y2], [a1, b1, a2, b2]) {
  const w = Math.min(x2, a2) - Math.max(x1, a1);
  const h = Math.min(y2, b2) - Math.max(y1, b1);
  if (w <= 0 || h <= 0) return false;
  const union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - w * h;
  return w * h > NMS_IOU * union;
}

function suppress(raw) {
  // The first seven channels are center x/y, width/height, and three class scores.
  const candidates = [];
  for (let i = 0; i < ANCHORS; i++) {
    let cls = 0;
    for (let j = 1; j < 3; j++) {
      if (raw[(4 + j) * ANCHORS + i] > raw[(4 + cls) * ANCHORS + i]) cls = j;
    }
    const score = raw[(4 + cls) * ANCHORS + i];
    // Lower scoring candidates cannot suppress a higher scoring one.
    if (!(score >= CONFIDENCE)) continue;
    const x = raw[i], y = raw[ANCHORS + i];
    const dx = raw[2 * ANCHORS + i] / 2, dy = raw[3 * ANCHORS + i] / 2;
    candidates.push({ i, cls, score, box: [x - dx, y - dy, x + dx, y + dy] });
  }
  const kept = [];
  for (const candidate of candidates.sort((a, b) => b.score - a.score)) {
    if (!kept.some(other => overlaps(candidate.box, other.box))) kept.push(candidate);
    if (kept.length === 300) break;
  }
  return kept;
}

// A prototype map is 1/4 of the network input. Sample at pixel centers, as in
// bilinear upsampling with align_corners=false, then threshold the logits at 0.
const samples = Array.from({ length: SIZE }, (_, p) => {
  const v = Math.max(0, Math.min(MASK - 1, (p + 0.5) * MASK / SIZE - 0.5));
  return { lo: Math.floor(v), hi: Math.ceil(v), t: v - Math.floor(v) };
});

function instanceMask(raw, proto, index, x, y, w, h) {
  // Combine just the portion of each prototype needed by this detection.
  const x0 = samples[x].lo, x1 = samples[x + w - 1].hi;
  const y0 = samples[y].lo, y1 = samples[y + h - 1].hi;
  const logits = new Float32Array(MASK * MASK);
  for (let c = 0; c < CHANNELS; c++) {
    const weight = raw[(7 + c) * ANCHORS + index];
    const channel = c * MASK * MASK;
    for (let row = y0; row <= y1; row++) {
      const end = row * MASK + x1;
      for (let p = row * MASK + x0; p <= end; p++) logits[p] += weight * proto[channel + p];
    }
  }
  const mask = new Uint8Array(w * h);
  for (let row = 0; row < h; row++) {
    const v = samples[y + row];
    const a = v.lo * MASK, b = v.hi * MASK;
    for (let col = 0; col < w; col++) {
      const u = samples[x + col];
      const top = logits[a + u.lo] * (1 - u.t) + logits[a + u.hi] * u.t;
      const bottom = logits[b + u.lo] * (1 - u.t) + logits[b + u.hi] * u.t;
      mask[row * w + col] = top * (1 - v.t) + bottom * v.t > 0;
    }
  }
  return mask;
}

// Trace exposed pixel edges clockwise. Each bit represents an outgoing edge
// (right, down, left, up). Counterclockwise rings are holes, not extra fruit.
function contours(mask, x, y, w, h, frame) {
  const stride = w + 1;
  const edges = new Uint8Array(stride * (h + 1));
  for (let row = 0; row < h; row++) {
    for (let col = 0; col < w; col++) {
      const i = row * w + col;
      if (!mask[i]) continue;
      const p = row * stride + col;
      if (!row || !mask[i - w]) edges[p] |= 1;
      if (col === w - 1 || !mask[i + 1]) edges[p + 1] |= 2;
      if (row === h - 1 || !mask[i + w]) edges[p + stride + 1] |= 4;
      if (!col || !mask[i - 1]) edges[p + stride] |= 8;
    }
  }

  const steps = [1, stride, -1, -stride];
  const rings = [];
  for (let start = 0; start < edges.length; start++) {
    while (edges[start]) {
      let p = start, dir = 0, area = 0;
      const points = [];
      do {
        // At diagonally touching pixels turn right to preserve separate rings.
        while (!(edges[p] & (1 << dir))) dir = (dir + 3) % 4;
        edges[p] &= ~(1 << dir);
        const q = p + steps[dir];
        const px = p % stride, py = Math.floor(p / stride);
        const qx = q % stride, qy = Math.floor(q / stride);
        area += px * qy - py * qx;
        // Edge midpoints soften the staircase. Drop intermediate collinear points.
        const mx = (px + qx) / 2, my = (py + qy) / 2;
        const n = points.length;
        if (n >= 4) {
          const dx = points[n - 2] - points[n - 4], dy = points[n - 1] - points[n - 3];
          if (dx * (my - points[n - 1]) === dy * (mx - points[n - 2])) points.length -= 2;
        }
        points.push(mx, my);
        p = q;
        dir = (dir + 1) % 4;
      } while (p !== start);
      if (area <= 0) continue;
      for (let i = 0; i < points.length; i += 2) {
        points[i] = frame.x(x + points[i]);
        points[i + 1] = frame.y(y + points[i + 1]);
      }
      rings.push({ area, points });
    }
  }
  return rings.sort((a, b) => b.area - a.area).map(ring => ring.points);
}

export function decode(raw, proto, frame) {
  if (raw.length !== (7 + CHANNELS) * ANCHORS || proto.length !== CHANNELS * MASK * MASK) {
    throw new Error('Unexpected model output dimensions.');
  }
  const detections = [];
  for (const { i, cls, score, box: [x1, y1, x2, y2] } of suppress(raw)) {
    const x = Math.max(frame.left, Math.ceil(x1)), y = Math.max(frame.top, Math.ceil(y1));
    const w = Math.min(frame.left + frame.w, Math.ceil(x2)) - x;
    const h = Math.min(frame.top + frame.h, Math.ceil(y2)) - y;
    if (w <= 0 || h <= 0) continue;
    const mask = instanceMask(raw, proto, i, x, y, w, h);
    const polygons = contours(mask, x, y, w, h, frame);
    if (!polygons.length) continue;
    detections.push({
      cls, score, box: [frame.x(x1), frame.y(y1), frame.x(x2), frame.y(y2)],
      polygon: polygons[0], polygons,
    });
  }
  return detections;
}

let model;
async function analyze({ data: { id, bitmap } }) {
  try {
    model ??= loadModel().catch(error => {
      model = undefined;
      throw error;
    });
    const { ort, session } = await model;
    const start = performance.now();
    const frame = letterbox(bitmap.width, bitmap.height);
    const input = new ort.Tensor('float32', preprocess(bitmap, frame), [1, 3, SIZE, SIZE]);
    const { output0, output1 } = await session.run({ images: input });
    const detections = decode(output0.data, output1.data, frame);
    self.postMessage({ id, detections, ms: performance.now() - start });
  } catch (error) {
    self.postMessage({ id, error: String(error?.message || error) });
  } finally {
    bitmap.close();
  }
}

if (typeof self !== 'undefined') self.onmessage = analyze;
