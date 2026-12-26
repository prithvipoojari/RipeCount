// node --test tests/inference.test.mjs (Node 22.7+). No model or WASM files required.
import test from 'node:test';
import assert from 'node:assert/strict';
import { decode, letterbox } from '../web/inference.js';

function fixture() {
  const raw = new Float32Array(39 * 8400);
  const proto = new Float32Array(32 * 160 * 160);
  function add(index, cls, score, box, channel = 0) {
    box.forEach((value, c) => { raw[8400 * c + index] = value; });
    raw[8400 * (4 + cls) + index] = score;
    raw[8400 * (7 + channel) + index] = 1;
  }
  return { raw, proto, add };
}

test('portrait and landscape boxes map to original pixels after padding', () => {
  const { raw, proto, add } = fixture();
  proto.fill(1);
  add(0, 1, 0.8, [200, 250, 180, 160]);
  assert.deepEqual(decode(raw, proto, letterbox(720, 960))[0].box, [45, 255, 315, 495]);
  assert.deepEqual(decode(raw, proto, letterbox(960, 720))[0].box, [165, 135, 435, 375]);
});

test('suppress duplicate fruit across grades, preserve lower IoU neighbors and filter scores', () => {
  const { raw, proto, add } = fixture();
  proto.fill(1);
  add(0, 0, 0.6, [200, 200, 100, 100]);
  add(1, 1, 0.9, [201, 201, 100, 100]);
  add(2, 2, 0.7, [225, 200, 100, 100]);
  add(3, 0, 0.34, [500, 500, 100, 100]);
  const rows = decode(raw, proto, letterbox(640, 640));
  assert.deepEqual(rows.map(r => r.cls), [1, 2]);
});

test('do not count empty masks, and attach disconnected regions to the same fruit', () => {
  const { raw, proto, add } = fixture();
  add(0, 0, 0.9, [400, 400, 60, 60]);
  add(1, 2, 0.7, [100, 100, 160, 160], 1);
  assert.deepEqual(decode(raw, proto, letterbox(640, 640)), []);
  const channel = proto.subarray(160 * 160, 2 * 160 * 160);
  channel.fill(-1);
  for (let row = 10; row < 20; row++) {
    channel.fill(1, row * 160 + 9, row * 160 + 14);
    channel.fill(1, row * 160 + 30, row * 160 + 40);
  }
  const rows = decode(raw, proto, letterbox(640, 640));
  assert.equal(rows.length, 1);
  assert.equal(rows[0].cls, 2);
  assert.equal(rows[0].polygons.length, 2);
  assert.equal(rows[0].polygon, rows[0].polygons[0]);
  assert.ok(rows[0].polygon[0] > 100);
  assert.ok(rows[0].polygons[1][0] < 100);
});
