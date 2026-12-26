// With web/dist served locally, run node web/smoke.mjs [demo URL].
import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const root = fileURLToPath(new URL('.', import.meta.url));
const output = join(root, 'test-output');
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  headless: true,
});
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const el = selector => page.locator(selector);
  async function checkResults(label) {
    await el('#exportBtn:enabled, #error:visible').first().waitFor({ timeout: 90000 });
    assert.equal(await el('#error').isVisible(), false, await el('#error').innerText());
    assert.equal(await el('#busy').isVisible(), false);
    const total = Number(await el('#total').innerText());
    const counts = (await el('.grade strong').allTextContents()).map(Number);
    assert.equal(counts.length, 3);
    assert.ok(total > 0, label);
    assert.equal(counts.reduce((a, b) => a + b), total);
    assert.equal(await el('#markers .pin').count(), total);
    assert.ok(await el('#masks path').count() >= total);
    console.log(label, total, counts);
    return total;
  }
  async function capture(name) {
    await page.evaluate(() => document.fonts.ready);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.screenshot({ path: join(output, name + '.png'), fullPage: true, animations: 'disabled' });
  }
  await page.goto(process.argv[2] || 'http://127.0.0.1:4173/');
  await checkResults('Sample 1');
  await capture('desktop');
  await el('.grade').first().click();
  assert.ok(await el('.pin.dim').count() > 0);
  await el('.grade').first().click();
  assert.equal(await el('.pin.dim').count(), 0);
  for (const name of ['how', 'benchmark', 'credits']) {
    await el('[data-dialog="' + name + '"]').first().click();
    await el('#details[open] #detailTitle').waitFor();
    await el('#close').click();
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await capture('mobile');
  await page.setViewportSize({ width: 1440, height: 960 });
  await el('#markers .pin').first().press('Enter');
  await el('#inspection').waitFor();
  await el('#original').click();
  await el('#viewer.plain').waitFor();
  await el('#detected').click();
  await el('#viewer:not(.plain)').waitFor();
  await el('#expandBtn').click();
  await el('#viewer.expanded').waitFor();
  await page.keyboard.press('Escape');
  await el('#viewer:not(.expanded)').waitFor();
  const heading = await el('h1').innerText();
  await el('#lang').selectOption('es');
  assert.notEqual(await el('h1').innerText(), heading);
  await el('#lang').selectOption('en');
  assert.equal(await el('h1').innerText(), heading);

  const samples = el('#samples button');
  assert.equal(await samples.count(), 5);
  for (let i = 1; i < 5; i++) {
    await samples.nth(i).click();
    await checkResults('Sample ' + (i + 1));
  }
  const network = [];
  page.on('request', request => {
    if (/^https?:/.test(request.url())) network.push(request.method() + ' ' + request.url());
  });
  await el('#file').setInputFiles({ name: 'bad.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('invalid') });
  await el('#error').waitFor();
  await el('#file').setInputFiles(join(root, 'dist', 'samples', 'IMG_1287.jpg'));
  await el('#error').waitFor({ state: 'hidden' });
  const total = await checkResults('Uploaded photo');
  assert.ok(await el('#photoCanvas').evaluate(canvas => canvas.height > canvas.width));
  for (const format of ['png', 'csv', 'json']) {
    await el('#exportBtn').click();
    const pending = page.waitForEvent('download');
    await el('[data-download="' + format + '"]').click();
    const download = await pending;
    const data = await readFile(await download.path());
    assert.ok(download.suggestedFilename().endsWith('.' + format));
    if (format === 'png') assert.equal(data.readUInt32BE(), 0x89504e47);
    if (format === 'csv') assert.equal(data.toString().trim().split('\n').length, total + 1);
    if (format === 'json') assert.ok(JSON.parse(data.toString()));
  }
  assert.deepEqual(network, [], 'Photos and results should stay on device');
  assert.deepEqual(errors, []);
  console.log('Smoke test passed. Screenshots saved in', output);
} finally {
  await browser.close();
}
