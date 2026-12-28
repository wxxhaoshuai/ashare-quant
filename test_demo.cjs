/* Isolated, file-only browser test. Pass --screenshots to refresh README images. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const dir = path.join(__dirname, 'docs', 'screenshots');
const chrome =
  process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
async function main() {
  const browser = await chromium.launch({
    executablePath: fs.existsSync(chrome) ? chrome : undefined,
    headless: true,
    args: ['--disable-background-networking', '--disable-default-apps', '--no-first-run'],
  });
  try {
    const errors = [];
    const page = await browser.newPage({
      viewport: { width: 1392, height: 950 },
      locale: 'zh-CN',
      offline: true,
    });
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text());
    });
    page.on('request', (r) => {
      if (/^https?:/.test(r.url())) errors.push('External request');
    });
    page.setDefaultTimeout(4500);
    const $ = (s) => page.locator(s);
    const shot = async (name) => {
      await page.mouse.move(2, 2);
      await page.evaluate(() => document.fonts.ready);
      if (process.argv.includes('--screenshots')) {
        fs.mkdirSync(dir, { recursive: true });
        await page.screenshot({ path: path.join(dir, name + '.png'), animations: 'disabled' });
      }
    };
    const check = async () => {
      assert.deepEqual(errors, []);
      assert.ok(!/NaN|undefined|Infinity/.test(await $('body').innerText()));
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    };
    const file = process.env.DEMO_HTML || path.join(__dirname, 'demo', 'index.html');
    await page.goto(pathToFileURL(path.resolve(file)).href);
    await check();
    await $('#app').waitFor();
    assert.equal(await $('#body tr').count(), 20);
    await shot('overview');
    await $('[data-mode="dd"]').click();
    assert.equal(await $('.trend h2').textContent(), '滚动回撤');
    await $('[data-mode="return"]').click();
    await $('#chart').hover();
    await $('#tip').waitFor();
    await $('[data-view="scores"]').click();
    assert.equal(await $('#body tr').count(), 36);
    await shot('scores');
    await $('[data-arm="defensive"]').click();
    assert.match(await $('#stats').innerText(), /49\.00%/);
    await $('#search').fill('d001');
    assert.equal(await $('#body tr').count(), 1);
    await $('#search').fill('无记录');
    assert.match(await $('#body').innerText(), /没有匹配/);
    await $('[data-arm="combined"]').click();
    await $('[data-view="ledger"]').click();
    await $('#timeline').press('Home');
    await $('[data-table="orders"]').click();
    assert.match(await $('#body').innerText(), /待撮合/);
    await $('#next').click();
    assert.match(await $('#body').innerText(), /部分成交/);
    await $('#next').click();
    await $('[data-table="holdings"]').click();
    assert.equal(await $('#body tr:first-child td:nth-child(4)').innerText(), '0');
    await $('#body .link').first().click();
    await $('#modal').waitFor();
    assert.equal(await $('#modal tbody tr').count(), 2);
    await shot('fills');
    await $('#close').click();
    await $('#end').click();
    assert.ok(Number(await $('#body tr:first-child td:nth-child(4)').innerText()) > 0);
    await $('[data-table="trades"]').click();
    const n = await $('#body tr').count();
    const dl = page.waitForEvent('download');
    await $('#export').click();
    const download = await dl;
    const csv = fs.readFileSync(await download.path(), 'utf8');
    assert.equal(csv.split('\r\n').length, n + 1);
    assert.ok(csv.includes('总费用'));
    await $('#play').click();
    await page.waitForFunction(
      () =>
        Number(document.querySelector('#timeline').value) > 0 &&
        Number(document.querySelector('#timeline').value) < 104,
    );
    await $('#play').click();
    await $('#end').click();
    await check();
    for (const width of [1024, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 844 });
      for (const view of ['overview', 'ledger', 'scores']) {
        await $('[data-view="' + view + '"]').click();
        await check();
        if (width === 390 && view === 'overview') await shot('mobile');
      }
    }
    await $('#help').click();
    await $('#modal').waitFor();
    await check();
    console.log(
      'Offline demo OK: 5 widths, 3 screens, T+1, playback, search, details, CSV, zero HTTP.',
    );
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
