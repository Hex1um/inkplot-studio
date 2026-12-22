const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHROMIUM ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM } : {}) });
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 980 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push('[console] ' + m.text()); });
  page.on('pageerror', (e) => errors.push('[pageerror] ' + e.message));
  page.on('requestfailed', (r) => errors.push('[reqfail] ' + r.url() + ' ' + (r.failure() || {}).errorText));
  const routes = process.argv.slice(2).length ? process.argv.slice(2) : ['dashboard', 'samples', 'studio', 'vector', 'camera', 'plot', 'models'];
  for (const r of routes) {
    await page.goto('http://127.0.0.1:8765/#/' + r, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1400);
    const out = path.join(__dirname, '..', 'data', `ui_${r}.png`);
    await page.screenshot({ path: out, fullPage: true });
    console.log('shot', r, await page.title(), 'view children', await page.locator('#view > *').count());
  }
  console.log('ERRORS', errors.length);
  errors.slice(0, 20).forEach((e) => console.log(e));
  await browser.close();
})();
