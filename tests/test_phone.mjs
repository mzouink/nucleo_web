import puppeteer, { KnownDevices } from "puppeteer-core";
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: "new", args: ["--no-sandbox"] });
for (const [id, dev] of [["9EBP", "iPhone 13"], ["9NAM", "Pixel 5"], ["9G4P", "iPhone 13"]]) {
  const page = await browser.newPage(); await page.emulate(KnownDevices[dev]);
  const reqs = []; page.on("request", r => reqs.push(r.url()));
  page.on("pageerror", e => console.log("PAGEERROR", String(e).slice(0, 500)));
  page.on("console", m => { if (m.type() === "error") console.log("CONSOLE", m.text().slice(0, 300)); });
  await page.goto(`http://localhost:8765/index.html${id === "9EBP" ? "" : "?t=" + id}`);
  await page.waitForFunction("/Pre-computed|No pre-computed|Error/.test(document.getElementById('status').textContent)", { timeout: 60000 });
  await page.click("#tl-prev"); await page.click("#tl-prev");
  const info = await page.evaluate(`({ status: status.textContent, warn: getComputedStyle(warn).display, env: env.textContent, lab: document.getElementById('tl-lab').textContent, rows: hist.tBodies[0].rows.length, btn: [...document.querySelectorAll('.controls button')].map(b => b.disabled), overflow: document.documentElement.scrollWidth - innerWidth })`);
  console.log(id, dev, JSON.stringify(info), "weights/onnx requests:", reqs.filter(u => /\.bin\.gz|onnx|\.wasm/.test(u) && !/features/.test(u)).length);
  await page.screenshot({ path: `/tmp/claude-64130/s/864636067173/scratchpad/phone_${id}.png`, fullPage: true });
  await page.close();
}
await browser.close();
