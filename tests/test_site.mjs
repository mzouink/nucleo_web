// Scripted run of the site in headless Chrome. Usage: node test_site.mjs "<query>" out.png
import puppeteer from "puppeteer-core";
const q = process.argv[2] || "ep=wasm&auto=run", shot = process.argv[3] || "site.png";
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: "new", args: ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--ignore-gpu-blocklist"], protocolTimeout: 1800_000 });
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 900, deviceScaleFactor: 1 });
page.on("console", m => { if (m.type() === "error" || m.type() === "warning") console.log("CONSOLE", m.type(), m.text().slice(0, 400)); });
page.on("pageerror", e => console.log("PAGEERROR", String(e).slice(0, 1500)));
await page.goto(`http://localhost:${process.env.PORT || 8765}/index.html?${q}`);
await page.waitForFunction("window.APP_DONE || window.APP_ERROR || /Error/.test(document.getElementById('status').textContent)", { timeout: 1800_000, polling: 1000 });
const info = await page.evaluate("({err: window.APP_ERROR || null, status: document.getElementById('status').textContent, env: document.getElementById('env').textContent, hist: window.APP ? window.APP.S.hist : null, dz: window.APP ? window.APP.S.dz : null})");
console.log(JSON.stringify(info, null, 1));
await new Promise(r => setTimeout(r, 1500));
await page.screenshot({ path: shot, fullPage: true });
await browser.close();
