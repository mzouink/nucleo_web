// Computes the run shown to phones (site/app.js, DEMO) for every target, in headless Chrome against a local server.
// Usage: node make_demo.mjs <site dir> [id ...]      (PORT, default 8765; weights W, default q8; models from MODELS, default models/)
import puppeteer from "puppeteer-core";
import fs from "node:fs";
import zlib from "node:zlib";
const site = process.argv[2], W = process.env.W || "q8";
const ids = process.argv.length > 3 ? process.argv.slice(3) : JSON.parse(fs.readFileSync(`${site}/targets/index.json`)).map(t => t.id);
const auto = ["run", ...Array(4).fill("recycle"), ...Array(5).fill("steps")].join(",");
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome", headless: "new", args: ["--no-sandbox"], protocolTimeout: 3600_000 });
for (const id of ids) {
  const page = await browser.newPage();
  page.on("pageerror", e => console.log("PAGEERROR", String(e).slice(0, 500)));
  await page.goto(`http://localhost:${process.env.PORT || 8765}/index.html?ep=wasm&demo=0&w=${W}&t=${id}&models=${process.env.MODELS || "models/"}&auto=${auto}`);
  await page.waitForFunction("window.APP_DONE || window.APP_ERROR", { timeout: 3600_000, polling: 1000 });
  const d = await page.evaluate(`(() => { if (window.APP_ERROR) return { err: window.APP_ERROR };
    const { S, snaps } = window.APP, r = (a, k) => Array.from(a, v => Math.round(v * k) / k);
    return { hist: S.hist, dz: S.dz, traj: S.traj, znorm: r(S.nrm, 1), pae: r(S.pae, 10), snaps: snaps.map(s => ({ x: r(s.x, 100), pl: r(s.pl, 10) })) }; })()`);
  await page.close();
  if (d.err || d.hist.length !== 10) { console.log(id, "FAILED", d.err); process.exitCode = 1; continue; }
  const out = `${site}/targets/${id}/demo.json.gz`;
  fs.writeFileSync(out, zlib.gzipSync(JSON.stringify({ weights: W === "q8" ? "8-bit" : W === "q6" ? "6-bit" : W, ...d }), { level: 9 }));
  const h = d.hist[9];
  console.log(id, `${(fs.statSync(out).size / 1e3).toFixed(0)} kB`, `final: ${h.recycles} rec ${h.steps} steps pLDDT ${h.plddt.toFixed(1)} TM ${h.tm.toFixed(3)} lDDT ${h.lddt.toFixed(3)}`);
}
await browser.close();
