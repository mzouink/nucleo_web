// Check site/metrics.js: TM-score of saved predictions against the values US-align gives, and score the PyTorch reference.
// node check_metrics.mjs [dir with *.pdb predictions numbered like the reference]  (needs USalign on PATH for the comparison)
import fs from "fs"; import path from "path"; import { execFileSync } from "child_process"; import { fileURLToPath, pathToFileURL } from "url";
const here = path.dirname(fileURLToPath(import.meta.url)), tmp = path.join(here, "node_modules", ".metrics.mjs");
fs.mkdirSync(path.dirname(tmp), { recursive: true }); fs.copyFileSync(path.join(here, "../site/metrics.js"), tmp);
const M = await import(pathToFileURL(tmp));
const tj = path.join(here, "../site/targets/9EBP/target.json"), t = JSON.parse(fs.readFileSync(tj));
const Q = Float32Array.from(t.gt_coords), pairs = M.lddtPairs(Q, t.gt_res);
const c1 = t.gt_idx.map((i, k) => (t.atoms[i][0] === "C1'" ? k : -1)).filter(k => k >= 0), L = c1.length;
const pick = (X, ks) => { const o = new Float32Array(3 * ks.length); ks.forEach((k, j) => o.set(X.subarray(3 * k, 3 * k + 3), 3 * j)); return o; };
const Qc = pick(Q, c1);
const scoreOf = x => { const P = new Float32Array(3 * t.gt_idx.length); t.gt_idx.forEach((i, k) => P.set(x.subarray(3 * i, 3 * i + 3), 3 * k)); return { tm: M.tmScore(pick(P, c1), Qc, L).tm, lddt: M.lddt(P, pairs) }; };
const nat = scoreOf(Float32Array.from(t.ref_coords));
console.log("pairs", pairs.D.length, "L", L, "PyTorch reference:", nat);
if (process.argv.includes("--write")) { t.ref_tm = +nat.tm.toFixed(4); t.ref_lddt = +nat.lddt.toFixed(4); fs.writeFileSync(tj, JSON.stringify(t)); }
const dir = process.argv[2];
if (dir && !dir.startsWith("--")) {
  let worst = 0, n = 0;
  for (const f of fs.readdirSync(dir).filter(f => f.endsWith(".pdb")).sort()) {
    const at = new Map(); // (resnum + 1, name) -> xyz ; files carry reference numbering
    for (const l of fs.readFileSync(path.join(dir, f), "utf8").split("\n")) if (l.startsWith("ATOM")) at.set((+l.slice(22, 26) + 1) + l.slice(12, 16).trim(), [+l.slice(30, 38), +l.slice(38, 46), +l.slice(46, 54)]);
    const x = new Float32Array(3 * t.atoms.length); t.atoms.forEach((a, i) => { const v = at.get(a[2] + a[0]); if (v) x.set(v, 3 * i); });
    const s = scoreOf(x); let us = 0;
    for (const mode of ["6", "2"]) { const o = execFileSync("USalign", [path.join(dir, f), process.argv[3], "-TMscore", mode, "-atom", " C1'", "-mol", "RNA"]).toString(); us = Math.max(us, +o.match(/TM-score= ([\d.]+) \(normalized by length of Structure_2/)[1]); }
    worst = Math.max(worst, Math.abs(us - s.tm)); n++;
    if (Math.abs(us - s.tm) > 0.002) console.log("DIFF", f, "js", s.tm.toFixed(4), "usalign", us);
  }
  console.log(n, "files; largest |js - USalign| TM difference", worst.toFixed(5));
}
