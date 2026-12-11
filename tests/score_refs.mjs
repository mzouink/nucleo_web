// Score each target's PyTorch reference against its experimental structure with site/metrics.js (the numbers behind the
// dashed lines), write them into targets/<id>/target.json and rebuild targets/index.json.  node score_refs.mjs [site dir]
import fs from "fs"; import path from "path"; import { fileURLToPath, pathToFileURL } from "url";
const here = path.dirname(fileURLToPath(import.meta.url)), site = path.resolve(process.argv[2] || path.join(here, "../site"));
const tmp = path.join(here, "node_modules", ".metrics.mjs"); fs.mkdirSync(path.dirname(tmp), { recursive: true }); fs.copyFileSync(path.join(site, "metrics.js"), tmp);
const M = await import(pathToFileURL(tmp));
const pick = (X, ks) => { const o = new Float32Array(3 * ks.length); ks.forEach((k, j) => o.set(X.subarray(3 * k, 3 * k + 3), 3 * j)); return o; };
const index = [];
for (const id of fs.readdirSync(path.join(site, "targets")).filter(d => fs.existsSync(path.join(site, "targets", d, "target.json")) && fs.existsSync(path.join(site, "targets", d, "confidence_q6.json")))) {
  const tj = path.join(site, "targets", id, "target.json"), t = JSON.parse(fs.readFileSync(tj));
  const Q = Float32Array.from(t.gt_coords), pairs = M.lddtPairs(Q, t.gt_res), x = Float32Array.from(t.ref_coords);
  const c1 = t.gt_idx.map((i, k) => (t.atoms[i][0] === "C1'" ? k : -1)).filter(k => k >= 0), Qc = pick(Q, c1);
  let best = null;
  for (const idx of [t.gt_idx, ...(t.gt_perms || [])]) { const P = pick(x, idx), tm = M.tmScore(pick(P, c1), Qc, c1.length).tm; if (!best || tm > best.tm) best = { tm, lddt: M.lddt(P, pairs) }; }
  t.ref_tm = +best.tm.toFixed(4); t.ref_lddt = +best.lddt.toFixed(4); fs.writeFileSync(tj, JSON.stringify(t));
  const nt = t.chains.reduce((a, b) => a + b, 0);
  index.push({ id, nt, chains: t.chains.length, atoms: t.atoms.length, ref_plddt: t.ref_plddt, ref_tm: t.ref_tm, ref_lddt: t.ref_lddt, gt_nt: c1.length });
  console.log(id.padEnd(9), String(nt).padStart(4), "nt | PyTorch reference: pLDDT", t.ref_plddt, "TM", t.ref_tm, "lDDT", t.ref_lddt, "| experiment", c1.length, "nt");
}
index.sort((a, b) => a.nt - b.nt || a.id.localeCompare(b.id));
fs.writeFileSync(path.join(site, "targets", "index.json"), JSON.stringify(index));
