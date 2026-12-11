import { fit, apply, tmScore, lddtPairs, lddt } from "./metrics.js";
// Nucleo in the browser: trunk recycle, diffusion step and confidence as three ONNX graphs, driven from this page.
const Q = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);
const now = () => performance.now() / 1000;
const MODEL_BASE = Q.get("models") || "https://huggingface.co/zouinkhim/nucleo-onnx-web/resolve/main/";  // ?models=models/ loads the local copies
// Phones cannot hold the model (about 4 GB while loading), so they get a run computed beforehand instead. ?demo=1 / ?demo=0 forces either way.
const PHONE = !!navigator.userAgentData?.mobile || /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const DEMO = Q.get("demo") === "1" || (PHONE && Q.get("demo") !== "0");
const START_STEPS = +(Q.get("steps") || 10), STEP_INC = 10;
const STATE_NAMES = new Set(["s_prev", "z_prev", "x_noisy", "t_hat", "s_inputs", "s", "z", "pair_z", "p_lm", "c_l", "x_pred", "x_denoised", "atom_plddt", "pae", "pde"]);

// ---------- cross-origin isolation on static hosts (threads for the WebAssembly backend) ----------
if (!crossOriginIsolated && "serviceWorker" in navigator && isSecureContext && !sessionStorage.getItem("coi")) {
  try {
    await navigator.serviceWorker.register("sw.js");
    await navigator.serviceWorker.ready;
    sessionStorage.setItem("coi", "1");
    location.reload();
    await new Promise(() => {});
  } catch (e) { console.warn("service worker unavailable", e); }
}

// ---------- small helpers ----------
const status = (msg, frac) => { $("status").textContent = msg; if (frac !== undefined) $("bar").firstElementChild.style.width = (100 * frac).toFixed(1) + "%"; };
const LO = [185, 217, 212], HI = [15, 74, 67];
const ramp = t => { t = Math.max(0, Math.min(1, t)); return LO.map((l, i) => Math.round(l + (HI[i] - l) * t)); };
const rampCss = t => `rgb(${ramp(t).join(",")})`;
for (const id of ["ramp-z", "ramp-p", "ramp-p2"]) $(id).style.background = `linear-gradient(90deg, ${rampCss(0)}, ${rampCss(1)})`;
$("ramp-e").style.background = `linear-gradient(90deg, ${rampCss(1)}, ${rampCss(0)})`;
const tip = $("tip");
const showTip = (e, text) => { tip.textContent = text; tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY - 28 + "px"; };
const hideTip = () => { tip.style.display = "none"; };

function heatmap(canvas, n, value, label) {
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) { const c = ramp(value(i)); img.data.set([c[0], c[1], c[2], 255], 4 * i); }
  ctx.putImageData(img, 0, 0);
  canvas.onmousemove = e => { const r = canvas.getBoundingClientRect(); const j = Math.min(n - 1, Math.floor((e.clientX - r.left) / r.width * n)), i = Math.min(n - 1, Math.floor((e.clientY - r.top) / r.height * n)); showTip(e, label(i, j)); };
  canvas.onmouseleave = hideTip;
}

function lineChart(el, pts, o = {}) {
  const W = o.w || 300, H = o.h || 150, m = { l: 38, r: 10, t: 8, b: 26 };
  const xs = pts.map(p => p.x), ys = pts.map(p => p.y).filter(Number.isFinite);
  if (o.ref) ys.push(o.ref.y);
  let y0 = o.ymin ?? Math.min(...ys, 0), y1 = o.ymax ?? Math.max(...ys, 1e-9) * 1.08;
  if (!(y1 > y0)) y1 = y0 + 1;
  const x0 = Math.min(...xs, o.xmin ?? Infinity), x1 = Math.max(...xs, x0 + 1);
  const X = x => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r), Y = y => H - m.b - (y - y0) / (y1 - y0) * (H - m.t - m.b);
  const fmt = o.fmt || (v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)));
  let s = `<svg class="chart" width="${W}" height="${H}" role="img">`;
  const nd = o.div || 3;
  for (let k = 0; k <= nd; k++) { const v = y0 + (y1 - y0) * k / nd; s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e6e6e6"/><text x="${m.l - 6}" y="${Y(v) + 3.5}" text-anchor="end">${fmt(v)}</text>`; }
  s += `<text x="${m.l}" y="${H - 6}">${o.x0label ?? x0}</text><text x="${W - m.r}" y="${H - 6}" text-anchor="end">${o.xlabel ? o.xlabel + " " : ""}${x1}</text>`;
  const ok = pts.filter(p => Number.isFinite(p.y));
  if (o.ref) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(o.ref.y)}" y2="${Y(o.ref.y)}" stroke="#6b6b6b" stroke-width="1.5" stroke-dasharray="5 4"/><text x="${m.l + 4}" y="${Y(o.ref.y) - 5}">${o.ref.label}</text>`;
  if (ok.length > 1) s += `<polyline fill="none" stroke="#1d6b62" stroke-width="2" stroke-linejoin="round" points="${ok.map(p => X(p.x).toFixed(1) + "," + Y(p.y).toFixed(1)).join(" ")}"/>`;
  if (ok.length <= 40) for (const p of ok) s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="4" fill="#1d6b62" stroke="#fff" stroke-width="2"/>`;
  ok.forEach((p, i) => { s += `<circle class="hit" data-i="${i}" cx="${X(p.x)}" cy="${Y(p.y)}" r="${ok.length <= 40 ? 11 : 4}" fill="transparent"/>`; });
  el.innerHTML = s + "</svg>";
  el.querySelectorAll(".hit").forEach(c => { const p = ok[+c.dataset.i]; c.onmousemove = e => showTip(e, p.label || `${p.x}: ${fmt(p.y)}`); c.onmouseleave = hideTip; });
  if (!ok.length && !o.ref) el.innerHTML = `<svg class="chart" width="${W}" height="${H}"><text x="${W / 2}" y="${H / 2}" text-anchor="middle">no data yet</text></svg>`;
}

// seeded gaussian RNG (mulberry32 + Box-Muller)
let _s = 0;
const reseed = v => { _s = v >>> 0; };
const rnd = () => { _s = (_s + 0x6D2B79F5) | 0; let t = Math.imul(_s ^ (_s >>> 15), 1 | _s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const randn = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());

function noiseSchedule(n, sMax = 160, sMin = 4e-4, rho = 7, sigmaData = 16) {
  const t = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) t[i] = sigmaData * Math.pow(Math.pow(sMax, 1 / rho) + (i / n) * (Math.pow(sMin, 1 / rho) - Math.pow(sMax, 1 / rho)), rho);
  t[n] = 0; return t;
}
// AF3 Algorithm 19: centre, random rotation, random translation (in place)
function centreRandomAugment(x, nAtom) {
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < nAtom; i++) { cx += x[3 * i]; cy += x[3 * i + 1]; cz += x[3 * i + 2]; }
  cx /= nAtom; cy /= nAtom; cz /= nAtom;
  let q = [randn(), randn(), randn(), randn()]; const qn = Math.hypot(...q); q = q.map(v => v / qn);
  const R = quatToRot(q), t = [randn(), randn(), randn()];
  for (let i = 0; i < nAtom; i++) {
    const X = x[3 * i] - cx, Y = x[3 * i + 1] - cy, Z = x[3 * i + 2] - cz;
    x[3 * i] = R[0] * X + R[1] * Y + R[2] * Z + t[0]; x[3 * i + 1] = R[3] * X + R[4] * Y + R[5] * Z + t[1]; x[3 * i + 2] = R[6] * X + R[7] * Y + R[8] * Z + t[2];
  }
}
function quatToRot([w, a, b, c]) {
  return [1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w), 2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w), 2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)];
}
// largest eigenpair of a symmetric 4x4 (cyclic Jacobi)
function eigMax4(A) {
  const a = A.map(r => r.slice()), V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0; for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += a[p][q] * a[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 4; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
      for (let k = 0; k < 4; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
      for (let k = 0; k < 4; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
    }
  }
  let b = 0; for (let i = 1; i < 4; i++) if (a[i][i] > a[b][b]) b = i;
  return { val: a[b][b], vec: [V[0][b], V[1][b], V[2][b], V[3][b]] };
}
// Superpose x onto ref using the atoms in idx (Horn's quaternion method). Returns { rmsd, aligned }.
function superpose(x, ref, idx) {
  const n = idx.length, cp = [0, 0, 0], cq = [0, 0, 0];
  for (const i of idx) for (let d = 0; d < 3; d++) { cp[d] += x[3 * i + d]; cq[d] += ref[3 * i + d]; }
  for (let d = 0; d < 3; d++) { cp[d] /= n; cq[d] /= n; }
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; let G = 0;
  for (const i of idx) for (let a = 0; a < 3; a++) { const pa = x[3 * i + a] - cp[a], qa = ref[3 * i + a] - cq[a]; G += pa * pa + qa * qa; for (let b = 0; b < 3; b++) S[a][b] += pa * (ref[3 * i + b] - cq[b]); }
  const [[Sxx, Sxy, Sxz], [Syx, Syy, Syz], [Szx, Szy, Szz]] = S;
  const { val, vec } = eigMax4([[Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx], [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz], [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy], [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]]);
  const R = quatToRot(vec), out = new Float32Array(x.length);
  for (let i = 0; i < x.length / 3; i++) {
    const X = x[3 * i] - cp[0], Y = x[3 * i + 1] - cp[1], Z = x[3 * i + 2] - cp[2];
    out[3 * i] = R[0] * X + R[1] * Y + R[2] * Z + cq[0]; out[3 * i + 1] = R[3] * X + R[4] * Y + R[5] * Z + cq[1]; out[3 * i + 2] = R[6] * X + R[7] * Y + R[8] * Z + cq[2];
  }
  return { rmsd: Math.sqrt(Math.max(0, (G - 2 * val) / n)), aligned: out };
}

// ---------- backend ----------
let EP = DEMO ? "wasm" : Q.get("ep"), adapterDesc = "";
if (!EP || EP === "webgpu") {
  let ad = null;
  try { ad = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }) : null; } catch (e) { ad = null; }
  const soft = ad && /swiftshader|llvmpipe/i.test(`${ad.info?.architecture} ${ad.info?.description} ${ad.info?.device}`);
  if (ad && (!soft || EP === "webgpu")) { EP = "webgpu"; adapterDesc = [ad.info?.vendor, ad.info?.architecture].filter(Boolean).join(" "); window.__f16 = ad.features.has("shader-f16"); }
  else EP = "wasm";
}
const FP = EP === "wasm" ? "32" : (Q.get("fp") || "32");
// Weights: q6 / q8 = small download (6- or 8-bit integers, rebuilt to fp32 here); full = the fp32 (or ?fp=16) ONNX files.
const TARGETS = await (await fetch("targets/index.json")).json();
const T = TARGETS.some(t => t.id === Q.get("t")) ? Q.get("t") : "9EBP", TDIR = `targets/${T}/`;
// the unquantised graphs exist for 9EBP only; every target shares the quantised weight files
const W = Q.get("w") || (Q.get("fp") && T === "9EBP" ? "full" : "q6");
const ort = await import(EP === "webgpu" ? "./vendor/ort/ort.webgpu.min.mjs" : "./vendor/ort/ort.min.mjs");
ort.env.wasm.wasmPaths = new URL("./vendor/ort/", location.href).href;
ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 4, 16) : 1;
$("env").textContent = DEMO ? "pre-computed run" : EP === "webgpu" ? `WebGPU (${adapterDesc || "GPU"})` : `WebAssembly CPU · ${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? "s" : ""}`;
{
  // weights menu: reflects the copy in use; choosing another reloads the page with it
  const sel = $("wsel"), cur = W === "full" ? "fp" + FP : W;
  if (EP !== "webgpu") sel.querySelector('option[value="fp16"]').disabled = true;
  if (T !== "9EBP") for (const v of ["fp16", "fp32"]) sel.querySelector(`option[value="${v}"]`).disabled = true;
  const ts = $("tsel");
  ts.innerHTML = TARGETS.map(t => `<option value="${t.id}">${t.id.replace("mono", "")} · ${t.nt} nt${t.chains > 1 ? ` · ${t.chains} chains` : ""}</option>`).join("");
  ts.value = T;
  ts.onchange = () => { const u = new URL(location.href); u.searchParams.delete("auto"); u.searchParams.delete("fp"); if (ts.value === "9EBP") u.searchParams.delete("t"); else u.searchParams.set("t", ts.value); location.href = u.href; };
  sel.value = cur; sel.disabled = DEMO;
  sel.onchange = () => {
    const u = new URL(location.href), v = sel.value;
    u.searchParams.delete("w"); u.searchParams.delete("fp"); u.searchParams.delete("auto");
    if (v === "fp16" || v === "fp32") u.searchParams.set("fp", v.slice(2)); else if (v !== "q6") u.searchParams.set("w", v);
    location.href = u.href;
  };
}

async function fetchModel(name, onProgress) {
  const url = new URL(name.startsWith("targets/") ? name : MODEL_BASE + name, location.href).href;
  let cache = null;
  try { caches.delete("nucleo-web-v1"); cache = await caches.open("nucleo-web-v2");  // bump the name when the model files change
    const hit = await cache.match(url); if (hit) { onProgress(1, true); return new Uint8Array(await hit.arrayBuffer()); } } catch (e) { cache = null; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  const total = +res.headers.get("content-length") || 0, reader = res.body.getReader(), chunks = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onProgress(total ? got / total : 0, false, got); }
  const buf = new Uint8Array(got); let o = 0; for (const c of chunks) { buf.set(c, o); o += c.length; }
  if (cache) cache.put(url, new Response(buf.slice(0), { headers: { "content-type": "application/octet-stream" } })).catch(() => {});
  return buf;
}

// ---------- load ----------
const man = await (await fetch(TDIR + "features.json")).json();
const target = await (await fetch(TDIR + "target.json")).json();
const gunzip = async u8 => new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
const fbuf = (await gunzip(new Uint8Array(await (await fetch(TDIR + "features.bin.gz")).arrayBuffer()))).buffer;
const seqFlat = target.sequence.replace(/\//g, "");
const TA = { float32: Float32Array, int64: BigInt64Array, bool: Uint8Array };
const feats = {};
for (const [k, m] of Object.entries(man.features)) feats[k] = new ort.Tensor(m.dtype, new TA[m.dtype](fbuf.slice(m.offset, m.offset + m.nbytes)), m.shape);
const N = man.N_token, A = man.N_atom;
const F = (data, shape) => new ort.Tensor("float32", data, shape);
const tokOf = Array.from(feats.atom_to_token_idx.data, Number);
const atomsPerTok = new Array(N).fill(0); tokOf.forEach(t => atomsPerTok[t]++);
const c1 = target.atoms.map((a, i) => (a[0] === "C1'" ? i : -1)).filter(i => i >= 0);
const ref = Float32Array.from(target.ref_coords);
$("seq").textContent = `${target.name} · ${N} nt · ${A} atoms\n${target.sequence}`;
$("seq").style.whiteSpace = "pre-wrap";
$("t-plddt-s").textContent = `PyTorch Nucleo ${target.ref_plddt}`;
// experimental structure: gt[k] pairs with model atom gtIdx[k]
// (gt_perms: the other ways to assign identical chains; the best-scoring assignment is used)
const gtIdx = target.gt_idx, gt = Float32Array.from(target.gt_coords), gtPairs = lddtPairs(gt, target.gt_res), gtAssign = [gtIdx, ...(target.gt_perms || [])];
const gtC1 = gtIdx.map((i, k) => (target.atoms[i][0] === "C1'" ? k : -1)).filter(k => k >= 0);
const pick = (X, ks) => { const o = new Float32Array(3 * ks.length); ks.forEach((k, j) => o.set(X.subarray(3 * k, 3 * k + 3), 3 * j)); return o; };
const gtC1xyz = pick(gt, gtC1);
const onGt = x => pick(x, gtIdx);   // model coordinates in the experimental structure's atom order
const all = n => Array.from({ length: n }, (_, i) => i);
// the experimental structure placed on the PyTorch reference (C1' fit), so every structure is drawn in one frame
const gtInRefFrame = apply(fit(gtC1xyz, pick(onGt(ref), gtC1), all(gtC1.length)), gt);
function scoreVsExperiment(x) {
  let best = null;
  for (const idx of gtAssign) { const P = pick(x, idx), tm = tmScore(pick(P, gtC1), gtC1xyz, gtC1.length).tm; if (!best || tm > best.tm) best = { tm, lddt: lddt(P, gtPairs) }; }
  return best;
}
$("t-tm-s").textContent = `PyTorch Nucleo ${target.ref_tm.toFixed(2)}`; $("t-lddt-s").textContent = `PyTorch Nucleo ${target.ref_lddt.toFixed(2)}`;

const statOf = t => {
  if (!t) return "";
  if (t.type !== "float32") return t.type;
  const d = t.data; let m = 0; for (let i = 0; i < d.length; i++) m += Math.abs(d[i]);
  m /= d.length; return "|x| " + (m >= 100 ? m.toFixed(0) : m >= 1 ? m.toFixed(2) : m.toPrecision(2));
};
const OUT_SHAPES = { trunk: { s_inputs: [N, 449], s: [N, 384], z: [N, N, 128], pair_z: [N, N, 128], p_lm: [1, 55, 32, 128, 16], c_l: [A, 128] }, diffusion: { x_denoised: [1, A, 3] }, confidence: { atom_plddt: [1, A], pae: [1, N, N], pde: [1, N, N] } };
const IN_SHAPES = { s_prev: [N, 384], z_prev: [N, N, 128], x_noisy: [1, A, 3], t_hat: [1], s_inputs: [N, 449], s: [N, 384], z: [N, N, 128], pair_z: [N, N, 128], p_lm: [1, 55, 32, 128, 16], c_l: [A, 128], x_pred: [1, A, 3] };
function renderIO(g, vals = {}) {
  const row = (n, shape, t, cls) => `<tr class="${cls}"><td>${n}</td><td class="sh">[${shape.join(", ")}]</td><td class="st">${statOf(t)}</td></tr>`;
  const ins = man.graphs[g].inputs, st = ins.filter(n => STATE_NAMES.has(n)), ft = ins.filter(n => !STATE_NAMES.has(n));
  $("io-" + g).innerHTML = `<h3>Inputs</h3><table>${st.map(n => row(n, IN_SHAPES[n], vals[n], "state")).join("")}</table>` +
    `<details><summary>${ft.length} input feature${ft.length > 1 ? "s" : ""} (from the sequence)</summary><table>${ft.map(n => row(n, man.features[n].shape, feats[n], "")).join("")}</table></details>` +
    `<h3>Outputs</h3><table>${man.graphs[g].outputs.map(n => row(n, OUT_SHAPES[g][n], vals[n], "state")).join("")}</table>`;
}
["trunk", "diffusion", "confidence"].forEach(g => renderIO(g));

// Rebuild the fp32 external data of a graph from its quantised download (web_spike/build_quant.py).
function dequantise(blob, meta, local) {
  const out = new Uint8Array(meta.data_bytes);
  for (const e of meta.entries) {
    if (e.kind === "raw") { out.set((e.local ? local : blob).subarray(e.src, e.src + e.len), e.off); continue; }
    const n = e.len / 4, C = e.shape[e.axis], sc = new Float32Array(blob.slice(e.src, e.src + 4 * C).buffer);
    const q = new Int8Array(blob.buffer, blob.byteOffset + e.src + 4 * C, n), f = new Float32Array(n);
    if (e.axis === 0) { const per = n / C; for (let c = 0, i = 0; c < C; c++) { const k = sc[c]; for (let t = 0; t < per; t++, i++) f[i] = q[i] * k; } }
    else for (let i = 0; i < n; i++) f[i] = q[i] * sc[i % C];
    out.set(new Uint8Array(f.buffer), e.off);
  }
  return out;
}
const sess = {}, suf = FP === "16" ? "_fp16" : "", graphs = ["trunk", "diffusion", "confidence"];
// The models load in the background: the page is drawn first, and Run is enabled once the three sessions exist.
let loaded = false;
const modelsReady = DEMO ? Promise.resolve() : (async () => {
  // The files download in parallel, straight from MODEL_BASE; each is kept in the browser cache once complete.
  const files = W === "full" ? graphs.map(g => `${g}${suf}.onnx`) : graphs.flatMap(g => [`${g}_${W}.bin.gz`, `${TDIR}${g}.onnx.gz`, `${TDIR}${g}_${W}.json`]);
  const prog = Object.fromEntries(files.map(f => [f, { got: 0, frac: 0, cached: false }])), t0 = now();
  const report = () => {
    const got = files.reduce((a, f) => a + prog[f].got, 0), frac = files.reduce((a, f) => a + prog[f].frac, 0) / files.length;
    if (files.every(f => prog[f].cached)) return status("Loading models from the browser cache…", frac);
    status(`Downloading models (first visit only, then cached): ${(got / 1e6).toFixed(0)} MB at ${(got / Math.max(now() - t0, 0.5) / 1e6).toFixed(1)} MB/s`, frac);
  };
  const tf = now();
  const bytes = Object.fromEntries(await Promise.all(files.map(async f => [f, await fetchModel(f, (fr, cached, got) => { prog[f] = { got: got || 0, frac: fr, cached }; report(); })])));
  console.log(`[load] files ${(now() - tf).toFixed(1)} s`);
  for (const g of graphs) {
    status(`Preparing ${g} model…`, 1); await new Promise(r => setTimeout(r));
    const opts = { executionProviders: [EP], graphOptimizationLevel: Q.get("opt") || "all" };
    if (W === "full") sess[g] = await ort.InferenceSession.create(bytes[`${g}${suf}.onnx`], opts);
    else {
      const meta = JSON.parse(new TextDecoder().decode(bytes[`${TDIR}${g}_${W}.json`]));
      const local = meta.local ? await gunzip(await fetchModel(`${TDIR}${g}.local.bin.gz`, () => {})) : null;
      const ta = now(), blob = await gunzip(bytes[`${g}_${W}.bin.gz`]), tb = now(), data = dequantise(blob, meta, local), tc = now();
      sess[g] = await ort.InferenceSession.create(await gunzip(bytes[`${TDIR}${g}.onnx.gz`]), { ...opts, externalData: [{ path: meta.data, data }] });
      console.log(`[load] ${g}: gunzip ${(tb - ta).toFixed(1)} s, dequantise ${(tc - tb).toFixed(1)} s, session ${(now() - tc).toFixed(1)} s`);
    }
    for (const f of files) if (f.includes(g)) bytes[f] = null;
  }
  loaded = true;
})();
const feed = (g, st) => Object.fromEntries(man.graphs[g].inputs.map(n => [n, st[n] ?? feats[n]]));

// ---------- viewer ----------
const viewer = $3Dmol.createViewer("viewer", { backgroundColor: "white" });
let firstView = true, resPlddt = null, viewPl = null;
const snaps = [];   // one entry per update: the structure and per-residue pLDDT shown by the timeline
function pdbOf(x, idx) {
  const L = [];
  for (let k = 0; k < x.length / 3; k++) {
    const i = idx ? idx[k] : k, [name, res, num, ch, el] = target.atoms[i];
    const nm = name.length >= 4 ? name : " " + name.padEnd(3);
    L.push(`ATOM  ${String(i + 1).padStart(5)} ${nm} ${res.padStart(3)} ${ch[0]}${String(num).padStart(4)}    ${x[3 * k].toFixed(3).padStart(8)}${x[3 * k + 1].toFixed(3).padStart(8)}${x[3 * k + 2].toFixed(3).padStart(8)}  1.00  0.00          ${el.padStart(2)}`);
  }
  return L.join("\n") + "\nEND\n";
}
function show(x, pl = resPlddt) {
  viewPl = pl;
  viewer.removeAllModels();
  const ov = $("overlay").value;
  if (ov !== "none") viewer.addModel(ov === "exp" ? pdbOf(gtInRefFrame, gtIdx) : pdbOf(ref), "pdb").setStyle({}, { cartoon: { color: "#c9c9c9", opacity: 0.6 } });
  $("lg-ov").style.display = ov === "none" ? "none" : ""; $("lg-ov-t").textContent = ov === "exp" ? "experimental structure" : "PyTorch Nucleo";
  const colorfunc = a => (viewPl ? rampCss((viewPl[tokOf[a.serial - 1]] - 50) / 50) : "#1d6b62");
  viewer.addModel(pdbOf(x), "pdb").setStyle({}, { cartoon: { colorfunc }, stick: { radius: 0.13, colorfunc } });
  if (firstView) { viewer.zoomTo(); firstView = false; }
  viewer.render();
}
show(ref);

// ---------- pipeline ----------
const S = { recycles: 0, steps: START_STEPS, s: null, z: null, T: null, x: null, aligned: null, dz: [], hist: [], traj: [] };
function resetState() {
  Object.assign(S, { recycles: 0, steps: START_STEPS, s: F(new Float32Array(N * 384), [N, 384]), z: F(new Float32Array(N * N * 128), [N, N, 128]), T: null, x: null, aligned: null, dz: [], hist: [], traj: [] });
  resPlddt = null; snaps.length = 0;
}
resetState();

function drawZ(nrm) {
  const offd = Array.from(nrm).filter((_, p) => Math.floor(p / N) !== p % N).sort((a, b) => a - b);
  const lo = offd[Math.floor(0.02 * offd.length)], hi = offd[Math.floor(0.98 * offd.length)];
  heatmap($("hm-z"), N, i => (nrm[i] - lo) / (hi - lo || 1), (i, j) => `residues ${i + 1}, ${j + 1}: ${nrm[i * N + j].toFixed(0)}`);
  $("z-lo").textContent = "≤" + lo.toFixed(0); $("z-hi").textContent = "≥" + hi.toFixed(0);
}
const drawDz = () => lineChart($("ch-dz"), S.dz.map((y, i) => ({ x: i + 1, y, label: `recycle ${i + 1}: ${y.toFixed(2)}` })), { ymin: 0, xlabel: "recycle", xmin: 1 });
function drawConf(pl, pae) {
  const cv = $("strip"), ctx = cv.getContext("2d"), bw = cv.width / N; ctx.clearRect(0, 0, cv.width, cv.height);
  for (let r = 0; r < N; r++) { const h = pl[r] / 100 * cv.height; ctx.fillStyle = rampCss((pl[r] - 50) / 50); ctx.fillRect(r * bw + 0.5, cv.height - h, bw - 1, h); }
  cv.onmousemove = e => { const b = cv.getBoundingClientRect(), r = Math.min(N - 1, Math.floor((e.clientX - b.left) / b.width * N)); showTip(e, `${seqFlat[r]}${r + 1}: pLDDT ${pl[r].toFixed(1)}`); };
  cv.onmouseleave = hideTip;
  heatmap($("hm-pae"), N, i => 1 - pae[i] / 30, (i, j) => `aligned on ${i + 1}, error at ${j + 1}: ${pae[i * N + j].toFixed(1)} Å`);
}

async function trunkOnce() {
  status(`Trunk: recycle ${S.recycles + 1}…`);
  const t0 = now(), inp = { s_prev: S.s, z_prev: S.z };
  const T = await sess.trunk.run(feed("trunk", inp));
  const zo = S.z.data, zn = T.z.data; let d = 0; for (let i = 0; i < zn.length; i++) d += Math.abs(zn[i] - zo[i]);
  S.dz.push(d / zn.length); S.s = T.s; S.z = T.z; S.T = T; S.recycles++;
  const dt = now() - t0;
  $("tm-trunk").textContent = `recycle ${S.recycles} · ${dt.toFixed(2)} s`;
  renderIO("trunk", { ...inp, ...T });
  const nrm = new Float32Array(N * N);
  for (let p = 0; p < N * N; p++) { let v = 0; for (let c = 0; c < 128; c++) { const q = zn[p * 128 + c]; v += q * q; } nrm[p] = Math.sqrt(v); }
  S.nrm = nrm; drawZ(nrm);
  drawDz();
  return dt;
}

async function diffuse() {
  const T = S.T, n = S.steps, sched = noiseSchedule(n);
  reseed(+$("seed").value || 0);
  let x = new Float32Array(A * 3).map(() => sched[0] * randn());
  S.traj = []; const t0 = now(); let lastDraw = 0, last = null;
  for (let i = 0; i < n; i++) {
    const cLast = sched[i], c = sched[i + 1];
    centreRandomAugment(x, A);
    const gamma = c > 1.0 ? 0.8 : 0.0, tHat = cLast * (gamma + 1), dn = 1.003 * Math.sqrt(tHat * tHat - cLast * cLast);
    const xn = new Float32Array(A * 3); for (let j = 0; j < xn.length; j++) xn[j] = x[j] + dn * randn();
    const inp = { x_noisy: F(xn, [1, A, 3]), t_hat: F(new Float32Array([tHat]), [1]), s_inputs: T.s_inputs, s: S.s, pair_z: T.pair_z, p_lm: T.p_lm, c_l: T.c_l };
    const out = await sess.diffusion.run(feed("diffusion", inp));
    const xd = out.x_denoised.data, k = 1.5 * (c - tHat) / tHat;
    for (let j = 0; j < xn.length; j++) x[j] = xn[j] + k * (xn[j] - xd[j]);
    const sp = superpose(xd, ref, c1);
    S.traj.push({ x: i + 1, y: sp.rmsd, label: `step ${i + 1}, noise ${tHat.toFixed(2)} Å: ${sp.rmsd.toFixed(2)} Å` });
    last = { inp, out };
    if (now() - lastDraw > 0.12 || i === n - 1) {
      $("v-ttl").textContent = `Structure · denoising step ${i + 1} of ${n} · noise level ${tHat.toFixed(2)} Å`;
      status(`Diffusion: step ${i + 1} of ${n}…`, (i + 1) / n);
      show(sp.aligned); lineChart($("ch-traj"), S.traj, { ymin: 0, xlabel: "step", xmin: 1 });
      await new Promise(r => setTimeout(r)); lastDraw = now();
    }
  }
  const dt = now() - t0;
  S.x = x;
  $("tm-diff").textContent = `${n} steps · ${dt.toFixed(2)} s · ${(dt / n * 1000).toFixed(0)} ms/step`;
  renderIO("diffusion", { ...last.inp, ...last.out });
  return dt;
}

async function confidence() {
  status("Confidence…");
  const t0 = now(), inp = { x_pred: F(S.x, [1, A, 3]), s_inputs: S.T.s_inputs, s: S.s, z: S.z };
  const C = await sess.confidence.run(feed("confidence", inp));
  const dt = now() - t0, pl = C.atom_plddt.data;
  resPlddt = new Float32Array(N); let mean = 0;
  for (let i = 0; i < A; i++) { resPlddt[tokOf[i]] += 100 * pl[i] / atomsPerTok[tokOf[i]]; mean += 100 * pl[i] / A; }
  const sp = superpose(S.x, ref, c1); S.aligned = sp.aligned;
  $("tm-conf").textContent = `${dt.toFixed(2)} s`;
  renderIO("confidence", { ...inp, ...C });
  S.pae = C.pae.data; drawConf(resPlddt, S.pae);
  $("v-ttl").textContent = `Structure · ${S.recycles} recycle${S.recycles > 1 ? "s" : ""}, ${S.steps} steps · coloured by pLDDT`;
  show(S.aligned);
  return { dt, plddt: mean, rmsd: sp.rmsd, ...scoreVsExperiment(S.x) };
}

// Timeline under the 3D view: step back through the structure after each update.
function viewSnap(i) {
  const n = snaps.length; $("tl").style.display = n ? "" : "none";
  if (!n) return;
  i = Math.max(0, Math.min(n - 1, i));
  const sl = $("tl-range"); sl.max = n; sl.value = i + 1; sl.disabled = n < 2 || busy;
  $("tl-prev").disabled = busy || i === 0; $("tl-next").disabled = busy || i === n - 1;
  const h = S.hist[i];
  $("tl-lab").textContent = `update ${i + 1} of ${n} · ${h.action} · pLDDT ${h.plddt.toFixed(1)} · TM ${h.tm.toFixed(2)} · lDDT ${h.lddt.toFixed(2)}`;
  $("v-ttl").textContent = `Structure · ${h.recycles} recycle${h.recycles > 1 ? "s" : ""}, ${h.steps} steps · coloured by pLDDT`;
  show(snaps[i].x, snaps[i].pl);
}
const tlAt = () => +$("tl-range").value - 1;
$("tl-range").oninput = () => viewSnap(tlAt());
$("tl-prev").onclick = () => viewSnap(tlAt() - 1);
$("tl-next").onclick = () => viewSnap(tlAt() + 1);

function renderHistory() {
  $("hist").tBodies[0].innerHTML = S.hist.map((h, i) => `<tr><td>${i + 1}</td><td>${h.action}</td><td>${h.recycles}</td><td>${h.steps}</td><td>${h.plddt.toFixed(1)}</td><td>${h.tm.toFixed(3)}</td><td>${h.lddt.toFixed(3)}</td><td>${h.rmsd.toFixed(2)}</td><td>${h.time.toFixed(1)}</td></tr>`).join("");
  const lab = (h, i, v) => `#${i + 1} ${h.action} (${h.recycles} rec, ${h.steps} steps): ${v}`;
  lineChart($("ch-plddt"), S.hist.map((h, i) => ({ x: i + 1, y: h.plddt, label: lab(h, i, h.plddt.toFixed(1)) })), { ymin: 0, ymax: 100, div: 4, xlabel: "update", xmin: 1, fmt: v => v.toFixed(0) });
  lineChart($("ch-rmsd"), S.hist.map((h, i) => ({ x: i + 1, y: h.rmsd, label: lab(h, i, h.rmsd.toFixed(2) + " Å") })), { ymin: 0, xlabel: "update", xmin: 1 });
  const vsExp = (id, key, refY) => lineChart($(id), S.hist.map((h, i) => ({ x: i + 1, y: h[key], label: lab(h, i, h[key].toFixed(3)) })), { ymin: 0, ymax: 1, div: 4, xlabel: "update", xmin: 1, x0label: 1, ref: { y: refY, label: `PyTorch Nucleo ${refY.toFixed(2)}` } });
  vsExp("ch-tm", "tm", target.ref_tm); vsExp("ch-lddt", "lddt", target.ref_lddt);
  const h = S.hist[S.hist.length - 1];
  $("t-tm").textContent = h ? h.tm.toFixed(2) : "–"; $("t-lddt").textContent = h ? h.lddt.toFixed(2) : "–";
  $("t-rec").textContent = S.recycles; $("t-step").textContent = S.recycles ? S.steps : "–";
  $("t-plddt").textContent = h ? h.plddt.toFixed(1) : "–"; $("t-rmsd").textContent = h ? h.rmsd.toFixed(2) : "–";
  $("t-time").textContent = h ? h.time.toFixed(1) + " s" : "–"; $("t-time-s").textContent = h ? h.split : " ";
}

let busy = false, failed = false;
function setButtons() {
  const off = busy || failed || DEMO || !loaded;
  $("b-run").disabled = off || S.recycles > 0; $("b-rec").disabled = off || S.recycles === 0;
  $("b-step").disabled = off || S.recycles === 0; $("b-reset").disabled = off || S.recycles === 0;
}
async function update(action) {
  if (busy || !loaded) return; busy = true; setButtons(); if (snaps.length) viewSnap(snaps.length - 1);
  try {
    const t0 = now(); let tT = 0;
    if (action === "trunkonly") { await trunkOnce(); busy = false; setButtons(); return; }
    if (action !== "steps") tT = await trunkOnce(); else S.steps += STEP_INC;
    const tD = await diffuse(), c = await confidence();
    S.hist.push({ action: action === "run" ? "run" : action === "recycle" ? "+1 recycle" : `+${STEP_INC} steps`, recycles: S.recycles, steps: S.steps, plddt: c.plddt, rmsd: c.rmsd, tm: c.tm, lddt: c.lddt, time: now() - t0, split: `trunk ${tT.toFixed(1)} · diffusion ${tD.toFixed(1)} · confidence ${c.dt.toFixed(1)}` });
    snaps.push({ x: S.aligned, pl: resPlddt });
    renderHistory(); status(`Done: ${S.recycles} recycle${S.recycles > 1 ? "s" : ""}, ${S.steps} diffusion steps.`, 1);
  } catch (e) {
    console.error(e); window.APP_ERROR = String(e && e.stack || e); failed = true;
    status("Error: " + String(e && e.message || e).split("\n")[0].slice(0, 300) + " Reload the page to start again" + (EP === "webgpu" ? ", or add ?ep=wasm to the address to run on the CPU." : "."));
  }
  busy = false; setButtons(); viewSnap(snaps.length - 1);
}
$("b-run").onclick = () => update("run");
$("b-rec").onclick = () => update("recycle");
$("b-step").onclick = () => update("steps");
$("b-reset").onclick = () => { resetState(); firstView = true; show(ref); viewSnap(0); renderHistory(); ["tm-trunk", "tm-diff", "tm-conf"].forEach(i => { $(i).textContent = ""; }); ["trunk", "diffusion", "confidence"].forEach(g => renderIO(g)); lineChart($("ch-dz"), []); lineChart($("ch-traj"), []); status("Reset. Ready."); setButtons(); };
$("overlay").onchange = () => (snaps.length && !busy ? viewSnap(tlAt()) : show(S.aligned || ref));
$("b-run").textContent = `Run (1 recycle, ${START_STEPS} steps)`;
["ch-dz", "ch-traj", "ch-plddt", "ch-rmsd"].forEach(i => lineChart($(i), []));
renderHistory();
$("note").textContent = `Each target in the menu has its own exported graphs, with that target's shapes; all of them share one set of weights. Inputs are the RNA chains only, without an alignment, templates or ligands. One structure is sampled per update, from the same seed, so changes come from the settings and not from the noise. "+1 trunk recycle" continues the trunk from its current state and then re-runs diffusion and confidence. "+${STEP_INC} diffusion steps" re-runs the sampler from noise with a longer schedule, because a denoising schedule cannot be extended once it has finished. "PyTorch Nucleo" is the top-ranked structure of a ${target.ref_label}; RMSD is to that structure, over C1′ atoms after superposition. TM-score and lDDT are measured against the ${target.gt_label}, which can lack nucleotides that were not resolved: TM-score over C1′ atoms, residue for residue, normalised by its ${gtC1.length} nucleotides; lDDT over all atoms (15 Å radius, no stereochemistry check), so it can read slightly higher than the benchmark's checked lDDT. The dashed line is the PyTorch Nucleo structure scored the same way.`;
setButtons();
modelsReady.then(() => { if (!DEMO) { status("Ready. Press Run.", 0); setButtons(); } }, e => {
  console.error(e); window.APP_ERROR = String(e && e.stack || e); failed = true; setButtons();
  status("Could not load the model: " + String(e && e.message || e).split("\n")[0].slice(0, 300));
});
window.APP = { S, update, EP, FP, snaps };

// Phones: show the run computed beforehand (tests/make_demo.mjs) instead of loading the model.
if (DEMO) {
  $("warn").style.display = ""; $("seed").disabled = true;
  try {
    const d = JSON.parse(new TextDecoder().decode(await gunzip(new Uint8Array(await (await fetch(TDIR + "demo.json.gz")).arrayBuffer()))));
    const h = d.hist[d.hist.length - 1];
    Object.assign(S, { hist: d.hist, dz: d.dz, traj: d.traj, recycles: h.recycles, steps: h.steps });
    for (const s of d.snaps) snaps.push({ x: Float32Array.from(s.x), pl: Float32Array.from(s.pl) });
    S.aligned = snaps[snaps.length - 1].x; resPlddt = snaps[snaps.length - 1].pl;
    drawZ(Float32Array.from(d.znorm)); drawDz(); drawConf(resPlddt, d.pae);
    lineChart($("ch-traj"), S.traj, { ymin: 0, xlabel: "step", xmin: 1 });
    renderHistory(); setButtons(); viewSnap(snaps.length - 1);
    status(`Pre-computed run (${d.weights} weights, computed in desktop Chrome): ${d.hist.length} updates. Step through them with the timeline under the structure.`, 1);
  } catch (e) { console.error(e); status("No pre-computed run is available for this target."); }
}

// scripted run for tests: ?auto=run,recycle,steps
if (Q.get("auto")) { await modelsReady; for (const a of Q.get("auto").split(",")) await update(a); window.APP_DONE = true; }
