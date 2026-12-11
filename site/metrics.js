// Scores against an experimental structure, computed in the page: TM-score (C1', residue-for-residue) and lDDT (all atoms).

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
  return [V[0][b], V[1][b], V[2][b], V[3][b]];
}

// Rigid fit of P onto Q over the pair indices in sel (P and Q are flat xyz arrays with the same pairing). Returns y = R (p - cp) + cq.
export function fit(P, Q, sel) {
  const n = sel.length, cp = [0, 0, 0], cq = [0, 0, 0];
  for (const i of sel) for (let d = 0; d < 3; d++) { cp[d] += P[3 * i + d]; cq[d] += Q[3 * i + d]; }
  for (let d = 0; d < 3; d++) { cp[d] /= n; cq[d] /= n; }
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const i of sel) for (let a = 0; a < 3; a++) { const pa = P[3 * i + a] - cp[a]; for (let b = 0; b < 3; b++) S[a][b] += pa * (Q[3 * i + b] - cq[b]); }
  const [[Sxx, Sxy, Sxz], [Syx, Syy, Syz], [Szx, Szy, Szz]] = S;
  const [w, a, b, c] = eigMax4([[Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx], [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz], [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy], [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]]);
  const R = [1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w), 2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w), 2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)];
  return { R, cp, cq };
}
export function apply(T, P) {
  const { R, cp, cq } = T, out = new Float32Array(P.length);
  for (let i = 0; i < P.length / 3; i++) {
    const X = P[3 * i] - cp[0], Y = P[3 * i + 1] - cp[1], Z = P[3 * i + 2] - cp[2];
    out[3 * i] = R[0] * X + R[1] * Y + R[2] * Z + cq[0]; out[3 * i + 1] = R[3] * X + R[4] * Y + R[5] * Z + cq[1]; out[3 * i + 2] = R[6] * X + R[7] * Y + R[8] * Z + cq[2];
  }
  return out;
}

// TM-score of n paired C1' atoms, normalised by the reference length L, with the RNA d0 of US-align and the
// TM-score program's search (fragment seeds, then iterative re-superposition on the close pairs).
export function tmScore(P, Q, L) {
  const n = P.length / 3;
  const d0 = L <= 11 ? 0.3 : L <= 15 ? 0.4 : L <= 19 ? 0.5 : L <= 23 ? 0.6 : L < 30 ? 0.7 : 0.6 * Math.sqrt(L - 0.5) - 2.5;
  const dSearch = Math.min(8, Math.max(4.5, d0)), d2 = new Float64Array(n);
  const score = (T, cut) => {
    const { R, cp, cq } = T; let tm = 0;
    for (let i = 0; i < n; i++) {
      const X = P[3 * i] - cp[0], Y = P[3 * i + 1] - cp[1], Z = P[3 * i + 2] - cp[2];
      const dx = R[0] * X + R[1] * Y + R[2] * Z + cq[0] - Q[3 * i], dy = R[3] * X + R[4] * Y + R[5] * Z + cq[1] - Q[3 * i + 1], dz = R[6] * X + R[7] * Y + R[8] * Z + cq[2] - Q[3 * i + 2];
      d2[i] = dx * dx + dy * dy + dz * dz; tm += 1 / (1 + d2[i] / (d0 * d0));
    }
    let sel, d = cut;
    do { sel = []; for (let i = 0; i < n; i++) if (d2[i] < d * d) sel.push(i); d += 0.5; } while (sel.length < 3 && n > 3);
    return { tm: tm / L, sel };
  };
  let best = 0, bestT = null;
  for (let len = n, k = 0; k < 6 && len >= Math.min(n, 4); k++, len = Math.floor(len / 2)) {
    for (let st = 0; st + len <= n; st++) {
      let sel = Array.from({ length: len }, (_, i) => st + i);
      for (let it = 0; it < 21; it++) {
        const T = fit(P, Q, sel), r = score(T, it === 0 ? dSearch - 1 : dSearch + 1);
        if (r.tm > best) { best = r.tm; bestT = T; }
        if (r.sel.length === sel.length && r.sel.every((v, i) => v === sel[i])) break;
        sel = r.sel;
      }
    }
  }
  return { tm: best, T: bestT };
}

// lDDT setup on the reference: every pair of reference atoms in different residues closer than 15 A.
export function lddtPairs(Q, res, radius = 15) {
  const n = Q.length / 3, I = [], J = [], D = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    if (res[i] === res[j]) continue;
    const dx = Q[3 * i] - Q[3 * j], dy = Q[3 * i + 1] - Q[3 * j + 1], dz = Q[3 * i + 2] - Q[3 * j + 2], d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (d < radius) { I.push(i); J.push(j); D.push(d); }
  }
  return { I: Int32Array.from(I), J: Int32Array.from(J), D: Float32Array.from(D) };
}
// Global lDDT: fraction of those distances kept within 0.5, 1, 2 and 4 A in the model (P is paired with the reference atoms).
export function lddt(P, pairs) {
  const { I, J, D } = pairs; let ok = 0;
  for (let k = 0; k < D.length; k++) {
    const i = I[k], j = J[k], dx = P[3 * i] - P[3 * j], dy = P[3 * i + 1] - P[3 * j + 1], dz = P[3 * i + 2] - P[3 * j + 2];
    const e = Math.abs(Math.sqrt(dx * dx + dy * dy + dz * dz) - D[k]);
    ok += (e < 0.5) + (e < 1) + (e < 2) + (e < 4);
  }
  return ok / (4 * D.length);
}
