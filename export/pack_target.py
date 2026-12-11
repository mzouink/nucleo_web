"""Package one target for the site: web/targets/<id>/ with its features, atoms, references and the three graphs.

The graphs carry no weights. Every large tensor is looked up, by content, in the 9EBP export (onnx/), whose quantised
weight files the page already downloads; the per-target <g>_q<bits>.json says where each tensor sits in those shared
files. Tensors that exist only for this target go to <g>.local.bin.gz.
Needs: onnx_t/<id>/ (export_onnx.py with TARGET=<id>; 9EBP uses onnx/), out_native/<id>_rna_only (run_native_all.sh).
Usage: python pack_target.py <id> [<id> ...]
"""
import sys, os, json, gzip, hashlib, csv, glob, numpy as np, onnx, gemmi
from onnx import numpy_helper, TensorProto
from Bio import Align
H = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(H)
D0 = os.path.join(H, "onnx"); GRAPHS = ("trunk", "diffusion", "confidence"); BITS = (6, 8)
STATE = {"s_prev", "z_prev", "x_noisy", "t_hat", "s_inputs", "s", "z", "pair_z", "p_lm", "c_l", "x_pred"}
key = lambda a: hashlib.sha1(str((a.dtype.str, a.shape)).encode() + np.ascontiguousarray(a).tobytes()).hexdigest()


def shared_index():
    """content hash -> tensor name in the 9EBP graphs (cached), and per bit width name -> entry of the shared file."""
    p = os.path.join(D0, "shared_hash.json")
    if not os.path.exists(p):
        idx = {g: {key(numpy_helper.to_array(t)): t.name for t in onnx.load(os.path.join(D0, f"{g}.onnx")).graph.initializer if numpy_helper.to_array(t).nbytes >= 1024} for g in GRAPHS}
        json.dump(idx, open(p, "w"))
    idx = json.load(open(p))
    ent = {(g, b): {e["name"]: e for e in json.load(open(os.path.join(D0, f"{g}_q{b}.json")))["entries"]} for g in GRAPHS for b in BITS}
    return idx, ent


def pack_graphs(t, out):
    idx, ent = shared_index(); src_dir = D0 if t == "9EBP" else os.path.join(H, "onnx_t", t); rep = []
    for g in GRAPHS:
        m = onnx.load(os.path.join(src_dir, f"{g}.onnx")); metas = {b: [] for b in BITS}; local, lo, do = [], 0, 0
        for ti in m.graph.initializer:
            a = numpy_helper.to_array(ti)
            if a.nbytes < 1024: continue
            name = idx[g].get(key(a))
            for b in BITS:
                if name is not None:
                    e = ent[(g, b)][name]; metas[b].append({k: e[k] for k in ("src", "kind", "shape", "axis") if k in e} | {"off": do, "len": a.nbytes})
                else:
                    metas[b].append({"off": do, "len": a.nbytes, "src": lo, "kind": "raw", "local": 1})
            if name is None: local.append(np.ascontiguousarray(a).tobytes()); lo += a.nbytes
            for fld in ("raw_data", "float_data", "int32_data", "int64_data", "double_data"): ti.ClearField(fld)
            ti.data_location = TensorProto.EXTERNAL; del ti.external_data[:]
            for k, v in (("location", g + ".data"), ("offset", str(do)), ("length", str(a.nbytes))):
                kv = ti.external_data.add(); kv.key, kv.value = k, v
            do += a.nbytes
        with gzip.GzipFile(os.path.join(out, f"{g}.onnx.gz"), "wb", compresslevel=6, mtime=0) as fh: fh.write(m.SerializeToString())
        if lo:
            with gzip.GzipFile(os.path.join(out, f"{g}.local.bin.gz"), "wb", compresslevel=6, mtime=0) as fh: fh.write(b"".join(local))
        for b in BITS:
            json.dump({"data": g + ".data", "data_bytes": do, "local": bool(lo), "entries": metas[b]}, open(os.path.join(out, f"{g}_q{b}.json"), "w"), separators=(",", ":"))
        rep.append(f"{g}: graph {os.path.getsize(os.path.join(out, g + '.onnx.gz'))/1e6:.1f} MB gz, {sum('local' not in e for e in metas[6])} shared / {sum('local' in e for e in metas[6])} local tensors ({lo/1e6:.1f} MB)")
    return rep


def pack_features(t, out):
    src_dir = D0 if t == "9EBP" else os.path.join(H, "onnx_t", t); man, blob, off = {"features": {}, "graphs": {}}, [], 0
    for g in GRAPHS:
        ref = np.load(os.path.join(src_dir, f"{g}.ref.npz")); m = onnx.load(os.path.join(src_dir, f"{g}.onnx"), load_external_data=False)
        man["graphs"][g] = {"inputs": [i.name for i in m.graph.input], "outputs": [o.name for o in m.graph.output]}
        for i in m.graph.input:
            if i.name in STATE or i.name in man["features"]: continue
            a = np.ascontiguousarray(ref[i.name]); pad = (-off) % 8; blob.append(b"\0" * pad); off += pad
            man["features"][i.name] = {"dtype": str(a.dtype), "shape": list(a.shape), "offset": off, "nbytes": a.nbytes}
            blob.append(a.tobytes()); off += a.nbytes
        if g == "trunk": man["N_token"] = int(ref["s_prev"].shape[0])
        if g == "diffusion": man["N_atom"] = int(ref["x_noisy"].shape[1])
    with gzip.GzipFile(os.path.join(out, "features.bin.gz"), "wb", compresslevel=6, mtime=0) as fh: fh.write(b"".join(blob))
    json.dump(man, open(os.path.join(out, "features.json"), "w"))
    return man


def find_gt(t):
    for p in (f"benchmark/data/gt/external/{t}.pdb", f"benchmark/data/gt_public/external/{t.lower()}.cif", f"benchmark/data/gt_public/crystal_monomer/{t.lower()}.cif"):
        if os.path.exists(os.path.join(REPO, p)): return os.path.join(REPO, p)
    raise FileNotFoundError(t)


def pack_target(t, out, man):
    row = next(csv.DictReader(open(os.path.join(H, f"out_native/{t}_rna_only/top_5_by_plddt/manifest.tsv")), delimiter="\t"))
    atoms, ref, chains = [], [], {}
    for ch in gemmi.read_structure(row["cif"])[0]:
        for res in ch:
            chains.setdefault(ch.name, {})[res.seqid.num] = res.name
            for a in res:
                atoms.append([a.name, res.name, res.seqid.num, ch.name, a.element.name]); ref += [round(a.pos.x, 3), round(a.pos.y, 3), round(a.pos.z, 3)]
    assert len(atoms) == man["N_atom"], (len(atoms), man["N_atom"])
    mseq = {c: "".join(r[k] for k in sorted(r)) for c, r in chains.items()}; mnum = {c: sorted(r) for c, r in chains.items()}
    where = {(a[3], a[2], a[0]): i for i, a in enumerate(atoms)}
    # experimental structure: RNA chains, standard residues, aligned to the model chains by sequence
    al = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-4, open_gap_score=-6, extend_gap_score=-0.5)
    al.target_end_gap_score = 0   # the model sequence may run past both ends of what was resolved
    gch = []
    for ch in gemmi.read_structure(find_gt(t))[0]:
        rs = [r for r in ch if r.name in ("A", "C", "G", "U") and r.find_atom("C1'", "*")]
        if len(rs) >= 4: gch.append(rs)
    def amap(rs, c):  # GT residue k -> model residue number in chain c (None where unaligned or different)
        a = al.align(mseq[c], "".join(r.name for r in rs))[0]; out = [None] * len(rs); ident = 0
        for (ts, te), (qs, qe) in zip(*a.aligned):
            for i, j in zip(range(ts, te), range(qs, qe)):
                if mseq[c][i] == rs[j].name: out[j] = mnum[c][i]; ident += 1
        return out, ident / len(rs)
    best = {(g, c): amap(rs, c) for g, rs in enumerate(gch) for c in mseq}
    # chain assignments: every way to give each GT chain its own model chain with a (near-)perfect match
    import itertools
    perms = [p for p in itertools.permutations(list(mseq), len(gch)) if all(best[(g, c)][1] > 0.95 for g, c in enumerate(p))]
    assert perms, {k: round(v[1], 2) for k, v in best.items()}
    gt_xyz, gt_res, idx_perms = [], [], [[] for _ in perms]; first = True
    for pi, p in enumerate(perms):
        for g, c in enumerate(p):
            mp = best[(g, c)][0]
            for k, r in enumerate(gch[g]):
                if best[(g, perms[0][g])][0][k] is None: continue   # same GT atoms under every assignment
                for a in r:
                    if (perms[0][g], best[(g, perms[0][g])][0][k], a.name) not in where: continue
                    i = where.get((c, mp[k], a.name)); assert i is not None, (c, mp[k], a.name)
                    idx_perms[pi].append(i)
                    if pi == 0: gt_xyz += [round(a.pos.x, 3), round(a.pos.y, 3), round(a.pos.z, 3)]; gt_res.append(g * 100000 + k)
    seq = "/".join(mseq[c] for c in mseq)
    json.dump({"id": t, "name": f"{t.replace('mono', '')} (RNA only)", "sequence": seq, "chains": [len(s) for s in mseq.values()], "atoms": atoms, "ref_coords": ref,
               "ref_label": "full Nucleo run (PyTorch, 10 recycles, 200 steps, top-1 of 5)", "ref_plddt": round(float(row["plddt"]), 2),
               "gt_idx": idx_perms[0], "gt_perms": idx_perms[1:], "gt_coords": gt_xyz, "gt_res": gt_res, "gt_label": f"experimental structure (PDB {t.replace('mono', '')})"},
              open(os.path.join(out, "target.json"), "w"), separators=(",", ":"))
    n_res = len(set(gt_res))
    return f"{len(atoms)} atoms, {sum(len(s) for s in mseq.values())} nt in {len(mseq)} chain(s); experiment: {n_res} nt matched, {len(gt_res)} atoms, {len(perms)} chain assignment(s)"


for t in sys.argv[1:]:
    out = os.path.join(H, "web/targets", t); os.makedirs(out, exist_ok=True)
    man = pack_features(t, out)
    print(t, "|", pack_target(t, out, man)); [print("   ", r) for r in pack_graphs(t, out)]
