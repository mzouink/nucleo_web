"""Add the experimental structure to site/target.json: gt_idx (model atom index of each matched atom), gt_coords, gt_res.

The deposited 9EBP model lacks the 5' G of the construct, so reference residue i is model residue i + 1.
Usage: python add_ground_truth.py <reference.pdb> <target.json> [residue_offset=1]
"""
import json, sys, gemmi
ref_pdb, tj = sys.argv[1], sys.argv[2]; off = int(sys.argv[3]) if len(sys.argv) > 3 else 1
t = json.load(open(tj))
where = {(a[2], a[0]): i for i, a in enumerate(t["atoms"])}
idx, xyz, res = [], [], []
for ch in gemmi.read_structure(ref_pdb)[0]:
    for r in ch:
        k = r.seqid.num + off
        assert t["sequence"][k - 1] == r.name.strip(), (k, r.name)
        for a in r:
            i = where.get((k, a.name))
            if i is None: continue
            idx.append(i); res.append(k); xyz += [round(a.pos.x, 3), round(a.pos.y, 3), round(a.pos.z, 3)]
t.update(gt_idx=idx, gt_coords=xyz, gt_res=res, gt_label="experimental structure (PDB 9EBP)")
json.dump(t, open(tj, "w"))
print(len(idx), "reference atoms matched;", len(set(res)), "residues")
