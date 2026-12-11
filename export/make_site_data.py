"""Atom metadata and the reference structure for the site: web/target.json.

The reference is the top-ranked structure of a full native Nucleo run on the same input (10 recycles, 200 steps,
5 samples; web_spike/out_native), in the model's atom order.
"""
import csv, json, os, gemmi
H = os.path.dirname(os.path.abspath(__file__))
row = next(csv.DictReader(open(os.path.join(H, "out_native/9EBP_rna_only/top_5_by_plddt/manifest.tsv")), delimiter="\t"))
st = gemmi.read_structure(row["cif"])
atoms, ref = [], []
for ch in st[0]:
    for res in ch:
        for a in res:
            atoms.append([a.name, res.name, res.seqid.num, ch.name, a.element.name])
            ref += [round(a.pos.x, 3), round(a.pos.y, 3), round(a.pos.z, 3)]
man = json.load(open(os.path.join(H, "web/features.json")))
assert len(atoms) == man["N_atom"]
seq = "GGAUGAAAAAACACGAUUCGGUUGGUAGUCCGGAUGCCGAAAGGUCAGUAACCUUCCACGAAAGUGGAUGUCCAUCAUCCA"
json.dump({"name": "9EBP yjdF riboswitch (RNA only)", "sequence": seq, "atoms": atoms, "ref_coords": ref,
           "ref_label": "full Nucleo run (PyTorch, 10 recycles, 200 steps, top-1 of 5)", "ref_plddt": round(float(row["plddt"]), 2)},
          open(os.path.join(H, "web/target.json"), "w"))
print(len(atoms), "atoms; ref pLDDT", row["plddt"])
