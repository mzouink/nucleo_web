"""Bit-width vs accuracy against the experimental 9EBP structure (benchmark/data/gt/external/9EBP.pdb).

Runs the quant_eval variants in PyTorch, writes each prediction as a PDB and scores it with USalign
(C1', RNA, reference-normalised; max of -TMscore 6 and -TMscore 2, as benchmark/scoring `tm`).
"""
import sys, os, re, subprocess, io, contextlib
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant_eval.py")).read().split("n_par = sum(")[0]
exec(src)
GT = os.path.join(REPO, "benchmark/data/gt/external/9EBP.pdb")
OUT = os.path.join(REPO, "web_spike/out_quant_gt"); os.makedirs(OUT, exist_ok=True)
atoms = tgt["atoms"]

def write_pdb(path, x):
    with open(path, "w") as fh:
        for i, ((nm, rn, ri, ch, el), c) in enumerate(zip(atoms, x.tolist())):
            ri -= 1  # the deposited model lacks the 5' G: reference residue i is our residue i + 1
            if ri < 1: continue
            fh.write("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n" % (i + 1, nm if len(nm) == 4 else " " + nm, rn, ch, ri, *c, el))
        fh.write("END\n")

def usalign(model):
    best = None
    for mode in ("6", "2"):
        o = subprocess.run(["USalign", model, GT, "-TMscore", mode, "-atom", " C1'", "-mol", "RNA"], capture_output=True, text=True).stdout
        tm = float(re.findall(r"TM-score= ([\d.]+) \(normalized by length of Structure_2", o)[0])
        rm = float(re.search(r"RMSD=\s*([\d.]+)", o).group(1)); sid = float(re.search(r"Seq_ID=n_identical/n_aligned=\s*([\d.]+)", o).group(1))
        if best is None or tm > best[0]: best = (tm, rm, sid)
    return best

@torch.no_grad()
def run_x(model, n_cycle, n_step, seed):
    trunk, diff, conf = TrunkCycle(model, f, names), DiffusionStep(model, f, names), Confidence(model, f, names)
    torch.manual_seed(seed)
    s, z = torch.zeros(N, 384, device=dev), torch.zeros(N, N, 128, device=dev)
    for _ in range(n_cycle):
        s_inputs, s, z, pair_z, p_lm, c_l = trunk(s, z, *feats)
    sched = torch.tensor(noise_schedule(n_step), device=dev, dtype=torch.float32)
    x = sched[0] * torch.randn(1, A, 3, device=dev)
    for c_last, c in zip(sched[:-1], sched[1:]):
        x = centre_random_augmentation(x_input_coords=x, N_sample=1).squeeze(-3)
        t_hat = c_last * ((0.8 if c > 1.0 else 0.0) + 1)
        xn = x + 1.003 * torch.sqrt(t_hat**2 - c_last**2) * torch.randn_like(x)
        xd = diff(xn, t_hat.expand(1), s_inputs, s, pair_z, p_lm, c_l, *feats)
        x = xn + 1.5 * (c - t_hat) * (xn - xd) / t_hat
    plddt, _, _ = conf(x, s_inputs, s, z, *feats)
    return plddt.mean().item() * 100, x[0]

SEEDS = (101, 102, 103, 104, 105)
write_pdb(os.path.join(OUT, "native_top1.pdb"), ref.cpu())
print("NATIVE top-1 vs GT: TM %.4f coreRMSD %.2f seqid %.3f" % usalign(os.path.join(OUT, "native_top1.pdb")), flush=True)
print("ROW variant\tsetting\tpLDDT\tTM_gt_mean\tTM_gt_min\tTM_gt_max\tRMSD_gt\tRMSD_to_fp32_same_seed")
base = {}
for bits in (32, 8, 6, 5, 4):
    q = m if bits == 32 else quantise(m, bits)[0]
    for nc, ns in [(10, 200), (3, 20), (1, 10)]:
        P_, T_, R_, D_ = [], [], [], []
        for sd in SEEDS:
            pl, x = run_x(q, nc, ns, sd); p = os.path.join(OUT, f"b{bits}_{nc}c{ns}s_{sd}.pdb"); write_pdb(p, x.cpu())
            tm, rm, sid = usalign(p); assert sid == 1.0, sid
            if bits == 32: base[(nc, ns, sd)] = x
            P_.append(pl); T_.append(tm); R_.append(rm); D_.append(rmsd(x[c1], base[(nc, ns, sd)][c1]))
        print("ROW %s\t%dc/%ds\t%.1f\t%.4f\t%.4f\t%.4f\t%.2f\t%.2f" % ("fp32" if bits == 32 else f"{bits}-bit", nc, ns, np.mean(P_), np.mean(T_), min(T_), max(T_), np.mean(R_), np.mean(D_)), flush=True)
    if bits != 32: del q
