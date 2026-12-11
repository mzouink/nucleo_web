"""Size/accuracy trade-offs without retraining: weight quantisation (b bits, per output row) and block dropping.

Each variant runs the three wrappers in PyTorch (fp32 maths on the modified weights) and reports mean pLDDT and the
C1' RMSD to the full native Nucleo structure (web/target.json).
"""
import sys, os, json, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from wrappers import *
import numpy as np
from nucleo.model.utils import centre_random_augmentation
from nucleo.utils.torch_utils import to_device

P, configs, runner, data, atom_array = setup(os.path.join(REPO, "web_spike/inputs/9EBP_rna_only.json"), os.path.join(REPO, "web_spike/out_ref"))
m = runner.model.eval(); dev = runner.device
f = prepare_features(m, to_device(data["input_feature_dict"], dev))
names, feats = split_features(f)
N, A = f["restype"].shape[0], f["ref_pos"].shape[0]
tgt = json.load(open(os.path.join(REPO, "web_spike/web/target.json")))
ref = torch.tensor(tgt["ref_coords"], device=dev).reshape(-1, 3)
c1 = torch.tensor([a[0] == "C1'" for a in tgt["atoms"]], device=dev)

def rmsd(x, y):
    x = x - x.mean(0); y = y - y.mean(0)
    U, S, Vt = torch.linalg.svd(x.T @ y); d = torch.sign(torch.linalg.det(U @ Vt))
    D = torch.diag(torch.tensor([1.0, 1.0, d], device=x.device))
    return ((x @ (U @ D @ Vt) - y) ** 2).sum(1).mean().sqrt().item()

@torch.no_grad()
def run(model, n_cycle, n_step, seed):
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
    plddt, pae, _ = conf(x, s_inputs, s, z, *feats)
    return plddt.mean().item() * 100, rmsd(x[0][c1], ref[c1])

def quantise(model, bits, clip_search=True):
    """Symmetric per-output-row quantisation of every weight tensor with >= 2 dims; returns (model, bits per weight overall)."""
    q = copy.deepcopy(model); L = 2 ** (bits - 1) - 1; nq = nt = 0
    for name, p in q.named_parameters():
        nt += p.numel()
        if p.dim() < 2 or p.numel() < 4096:
            continue
        W = p.data.reshape(p.shape[0], -1); mx = W.abs().amax(1, keepdim=True).clamp_min(1e-12)
        best, best_err = None, None
        for frac in ([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3] if clip_search else [1.0]):
            sc = mx * frac / L; Wq = (W / sc).round().clamp(-L, L) * sc; err = ((Wq - W) ** 2).sum(1, keepdim=True)
            if best is None: best, best_err = Wq, err
            else:
                better = err < best_err; best = torch.where(better, Wq, best); best_err = torch.where(better, err, best_err)
        p.data.copy_(best.reshape(p.shape)); nq += p.numel()
    return q, (nq * bits + (nt - nq) * 32) / nt

class Skip(torch.nn.Module):
    def forward(self, *a, **k): raise RuntimeError

def drop_blocks(model, pf_keep=None, dt_keep=None):
    q = copy.deepcopy(model)
    if pf_keep is not None:
        b = q.pairformer_stack.blocks; q.pairformer_stack.blocks = torch.nn.ModuleList([b[i] for i in pf_keep])
    if dt_keep is not None:
        b = q.diffusion_module.diffusion_transformer.blocks; q.diffusion_module.diffusion_transformer.blocks = torch.nn.ModuleList([b[i] for i in dt_keep])
    return q

def report(tag, model, size_note):
    out = []
    for nc, ns in [(10, 200), (3, 20)]:
        r = [run(model, nc, ns, sd) for sd in (101, 102)]
        out.append(f"{nc}c/{ns}s pLDDT {np.mean([a for a, _ in r]):.1f} RMSD {np.mean([b for _, b in r]):.2f}")
    print(f"VARIANT {tag:28s} {size_note:22s} | " + " | ".join(out), flush=True)

n_par = sum(p.numel() for p in m.parameters())
print("pairformer blocks", len(m.pairformer_stack.blocks), "diffusion transformer blocks", len(m.diffusion_module.diffusion_transformer.blocks), "params M", n_par / 1e6)
report("full fp32", m, f"{n_par*4/1e6:.0f} MB")
for bits in (8, 6, 5, 4, 3):
    q, bpw = quantise(m, bits)
    report(f"quantised {bits}-bit", q, f"{n_par*bpw/8/1e6:.0f} MB")
    del q
npf, ndt = len(m.pairformer_stack.blocks), len(m.diffusion_module.diffusion_transformer.blocks)
for tag, pk, dk in [("drop 1/4 pairformer blocks", [i for i in range(npf) if i % 4 != 3], None), ("drop 1/2 pairformer blocks", list(range(0, npf, 2)), None),
                    ("drop 1/4 diffusion blocks", None, [i for i in range(ndt) if i % 4 != 3]), ("drop 1/2 diffusion blocks", None, list(range(0, ndt, 2)))]:
    try:
        report(tag, drop_blocks(m, pk, dk), "")
    except Exception as e:
        print("VARIANT", tag, "FAILED", repr(e)[:200])
