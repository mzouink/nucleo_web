"""Check the three wrappers against the native model in PyTorch (fp32, torch kernels), and time them on the GPU."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from wrappers import *
from nucleo.model.utils import centre_random_augmentation
from nucleo.utils.torch_utils import to_device

P, configs, runner, data, atom_array = setup(os.path.join(REPO, f"web_spike/inputs/{os.environ.get('TARGET', '9EBP')}_rna_only.json"), os.path.join(REPO, "web_spike/out_ref"))
m = runner.model.eval(); dev = runner.device
f = prepare_features(m, to_device(data["input_feature_dict"], dev))
names, feats = split_features(f)
trunk, diff, conf = TrunkCycle(m, f, names), DiffusionStep(m, f, names), Confidence(m, f, names)
N, A = f["restype"].shape[0], f["ref_pos"].shape[0]

@torch.no_grad()
def run(n_cycle, n_step, n_sample, seed=101):
    torch.manual_seed(seed)
    s, z = torch.zeros(N, 384, device=dev), torch.zeros(N, N, 128, device=dev)
    t0 = time.time()
    for _ in range(n_cycle):
        s_inputs, s, z, pair_z, p_lm, c_l = trunk(s, z, *feats)
    torch.cuda.synchronize(); t1 = time.time()
    sched = torch.tensor(noise_schedule(n_step), device=dev, dtype=torch.float32)
    x = sched[0] * torch.randn(n_sample, A, 3, device=dev)
    for c_last, c in zip(sched[:-1], sched[1:]):
        x = centre_random_augmentation(x_input_coords=x, N_sample=1).squeeze(-3)
        gamma = 0.8 if c > 1.0 else 0.0
        t_hat = c_last * (gamma + 1)
        x_noisy = x + 1.003 * torch.sqrt(t_hat**2 - c_last**2) * torch.randn_like(x)
        x_den = diff(x_noisy, t_hat.expand(n_sample), s_inputs, s, pair_z, p_lm, c_l, *feats)
        x = x_noisy + 1.5 * (c - t_hat) * (x_noisy - x_den) / t_hat
    torch.cuda.synchronize(); t2 = time.time()
    plddt, pae, pde = conf(x, s_inputs, s, z, *feats)
    torch.cuda.synchronize(); t3 = time.time()
    return dict(n_cycle=n_cycle, n_step=n_step, n_sample=n_sample, plddt=[round(v, 2) for v in (plddt.mean(-1) * 100).tolist()],
                mean_pae=round(pae.mean().item(), 2), t_trunk=round(t1 - t0, 2), t_diff=round(t2 - t1, 2), t_conf=round(t3 - t2, 2)), (s_inputs, s, z, x)

with torch.no_grad():
    # parity of the wrapper trunk with the model's own trunk
    r, (s_inputs, s, z, x) = run(10, 200, 5)
    si2, s2, z2 = m.get_pairformer_output(dict(f), N_cycle=10, inplace_safe=False, chunk_size=None)
    print("trunk parity: max|ds|", (s - s2).abs().max().item(), "max|dz|", (z - z2).abs().max().item(), "| z scale", z2.abs().mean().item())
print("WRAPPER", json.dumps(r))
for nc, ns in [(10, 200), (4, 50), (3, 20), (1, 20), (10, 20), (3, 200)]:
    for seed in (101, 102):
        r, _ = run(nc, ns, 1, seed); print("WRAPPER", json.dumps(r))
