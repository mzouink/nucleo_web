"""Export the three graphs to ONNX (fp32), save reference inputs/outputs, and report the ops used."""
import sys, os, json, collections, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from wrappers import *
import numpy as np, onnx
from nucleo.utils.torch_utils import to_device
warnings.filterwarnings("ignore")
from torch.onnx import register_custom_op_symbolic
from torch.onnx import symbolic_helper as sh


def _asinh(g, x):  # asinh(x) = sign(x) * log(|x| + sqrt(x^2 + 1)), stable for large negative x
    ax = g.op("Abs", x)
    one = g.op("Constant", value_t=torch.tensor(1.0))
    return g.op("Mul", g.op("Sign", x), g.op("Log", g.op("Add", ax, g.op("Sqrt", g.op("Add", g.op("Mul", x, x), one)))))


register_custom_op_symbolic("aten::asinh", _asinh, 18)

_orig_unfold = torch.Tensor.unfold


def _unfold_static(x, dimension, size, step):
    """Tensor.unfold as an index_select with constant indices (the exporter cannot unfold a dynamically padded tensor)."""
    dim = dimension % x.dim()
    n = int(x.shape[dim])
    starts = torch.arange(0, n - size + 1, step)
    idx = (starts[:, None] + torch.arange(size)[None]).reshape(-1).to(x.device)
    out = x.index_select(dim, idx).reshape(*x.shape[:dim], len(starts), size, *x.shape[dim + 1:])
    nd = out.dim()
    return out.permute(*[i for i in range(nd) if i != dim + 1], dim + 1)


_t = torch.randn(3, 37, 5)
assert torch.equal(_unfold_static(_t, 1, 8, 3), _orig_unfold(_t, 1, 8, 3)) and torch.equal(_unfold_static(_t, -1, 2, 2), _orig_unfold(_t, -1, 2, 2))
LEGACY = os.environ.get('EXPORTER', 'dynamo') != 'dynamo'
if LEGACY:
    torch.Tensor.unfold = _unfold_static

# The atom-window pad mask and attention bias depend on shapes only. Traced, the exporter's shape inference fails on
# them, so they are built with tracing paused and enter the graph as constants.
import contextlib
import nucleo.model.modules.primitives as PR
import nucleo.model.modules.transformer as TR


@contextlib.contextmanager
def no_trace():
    st = torch._C._get_tracing_state()
    torch._C._set_tracing_state(None)
    try:
        yield
    finally:
        torch._C._set_tracing_state(st)


_orig_qk, _orig_dense = PR.rearrange_qk_to_dense_trunk, PR.rearrange_to_dense_trunk


def _static_shape(t):
    return tuple(int(d) for d in t.shape)


def _qk_static(q, k, dim_q, dim_k, n_queries=32, n_keys=128, compute_mask=True):
    cp = lambda d: list(d) if isinstance(d, list) else d
    out_q, out_k, info = _orig_qk(q, k, cp(dim_q), cp(dim_k), n_queries, n_keys, False)
    with no_trace():
        dq = [torch.zeros(_static_shape(t)) for t in q] if isinstance(q, list) else torch.zeros(_static_shape(q))
        dk = [torch.zeros(_static_shape(t)) for t in k] if isinstance(k, list) else torch.zeros(_static_shape(k))
        _, _, info = _orig_qk(dq, dk, cp(dim_q), cp(dim_k), n_queries, n_keys, compute_mask)
        info = {a: (int(b) if not torch.is_tensor(b) and b is not None else b) for a, b in info.items()}
    return out_q, out_k, info


def _dense_static(q, k, v, n_queries, n_keys, attn_bias=None, inf=1e10):
    if attn_bias is None:
        with no_trace():
            sh = _static_shape(q)
            attn_bias = torch.zeros(*(1,) * len(sh[:-2]), sh[-2], sh[-2])
    return _orig_dense(q, k, v, n_queries, n_keys, attn_bias, inf)


# Static shapes: read sizes with tracing paused, so every size in the trace is a constant and no shape arithmetic
# (which the legacy exporter's shape inference fails on) enters the graph.
_shape_get, _size_orig, _numel_orig = torch.Tensor.shape.__get__, torch.Tensor.size, torch.Tensor.numel


def _shape(self):
    with no_trace():
        return _shape_get(self)


def _size(self, dim=None):
    with no_trace():
        return _size_orig(self) if dim is None else _size_orig(self, dim)


def _numel(self):
    with no_trace():
        return _numel_orig(self)


_permute_orig = torch.Tensor.permute


def _permute(self, *dims):
    """permute with non-negative axes: the exporter's transpose-fusion peephole reads out of bounds on negative ones."""
    if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
        dims = tuple(dims[0])
    nd = self.dim()
    return _permute_orig(self, *[int(d) % nd for d in dims])


_einsum_orig = torch.einsum


def _einsum(eq, *ops):
    """The model's einsums as permute + matmul: onnxruntime-web's WebGPU Einsum shader fails on these equations."""
    eq = eq.replace(" ", "")
    out = None
    if eq == "...bac,...dae->...bdce" and ops[0].dim() == 3 and ops[1].dim() == 3:
        a, b = ops; B, A, C = a.shape; Dd, _, E = b.shape
        out = (a.permute(0, 2, 1).reshape(B * C, A) @ b.permute(1, 0, 2).reshape(A, Dd * E)).reshape(B, C, Dd, E).permute(0, 2, 1, 3)
    elif eq == "...abc,...adc->...bdc" and ops[0].dim() == 3 and ops[1].dim() == 3:
        a, b = ops
        out = (a.permute(2, 1, 0) @ b.permute(2, 0, 1)).permute(1, 2, 0)
    elif eq == "...ijh,...mjhc->...mihc" and ops[0].dim() == 3 and ops[1].dim() == 4:
        w, v = ops
        out = (w.permute(2, 0, 1) @ v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    elif eq == "...nc,ncb->...nb":
        x, w = ops
        out = (x.unsqueeze(-2) @ w).squeeze(-2)
    if out is None:
        print("[einsum] not rewritten:", eq, [tuple(o.shape) for o in ops])
        return _einsum_orig(eq, *ops)
    with no_trace():
        ref = _einsum_orig(eq, *ops)
        assert out.shape == ref.shape and torch.allclose(out.float(), ref.float(), rtol=1e-4, atol=1e-4 * float(ref.abs().max() + 1e-6)), eq
    return out


def _const_factory(fill):
    def fn(x, *size, **kw):
        if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
            size = tuple(size[0])
        with no_trace():
            return torch.full(tuple(int(d) for d in size), fill, dtype=kw.get("dtype") or x.dtype, device=x.device)
    return fn


if LEGACY:
    # the whole-graph shape inference pass segfaults on these graphs; per-node inference is enough
    torch._C._jit_pass_onnx_graph_shape_type_inference = lambda *a, **k: None
    torch.Tensor.shape, torch.Tensor.size, torch.Tensor.numel = property(_shape), _size, _numel
    torch.Tensor.permute = _permute
    torch.einsum = _einsum
    torch.Tensor.new_ones, torch.Tensor.new_zeros = _const_factory(1.0), _const_factory(0.0)
    PR.rearrange_qk_to_dense_trunk = TR.rearrange_qk_to_dense_trunk = _qk_static
    PR.rearrange_to_dense_trunk = _dense_static
TARGET = os.environ.get("TARGET", "")   # TARGET=<id> exports that target into onnx_t/<id>; unset is the original 9EBP export into onnx/
OUT = os.path.join(REPO, "web_spike/onnx_t", TARGET) if TARGET else os.path.join(REPO, "web_spike/onnx"); os.makedirs(OUT, exist_ok=True)
P, configs, runner, data, atom_array = setup(os.path.join(REPO, f"web_spike/inputs/{TARGET or '9EBP'}_rna_only.json"), os.path.join(REPO, "web_spike/out_ref"), device="cpu")
m = runner.model.eval().float()
f = prepare_features(m, to_device(data["input_feature_dict"], torch.device("cpu")))
names, feats = split_features(f)
N, A = f["restype"].shape[0], f["ref_pos"].shape[0]
S = 1
torch.manual_seed(0)
with torch.no_grad():
    trunk, diff, conf = TrunkCycle(m, f, names), DiffusionStep(m, f, names), Confidence(m, f, names)
    s0, z0 = torch.zeros(N, 384), torch.zeros(N, N, 128)
    torch.manual_seed(0); t_out = trunk(s0, z0, *feats)          # cycle 1
    torch.manual_seed(0); t_out2 = trunk(t_out[1], t_out[2], *feats)  # cycle 2: non-trivial recycling inputs
    s_inputs, s, z, pair_z, p_lm, c_l = t_out2
    x_noisy = 30.0 * torch.randn(S, A, 3); t_hat = torch.full((S,), 30.0)
    d_out = diff(x_noisy, t_hat, s_inputs, s, pair_z, p_lm, c_l, *feats)
    c_out = conf(d_out, s_inputs, s, z, *feats)
    graphs = {
        "trunk": (trunk, (t_out[1], t_out[2], *feats), ["s_prev", "z_prev"], ["s_inputs", "s", "z", "pair_z", "p_lm", "c_l"], t_out2),
        "diffusion": (diff, (x_noisy, t_hat, s_inputs, s, pair_z, p_lm, c_l, *feats), ["x_noisy", "t_hat", "s_inputs", "s", "pair_z", "p_lm", "c_l"], ["x_denoised"], (d_out,)),
        "confidence": (conf, (d_out, s_inputs, s, z, *feats), ["x_pred", "s_inputs", "s", "z"], ["atom_plddt", "pae", "pde"], c_out),
    }
    only = sys.argv[1:] if len(sys.argv) > 1 and sys.argv[1] in graphs else list(graphs)
    for g in only:
        mod, args, in_names, out_names, ref = graphs[g]
        in_names = in_names + names
        path = os.path.join(OUT, f"{g}.onnx")
        torch.manual_seed(0)
        if os.environ.get("EXPORTER", "dynamo") == "dynamo":
            prog = torch.onnx.export(mod, args, input_names=in_names, output_names=out_names, opset_version=18, dynamo=True, optimize=True, verbose=False)
            prog.save(path, external_data=False)
        else:
            torch.onnx.export(mod, args, path, input_names=in_names, output_names=out_names, opset_version=18, dynamo=False, do_constant_folding=True)
        mp = onnx.load(path)
        nfix = 0
        for node in mp.graph.node:  # ONNX Transpose takes no negative axes; the exporter passes permute(-1, ...) through
            if node.op_type == "Transpose":
                for a in node.attribute:
                    if a.name == "perm" and any(v < 0 for v in a.ints):
                        r = len(a.ints); new = [v % r for v in a.ints]; del a.ints[:]; a.ints.extend(new); nfix += 1
        if nfix:
            onnx.save(mp, path); print(f"[{g}] normalised {nfix} negative Transpose perms")
        used = [i.name for i in mp.graph.input]
        ops = collections.Counter(n.op_type for n in mp.graph.node)
        np.savez(os.path.join(OUT, f"{g}.ref.npz"), **{k: v.numpy() for k, v in zip(in_names, args) if k in used},
                 **{"OUT_" + k: v.numpy() for k, v in zip(out_names, ref)})
        print(f"[{g}] {os.path.getsize(path)/1e6:.0f} MB, nodes={len(mp.graph.node)}, inputs used={len(used)}/{len(in_names)}")
        print(f"[{g}] inputs:", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type) for i in mp.graph.input])
        print(f"[{g}] ops:", dict(ops.most_common()))
