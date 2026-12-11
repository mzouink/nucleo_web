"""Pack the feature tensors the three graphs read into web/features.bin + features.json, and link the models."""
import os, json, numpy as np, onnx
H = os.path.dirname(os.path.abspath(__file__)); D, W = os.path.join(H, "onnx"), os.path.join(H, "web")
state = {"s_prev", "z_prev", "x_noisy", "t_hat", "s_inputs", "s", "z", "pair_z", "p_lm", "c_l", "x_pred"}
man, blob, off = {"features": {}, "graphs": {}}, [], 0
for g in ("trunk", "diffusion", "confidence"):
    ref = np.load(os.path.join(D, f"{g}.ref.npz"))
    m = onnx.load(os.path.join(D, f"{g}.onnx"), load_external_data=False)
    man["graphs"][g] = {"inputs": [i.name for i in m.graph.input], "outputs": [o.name for o in m.graph.output]}
    for i in m.graph.input:
        if i.name in state or i.name in man["features"]:
            continue
        a = np.ascontiguousarray(ref[i.name]); pad = (-off) % 8
        blob.append(b"\0" * pad); off += pad
        man["features"][i.name] = {"dtype": str(a.dtype), "shape": list(a.shape), "offset": off, "nbytes": a.nbytes}
        blob.append(a.tobytes()); off += a.nbytes
man["N_token"], man["N_atom"] = 81, 1734
open(os.path.join(W, "features.bin"), "wb").write(b"".join(blob))
json.dump(man, open(os.path.join(W, "features.json"), "w"))
os.makedirs(os.path.join(W, "models"), exist_ok=True)
for f in os.listdir(D):
    if f.endswith(".onnx"):
        dst = os.path.join(W, "models", f)
        if not os.path.lexists(dst): os.symlink(os.path.join(D, f), dst)
print({k: (v["dtype"], v["shape"]) for k, v in man["features"].items()}, off / 1e6, "MB")
