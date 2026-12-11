"""Parity of the exported graphs with the PyTorch reference outputs in onnxruntime (CPU). Usage: verify_onnx.py [suffix]"""
import sys, os, time, numpy as np, onnxruntime as ort
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onnx")
if os.environ.get("TARGET"): D = os.path.join(os.path.dirname(D), "onnx_t", os.environ["TARGET"])
suf = sys.argv[1] if len(sys.argv) > 1 else ""
for g in ("trunk", "diffusion", "confidence"):
    ref = np.load(os.path.join(D, f"{g}.ref.npz"))
    so = ort.SessionOptions(); so.log_severity_level = 3
    t0 = time.time(); sess = ort.InferenceSession(os.path.join(D, f"{g}{suf}.onnx"), so, providers=["CPUExecutionProvider"]); t1 = time.time()
    feed = {i.name: ref[i.name] for i in sess.get_inputs()}
    out = sess.run(None, feed); t2 = time.time()
    msg = []
    for o, v in zip(sess.get_outputs(), out):
        r = ref["OUT_" + o.name]
        msg.append(f"{o.name}: max|d|={np.abs(v - r).max():.3g} (ref absmean {np.abs(r).mean():.3g}, nan={int(np.isnan(v).sum())})")
    print(f"[{g}{suf}] load {t1-t0:.1f}s run {t2-t1:.2f}s | " + "; ".join(msg))
