"""Small-download variants of the three graphs: weights stored as b-bit integers with one scale per channel, gzipped.

For each graph g and bit width b this writes, in onnx/:
  g_q{b}.onnx     the graph, its large tensors declared as external data "g_q{b}.data"
  g_q{b}.bin.gz   the download: quantised weights (int8 + float32 scales) and the other large tensors, gzipped
  g_q{b}.json     where each tensor sits in the download and in the external data
  g_q{b}.data     the external data as the page rebuilds it (fp32), for checking in onnxruntime; not uploaded
The page downloads .onnx + .json + .bin.gz, rebuilds the fp32 external data and runs the usual fp32 graph.
"""
import sys, os, json, gzip, numpy as np, onnx
from onnx import numpy_helper, TensorProto
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onnx")


def quantise(a, bits):
    """Best of channel axis 0 / last: returns (axis, scales float32[C], q int8 like a)."""
    L = 2 ** (bits - 1) - 1; best = None
    for axis in {0, a.ndim - 1}:
        W = np.moveaxis(a, axis, 0).reshape(a.shape[axis], -1); mx = np.maximum(np.abs(W).max(1, keepdims=True), 1e-12)
        bq = bs = be = None
        for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
            sc = mx * frac / L; q = np.clip(np.rint(W / sc), -L, L); err = ((q * sc - W) ** 2).sum(1, keepdims=True)
            if be is None: bq, bs, be = q, sc, err
            else:
                m = err < be; bq = np.where(m, q, bq); bs = np.where(m, sc, bs); be = np.where(m, err, be)
        if best is None or be.sum() < best[0]:
            best = (be.sum(), axis, bs[:, 0].astype(np.float32), np.moveaxis(bq.reshape(np.moveaxis(a, axis, 0).shape), 0, axis).astype(np.int8))
    return best[1], best[2], best[3]


for bits in [int(b) for b in sys.argv[1:]] or [8, 6]:
    for g in ("trunk", "diffusion", "confidence"):
        m = onnx.load(os.path.join(D, f"{g}.onnx")); tag = f"{g}_q{bits}"
        blob, data, entries = [], [], []; bo = do = 0
        for t in m.graph.initializer:
            a = numpy_helper.to_array(t)
            if a.nbytes < 1024:
                continue
            e = {"name": t.name, "off": do, "len": a.nbytes, "src": bo}
            if a.dtype == np.float32 and a.ndim >= 2 and a.size >= 4096:
                axis, sc, q = quantise(a, bits)
                e.update(kind="q", shape=list(a.shape), axis=axis)
                rec = np.moveaxis(q.astype(np.float32), axis, 0) * sc.reshape(-1, *[1] * (a.ndim - 1))
                rec = np.ascontiguousarray(np.moveaxis(rec, 0, axis), dtype=np.float32)
                parts = [sc.tobytes(), np.ascontiguousarray(q).tobytes()]
            else:
                e.update(kind="raw"); rec = a; parts = [np.ascontiguousarray(a).tobytes()]
            for p in parts: blob.append(p); bo += len(p)
            data.append(rec.tobytes()); do += a.nbytes
            entries.append(e)
            for fld in ("raw_data", "float_data", "int32_data", "int64_data", "double_data"): t.ClearField(fld)
            t.data_location = TensorProto.EXTERNAL; del t.external_data[:]
            for k, v in (("location", tag + ".data"), ("offset", str(e["off"])), ("length", str(e["len"]))):
                kv = t.external_data.add(); kv.key, kv.value = k, v
        onnx.save(m, os.path.join(D, tag + ".onnx"))
        open(os.path.join(D, tag + ".data"), "wb").write(b"".join(data))
        raw = b"".join(blob)
        with gzip.GzipFile(os.path.join(D, tag + ".bin.gz"), "wb", compresslevel=6, mtime=0) as fh: fh.write(raw)
        json.dump({"data": tag + ".data", "data_bytes": do, "blob_bytes": bo, "bits": bits, "entries": entries}, open(os.path.join(D, tag + ".json"), "w"))
        sz = lambda n: os.path.getsize(os.path.join(D, n)) / 1e6
        print(f"{tag}: graph {sz(tag + '.onnx'):.1f} MB + weights {sz(tag + '.bin.gz'):.0f} MB gz (blob {bo/1e6:.0f} MB, fp32 data {do/1e6:.0f} MB), {sum(e['kind']=='q' for e in entries)} quantised / {len(entries)} external tensors", flush=True)
