"""fp16 copies of the exported graphs (fp32 inputs and outputs kept)."""
import os, onnx
from onnxruntime.transformers import float16
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onnx")
for g in ("trunk", "diffusion", "confidence"):
    m = onnx.load(os.path.join(D, f"{g}.onnx"))
    m16 = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
    onnx.save(m16, os.path.join(D, f"{g}_fp16.onnx"))
    print(g, round(os.path.getsize(os.path.join(D, f"{g}_fp16.onnx")) / 1e6), "MB")
