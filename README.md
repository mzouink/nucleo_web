# Nucleo in the browser

A static page that runs [Nucleo](https://github.com/RNA-Structure-AI-HHMI/nucleo) RNA structure prediction in the
browser: the trunk, diffusion and confidence stages run as three ONNX graphs with onnxruntime-web (WebGPU when the
browser has a GPU adapter, multi-threaded WebAssembly otherwise). No server takes part in the prediction.

Live page: https://mzouink.github.io/nucleo_web/

The page shows the inputs and outputs of each stage, a live 3D view of the structure during denoising, and how pLDDT
and RMSD change as you add trunk recycles and diffusion steps.

## Layout

| Path | What it is |
|---|---|
| `site/` | the deployed page: `index.html`, `app.js`, `sw.js` (cross-origin isolation for WebAssembly threads), `vendor/` (onnxruntime-web 1.30.0, 3Dmol), the target's input features and reference structure |
| `export/` | the scripts that produce the ONNX graphs and the site data from a Nucleo checkout |
| `tests/` | a local server and a scripted headless-Chrome run of the page |
| `.github/workflows/pages.yml` | deploys `site/` to GitHub Pages on every push to `main` |

## Models

The weights are not in this repository. The page downloads them from Hugging Face
(`MODEL_BASE` in `site/app.js`, currently https://huggingface.co/zouinkhim/nucleo-onnx-web) and keeps them in the
browser cache. The menu at the top right picks the copy:

| Choice | Download | Notes |
|---|---|---|
| 6-bit (default) | 141 MB | weights as 6-bit integers, rebuilt to fp32 in the page |
| 8-bit | 190 MB | same, 8-bit; matches fp32 on the test target |
| fp16 | 860 MB | WebGPU only; not yet verified numerically |
| fp32 | 1.7 GB | the original export |

When the model files change, bump the cache name in `fetchModel` (`site/app.js`) so browsers drop their old copies.

## Run locally

```bash
cd site && python3 ../tests/serve.py 8765      # then open http://localhost:8765/
cd tests && npm install && node test_site.mjs "ep=wasm&auto=run,recycle,steps" site.png
```

URL parameters: `ep=webgpu|wasm`, `w=q6|q8`, `fp=32|16`, `steps=<diffusion steps of the first run>`,
`models=<base URL of the model files>`, `auto=run,recycle,steps` (scripted clicks, for tests).

## Re-exporting the models

The scripts in `export/` expect to sit in a folder named `web_spike/` inside a Nucleo checkout with its environment
and weights installed (they import the Nucleo code and write to `web_spike/onnx/` and `web_spike/web/`):

```bash
EXPORTER=legacy python web_spike/export_onnx.py     # three fp32 graphs + reference inputs/outputs
python web_spike/verify_onnx.py                     # parity with PyTorch in onnxruntime
python web_spike/build_quant.py 8 6                 # 8- and 6-bit downloads (gzip the *_q?.onnx afterwards)
python web_spike/make_web_inputs.py                 # features.bin / features.json
python web_spike/make_site_data.py                  # target.json (atoms + reference structure)
```

## Limits

- One fixed target (9EBP RNA, 81 nt): the graphs are exported with this target's shapes.
- One sample per update; the chemical reactivity head is not exported; no relaxation.
- The RMSD reference is a full native Nucleo prediction of the same input, not the experimental structure.

## Licence

Nucleo and its weights are Apache 2.0 (Stanford University, Howard Hughes Medical Institute and NVIDIA); the exported
graphs derive from them. onnxruntime-web is MIT and 3Dmol.js is BSD-3-Clause.
