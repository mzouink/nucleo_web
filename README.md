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

## Targets

The page folds any of the targets in `site/targets/` (menu at the top, or `?t=<id>`): the 14 public evaluation targets
of Nucleo with at most 150 nucleotides, RNA chains only, no alignment, templates or ligands. Each folder holds

- `features.bin.gz`, `features.json`: the input features of that target;
- `target.json`: atoms, the PyTorch Nucleo structure (top-1 of a full run), the experimental structure and the
  PyTorch structure's TM-score and lDDT against it;
- `trunk|diffusion|confidence.onnx.gz`: the graphs for that target's sizes, without weights;
- `*_q6.json`, `*_q8.json`: where each of the graph's tensors sits in the shared weight files.

The weights are the same for every target and are downloaded once, from Hugging Face.

## Rebuilding

The scripts in `export/` expect to sit in a folder named `web_spike/` inside a Nucleo checkout with its environment,
weights and evaluation references installed (they import the Nucleo code):

```bash
# shared weights, once (from the 9EBP export)
EXPORTER=legacy python web_spike/export_onnx.py     # three fp32 graphs + reference inputs/outputs -> web_spike/onnx/
python web_spike/verify_onnx.py                     # parity with PyTorch in onnxruntime
python web_spike/build_quant.py 8 6                 # 8- and 6-bit weight files

# every target in web_spike/targets.tsv (id, nucleotides, chains); inputs in web_spike/inputs/<id>_rna_only.json
web_spike/run_native_all.sh                         # PyTorch reference predictions (GPU)
web_spike/build_all.sh                              # export, parity check, package -> web_spike/web/targets/<id>/
node tests/score_refs.mjs web_spike/web             # score the references, write targets/index.json
node tests/make_demo.mjs web_spike/web               # the run shown to phones -> targets/<id>/demo.json.gz (local server on 8765)
node tests/check_metrics.mjs <pdb dir> <reference>  # the page's TM-score against USalign
```

Phones cannot hold the model in memory (about 4 GB while loading), so on a phone the page loads nothing and shows a warning with a run computed beforehand in desktop Chrome with the 8-bit weights: Run, 4 × "+1 trunk recycle", 5 × "+10 diffusion steps". `?demo=1` shows that view on any device, `?demo=0` forces the live model.

## Limits

- Fixed targets: each graph is exported with one target's shapes, so changing target rebuilds the sessions.
- One sample per update; the chemical reactivity head is not exported; no relaxation.
- TM-score and lDDT are computed in the page (`site/metrics.js`): TM-score over C1' atoms, residue for residue; lDDT over
  all atoms without a stereochemistry check. They are not the benchmark's numbers.
- The unquantised fp32 and fp16 graphs exist for 9EBP only.

## Licence

Nucleo and its weights are Apache 2.0 (Stanford University, Howard Hughes Medical Institute and NVIDIA); the exported
graphs derive from them. onnxruntime-web is MIT and 3Dmol.js is BSD-3-Clause.
