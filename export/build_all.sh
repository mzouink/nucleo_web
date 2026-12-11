#!/bin/bash
# Export, check and package every target in targets.tsv whose PyTorch reference run exists (smallest first).
# Per target: export_onnx.py (CPU) -> verify_onnx.py (onnxruntime parity with PyTorch) -> pack_target.py -> web/targets/<id>/.
H=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$H")
export PATH=/groups/scicompsoft/home/zouinkhim/miniconda3/envs/nucleo_bw/bin:$PATH PYTHONPATH=$REPO EXPORTER=legacy
cd "$REPO"; mkdir -p "$H/build_logs"
while read -r t n c; do
  [ -f "$H/web/targets/$t/confidence_q6.json" ] && [ -f "$H/build_logs/$t.ok" ] && continue
  [ -f "$H/out_native/${t}_rna_only/top_5_by_plddt/manifest.tsv" ] || { echo "$t: no reference run yet"; continue; }
  L="$H/build_logs/$t.log"; s=$(date +%s)
  if [ "$t" != 9EBP ]; then
    TARGET=$t timeout 5400 python web_spike/export_onnx.py > "$L" 2>&1 || { echo "$t $n nt: EXPORT FAILED ($(tail -1 "$L" | cut -c1-120))"; rm -rf "$H/onnx_t/$t"; continue; }
    TARGET=$t timeout 3600 python web_spike/verify_onnx.py >> "$L" 2>&1 || { echo "$t $n nt: PARITY RUN FAILED"; rm -f "$H/onnx_t/$t"/*.onnx; continue; }
  fi
  python web_spike/pack_target.py "$t" >> "$L" 2>&1 || { echo "$t $n nt: PACK FAILED ($(tail -1 "$L" | cut -c1-160))"; continue; }
  rm -f "$H/onnx_t/$t"/*.onnx; touch "$H/build_logs/$t.ok"
  echo "$t $n nt: ok in $(( $(date +%s) - s )) s, $(du -sh "$H/web/targets/$t" | cut -f1) | $(grep -o 'max|d|=[0-9.e+-]*' "$L" | tr '\n' ' ')"
done < "$H/targets.tsv"
