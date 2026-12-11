#!/bin/bash
# PyTorch reference predictions (RNA only, 10 recycles, 200 steps, 5 samples, seed 101) for every target in targets.tsv.
H=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$H")
export PATH=/groups/scicompsoft/home/zouinkhim/miniconda3/envs/nucleo_bw/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1
cd "$REPO"
while read -r t n c; do
  [ -f "$H/out_native/${t}_rna_only/top_5_by_plddt/manifest.tsv" ] && continue
  python runner/predict_rna.py --use_wandb False --input_json_path "$H/inputs/${t}_rna_only.json" --dump_dir "$H/out_native" \
    --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp --seeds 101 --sample_diffusion.N_sample 5 \
    --ranking.top_n 5 --ranking.rank_by plddt --allow_missing_protein_msa True --sample_diffusion.N_step 200 \
    --need_atom_confidence True > "$H/out_native/$t.log" 2>&1
  echo "$t $n nt: $([ -f "$H/out_native/${t}_rna_only/top_5_by_plddt/manifest.tsv" ] && echo ok || echo FAILED)"
done < "$H/targets.tsv"
