#!/usr/bin/env bash
# Wait for the headline run, then do everything else unattended:
# evaluate it, train and evaluate the five ablations plus a matched-budget
# "ours" row, run the distillation analysis, make the figures and the tables.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=.
LOG=exp/finish_all.log
EVAL_N=${EVAL_N:-250}
exec >>"$LOG" 2>&1

say() { echo "[$(date '+%F %T')] $*"; }

say "waiting for the headline run to finish"
while pgrep -f "torch.distributed.run" >/dev/null; do sleep 60; done
say "headline run finished"

say "evaluating exp/lgad_v3"
CUDA_VISIBLE_DEVICES=0 $PY -m lgad3d.eval.evaluate --ckpt exp/lgad_v3/last.pth \
  --split val --max-samples "$EVAL_N" --tag lgad_v3 --dump exp/lgad_v3/vis \
  > exp/lgad_v3/eval.log 2>&1
say "  -> $?"

# ---- ablations: same budget for every row, two rows at a time --------------
ABL_T=1500; ABL_S=2000; ABL_F=3000

three() {  # config out gpu
  CUDA_VISIBLE_DEVICES=$3 $PY -m lgad3d.train --config "$1" \
    --override out_dir="$2" phases.0.steps=$ABL_T phases.1.steps=$ABL_S \
      phases.2.steps=$ABL_F log_every=200 workers=8 > "$2/run.log" 2>&1
}
two() {    # config out gpu
  CUDA_VISIBLE_DEVICES=$3 $PY -m lgad3d.train --config "$1" \
    --override out_dir="$2" phases.0.steps=$ABL_S phases.1.steps=$ABL_F \
      log_every=200 workers=8 > "$2/run.log" 2>&1
}

for d in abl_lgad abl_no_distill abl_pixel_gs abl_scaffold_only abl_no_geo_bias abl_no_shared_attn; do
  mkdir -p "exp/$d"
done

say "ablations round 1: lgad (matched budget) | no_distill"
three configs/lgad_base.yaml              exp/abl_lgad        0 &
two   configs/ablations/no_distill.yaml   exp/abl_no_distill  1 &
wait
say "round 1 done"

say "ablations round 2: pixel_gaussians | scaffold_only"
two configs/ablations/pixel_gaussians.yaml exp/abl_pixel_gs       0 &
two configs/ablations/scaffold_only.yaml   exp/abl_scaffold_only  1 &
wait
say "round 2 done"

say "ablations round 3: no_geo_bias | no_shared_attn"
three configs/ablations/no_geo_bias.yaml    exp/abl_no_geo_bias    0 &
three configs/ablations/no_shared_attn.yaml exp/abl_no_shared_attn 1 &
wait
say "round 3 done"

# ---- evaluate every ablation ----------------------------------------------
say "evaluating ablations"
gpu=0
for d in exp/abl_*/; do
  [ -f "$d/last.pth" ] || { say "  no checkpoint in $d"; continue; }
  tag=$(basename "$d")
  CUDA_VISIBLE_DEVICES=$gpu $PY -m lgad3d.eval.evaluate --ckpt "$d/last.pth" \
    --split val --max-samples "$EVAL_N" --tag "$tag" > "$d/eval.log" 2>&1 &
  gpu=$(( (gpu + 1) % 2 ))
  [ $gpu -eq 0 ] && wait
done
wait
say "ablation evaluation done"

# ---- analyses, figures, tables --------------------------------------------
say "distillation analysis"
CUDA_VISIBLE_DEVICES=0 $PY scripts/analyze_distillation.py \
  --ckpts exp/lgad_v3/last.pth exp/abl_lgad/last.pth exp/abl_no_distill/last.pth \
  --teacher-ref exp/lgad_v3/last.pth --n 80 --out docs/distillation.json

say "figures"
CUDA_VISIBLE_DEVICES=0 $PY scripts/visualize.py --ckpt exp/lgad_v3/last.pth \
  --out exp/figures --n 6

say "tables"
$PY scripts/make_tables.py --glob "exp/*/eval_val*.json" --out docs/results.md

say "ALL DONE"
