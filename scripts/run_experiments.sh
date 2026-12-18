#!/usr/bin/env bash
# Full experiment sweep.
#
#   scripts/run_experiments.sh main        # headline model, both GPUs
#   scripts/run_experiments.sh ablations   # controlled sweep, 2 rows at a time
#   scripts/run_experiments.sh eval        # evaluate every finished run
#   scripts/run_experiments.sh tables
#
# Every ablation row gets the SAME budget as the `lgad` row in the same sweep,
# so the ablation table is a controlled comparison.  The headline run is longer
# and is reported separately.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=.

ABL_STEPS=(1500 2000 3000)   # teacher / student / full
EVAL_N=${EVAL_N:-250}

run_main() {
  mkdir -p exp/lgad_main
  $PY -m torch.distributed.run --nproc_per_node=2 --master_port=29600 \
    -m lgad3d.train --config configs/lgad_main.yaml \
    > exp/lgad_main/run.log 2>&1
}

# train_one <config> <out_dir> <gpu> [extra overrides...]
train_one() {
  local cfg=$1 out=$2 gpu=$3; shift 3
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=$gpu $PY -m lgad3d.train --config "$cfg" \
    --override out_dir="$out" \
      phases.0.steps=${ABL_STEPS[0]} \
      phases.1.steps=${ABL_STEPS[1]} \
      phases.2.steps=${ABL_STEPS[2]} \
      log_every=100 workers=8 "$@" \
    > "$out/run.log" 2>&1
}

# Rows whose config drops the teacher phase have only two phases.
train_two_phase() {
  local cfg=$1 out=$2 gpu=$3; shift 3
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=$gpu $PY -m lgad3d.train --config "$cfg" \
    --override out_dir="$out" \
      phases.0.steps=${ABL_STEPS[1]} \
      phases.1.steps=${ABL_STEPS[2]} \
      log_every=100 workers=8 "$@" \
    > "$out/run.log" 2>&1
}

run_ablations() {
  # round 1
  train_one configs/lgad_base.yaml exp/abl_lgad 0 &
  train_two_phase configs/ablations/no_distill.yaml exp/abl_no_distill 1 &
  wait
  # round 2
  train_two_phase configs/ablations/pixel_gaussians.yaml exp/abl_pixel_gs 0 &
  train_two_phase configs/ablations/scaffold_only.yaml exp/abl_scaffold_only 1 &
  wait
  # round 3
  train_one configs/ablations/no_geo_bias.yaml exp/abl_no_geo_bias 0 &
  train_one configs/ablations/no_shared_attn.yaml exp/abl_no_shared_attn 1 &
  wait
}

run_eval() {
  local gpu=0
  for d in exp/*/; do
    [ -f "$d/last.pth" ] || continue
    local tag; tag=$(basename "$d")
    [ -f "$d/eval_val.json" ] && { echo "skip $tag (already evaluated)"; continue; }
    echo "=== eval $tag on gpu $gpu ==="
    CUDA_VISIBLE_DEVICES=$gpu $PY -m lgad3d.eval.evaluate \
      --ckpt "$d/last.pth" --split val --max-samples "$EVAL_N" \
      --tag "$tag" --dump "$d/vis" > "$d/eval.log" 2>&1 &
    gpu=$(( (gpu + 1) % 2 ))
    [ $gpu -eq 0 ] && wait
  done
  wait
}

case "${1:-}" in
  main)      run_main ;;
  ablations) run_ablations ;;
  eval)      run_eval ;;
  tables)    $PY scripts/make_tables.py ;;
  *) echo "usage: $0 {main|ablations|eval|tables}"; exit 1 ;;
esac
