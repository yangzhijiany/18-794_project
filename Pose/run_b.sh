#!/usr/bin/env bash
# Group B: reproduces the final runs from the project root.
#   B         = state stream + motion stream + cached RGB feature in one model, six-class data only, lambda_motion = 0
#   control   = the same fusion head on the RGB feature alone (--arch rgb)
#   analysis  = quality-aware fusion (Pose/quality_fusion.py) of the RGB-only run and the pose-only B run, trained on val
# Usage:
#   bash Pose/run_b.sh                          # shared fine-tuned RGB features (README: Shared RGB features)
#   bash Pose/run_b.sh runs/rgb_frozen frozen   # frozen GSF features, extracted here if missing
# Runs: b_rgb_<tag>_s<seed> (B), rgb_only_<tag>_s<seed>, b_w64_s<seed> (pose only), b_qfusion_<tag>_s<seed>
# (quality-aware fusion); seeds SEEDS="0 1 2".
# Ablations: PRETRAIN=1 also trains B with pose encoders pretrained on Gym99 (b_rgb_pt_<tag>_s<seed>);
#            RGB_DROPOUT=0.5 also trains B with that RGB dropout (b_rgb_<tag>_rd_s<seed>).
# Outputs: runs/two_stream/<name>/ (see README, two-stream section).
set -euo pipefail
RGB_DIR=${1:-runs/expA/rgb_cache/finetuned}
TAG=${2:-ft}
SEEDS=${SEEDS:-"0 1 2"}
PRETRAIN=${PRETRAIN:-0}
RGB_DROPOUT=${RGB_DROPOUT:-0}
PY=${PY:-python}
INIT=runs/two_stream/pt_b_w64/pretrained.pt
export PYTORCH_ENABLE_MPS_FALLBACK=1

$PY -m Pose.train_two_stream prepare
$PY -m Pose.check_two_stream | tail -n 1          # must print ALL CHECKS PASSED

if [ "$RGB_DIR" = runs/rgb_frozen ] && [ ! -f runs/rgb_frozen/features_train.pt ]; then
  [ -f something-v1_resnet50_16frames.pth.tar ] || { echo "GSF checkpoint missing: see README (RGB, Pretrained weights)"; exit 1; }
  $PY -m Pose.fetch_gym_rgb                        # the 2,851 six-class clips, about 850 MB
  $PY -m Pose.extract_rgb_features --out runs/rgb_frozen
fi
[ -f "$RGB_DIR/features_train.pt" ] || { echo "No RGB features in $RGB_DIR: see README (Shared RGB features)"; exit 1; }

if [ "$PRETRAIN" = 1 ] && [ ! -f "$INIT" ]; then    # pose encoders pretrained on all 99 Gym99 classes
  $PY -m Pose.train_two_stream build-pretrain       # (no clip from the val/test source videos)
  $PY -m Pose.train_two_stream pretrain --name pt_b_w64 --width 64 --epochs 30
fi

run() {  # name, then train arguments
  local name=$1; shift
  [ -f "runs/two_stream/$name/DONE" ] || $PY -m Pose.train_two_stream train --name "$name" "$@"
  $PY -m Pose.train_two_stream eval --run "runs/two_stream/$name" --split val
  $PY -m Pose.train_two_stream eval --run "runs/two_stream/$name" --split test
  $PY -m Pose.train_two_stream features --run "runs/two_stream/$name"
}

COMMON="--class-weight balanced --width 64 --epochs 120 --rgb-dir $RGB_DIR"
for s in $SEEDS; do
  run "rgb_only_${TAG}_s$s" --arch rgb $COMMON --seed "$s"
  run "b_w64_s$s"           --arch b   --class-weight balanced --width 64 --epochs 120 --seed "$s"
  $PY -m Pose.quality_fusion --rgb-run "runs/two_stream/rgb_only_${TAG}_s$s" \
      --pose-run "runs/two_stream/b_w64_s$s" --name "b_qfusion_${TAG}_s$s"
  run "b_rgb_${TAG}_s$s"    --arch b   $COMMON --seed "$s"
  if [ "$PRETRAIN" = 1 ]; then
    run "b_rgb_pt_${TAG}_s$s" --arch b $COMMON --seed "$s" --init "$INIT"
  fi
  if [ "$RGB_DROPOUT" != 0 ]; then
    run "b_rgb_${TAG}_rd_s$s" --arch b $COMMON --seed "$s" --rgb-dropout "$RGB_DROPOUT"
  fi
done
$PY -m Pose.analyze_two_stream summary          # mean accuracy and balanced accuracy of every run
