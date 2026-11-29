#!/usr/bin/env bash
# Group B: reproduces the final runs from the project root.
#   B       = state stream + motion stream (pretrained on Gym99) + cached RGB feature, lambda_motion = 0
#   control = the same fusion head on the RGB feature alone (--arch rgb)
# Usage:
#   bash Pose/run_b.sh                      # frozen GSF features, written to runs/rgb_frozen
#   bash Pose/run_b.sh <rgb_dir> <tag>      # other RGB features (Penn format), e.g. fine-tuned GSF
# Runs: b_rgb_pt[_<tag>]_s<seed> (B) and rgb_only_<tag or w64>_s<seed> (control).
# Seeds: SEEDS="0 1 2" (default). Outputs: runs/two_stream/<name>/ (see README, two-stream section).
set -euo pipefail
RGB_DIR=${1:-runs/rgb_frozen}
TAG=${2:-}
B_NAME=b_rgb_pt${TAG:+_$TAG}
RGB_NAME=rgb_only_${TAG:-w64}
SEEDS=${SEEDS:-"0 1 2"}
PY=${PY:-python}
INIT=runs/two_stream/pt_b_w64/pretrained.pt
export PYTORCH_ENABLE_MPS_FALLBACK=1

$PY -m Pose.train_two_stream prepare
$PY -m Pose.check_two_stream | tail -n 1          # must print ALL CHECKS PASSED

# Pose encoders pretrained on all 99 Gym99 classes (no clip from val/test source videos)
if [ ! -f "$INIT" ]; then
  $PY -m Pose.train_two_stream build-pretrain
  $PY -m Pose.train_two_stream pretrain --name pt_b_w64 --width 64 --epochs 30
fi

# Frozen GSF (Something-Something V1) features, only when no other RGB folder is given
if [ "$RGB_DIR" = runs/rgb_frozen ] && [ ! -f runs/rgb_frozen/features_train.pt ]; then
  [ -f something-v1_resnet50_16frames.pth.tar ] || { echo "GSF checkpoint missing: see README (RGB, Pretrained weights)"; exit 1; }
  $PY -m Pose.fetch_gym_rgb                        # the 2,851 six-class clips, about 850 MB
  $PY -m Pose.extract_rgb_features --out runs/rgb_frozen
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
  run "${RGB_NAME}_s$s" --arch rgb $COMMON --seed "$s"
  run "${B_NAME}_s$s"   --arch b   $COMMON --seed "$s" --init "$INIT"
done
$PY -m Pose.analyze_two_stream summary          # mean accuracy and balanced accuracy of every run
