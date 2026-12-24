#!/usr/bin/env bash
# Score one ORNet on the full GoPro test set (1,111 images, 8 lambda values).
# usage: bash scripts/test.sh <name in the CSV> <ORNet checkpoint>
#   e.g. bash scripts/test.sh SADFM experiments/sadfm/stage2/checkpoints/model_train_30000.pkl
# Run tools/run_fftformer.py first. Afterwards:  python tools/compare.py
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/gopro_test}
python tools/evaluate.py --method "${1:?name}" --ornet "${2:?checkpoint}" \
    --input_dir "$DATA/fftformer" --gt_dir "$DATA/gt"
