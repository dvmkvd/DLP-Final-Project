#!/usr/bin/env bash
# Train both stages of one method.   usage: bash scripts/train.sh sadfm|sadfm_no_trust|cfmg
# Default batch sizes need about 80 GB. On a 40 GB GPU:  LOW_MEM=1 bash scripts/train.sh sadfm
# (half the batch, 2 accumulation steps). Interrupted runs continue from the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
METHOD=${1:?usage: train.sh sadfm|sadfm_no_trust|cfmg}
LISTS=${LISTS:-lists}
EXP=${EXP:-experiments}
S1_STEPS=${S1_STEPS:-10000}
S2_STEPS=${S2_STEPS:-30000}

case $METHOD in
  sadfm)          ARCH=(--arch sadfm) ;;
  sadfm_no_trust) ARCH=(--arch sadfm --no_trust_map) ;;
  cfmg)           ARCH=(--arch cfmg) ;;
  *) echo "unknown method: $METHOD"; exit 1 ;;
esac
if [ "${LOW_MEM:-0}" = 1 ]; then S1_BATCH=(--batch_size 2 --grad_accum 2); S2_BATCH=(--batch_size 4 --grad_accum 2)
else                             S1_BATCH=(--batch_size 4);                S2_BATCH=(--batch_size 8); fi

DATA=(--repeats 1,15)       # 30,608 SIDD crops x 1 + 2,103 GoPro images x 15 per epoch
for k in gt sr2x sr3x sr4x; do DATA+=("--$k" "$LISTS/sidd_$k.txt,$LISTS/gopro_$k.txt"); done
COMMON=(--resolution 512 --seed 123 --allow_tf32 --save_every 1000 --resume)

python train.py --stage 1 "${ARCH[@]}" "${DATA[@]}" "${COMMON[@]}" "${S1_BATCH[@]}" \
    --lr 1e-4 --max_steps "$S1_STEPS" --output_dir "$EXP/$METHOD/stage1"

python train.py --stage 2 "${ARCH[@]}" "${DATA[@]}" "${COMMON[@]}" "${S2_BATCH[@]}" \
    --lr 3e-4 --max_steps "$S2_STEPS" --output_dir "$EXP/$METHOD/stage2" \
    --mask_generator "$EXP/$METHOD/stage1/checkpoints/model_train_$S1_STEPS.pkl"
