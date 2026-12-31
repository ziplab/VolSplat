#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU distributed training launch script for VolSplat 2 on DL3DV-10K.
# Usage:
#   cd volsplat2 && bash scripts/train_dl3dv.sh

NUM_GPUS="${NUM_GPUS:-8}"
DATA_ROOT="${DATA_ROOT:-datasets/dl3dv_torch_960}"
TEST_ROOT="${TEST_ROOT:-datasets/dl3dv_bench_torch_960}"
PRETRAINED_VGGT="${PRETRAINED_VGGT:-pretrained/vggt_omega_1b_512.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/volsplat2_dl3dv}"

python -m src.main \
  +experiment=volsplat2_dl3dv \
  trainer.num_nodes=1 \
  trainer.devices="${NUM_GPUS}" \
  checkpointing.pretrained_vggt="${PRETRAINED_VGGT}" \
  output_dir="${OUTPUT_DIR}" \
  "$@"
