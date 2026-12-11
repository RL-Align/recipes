#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# M2F-1 only. Installation, runtime pins and acceptance: PLUGIN.md.
set -euo pipefail

: "${CHECKPOINT:?Original 43-layer DeepSeek-V4-Flash directory}"
: "${TRAIN_DATA:?Native DAPO-Math-17k training parquet}"
: "${VALIDATION_DATA:?Matching validation parquet}"
: "${NODE_IPS:?Ordered Ray node IPs, stage0-node,stage1-node}"
: "${RAY_ADDRESS:?Existing two-node Ray cluster address}"
: "${OUTPUT:?Fresh absolute directory on the shared filesystem}"
: "${RL_KERNEL_COMMIT:?Reviewed 40-character RL-Kernel Plugin commit}"
: "${LR:?Learning rate from the AMD launch configuration}"
: "${WEIGHT_DECAY:?Weight decay from the AMD launch configuration}"

exec "${PYTHON:-python}" -m rl_engine.integrations.orchestrators.verl.plugin_launch \
  --profile M2F-1 --checkpoint "$CHECKPOINT" \
  --train "$TRAIN_DATA" --validation "$VALIDATION_DATA" \
  --node-ips "$NODE_IPS" --ray-address "$RAY_ADDRESS" --output "$OUTPUT" \
  --steps "${STEPS:-3}" --learning-rate "$LR" --weight-decay "$WEIGHT_DECAY" "$@"
