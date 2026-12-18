#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# PROFILE=M2F-1 (default) | M2F-2 | M2F-3. Installation, runtime pins and acceptance: PLUGIN.md.
# Extra arguments go to the launcher; a later --profile overrides PROFILE.
set -euo pipefail

: "${CHECKPOINT:?Original 43-layer DeepSeek-V4-Flash directory}"
: "${TRAIN_DATA:?Native DAPO-Math-17k training parquet}"
: "${VALIDATION_DATA:?Matching validation parquet}"
: "${NODE_IPS:?Ordered Ray node IPs, stage0-node,stage1-node}"
: "${RAY_ADDRESS:?Existing two-node Ray cluster address}"
: "${OUTPUT:?Fresh absolute directory on the shared filesystem}"
: "${RL_KERNEL_COMMIT:?40-character commit of the installed RL-Kernel}"
PROFILE=${PROFILE:-M2F-1}
LR=${LR:-1e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}

exec "${PYTHON:-python}" -m rl_engine.integrations.orchestrators.verl.plugin_launch \
  --profile "$PROFILE" --checkpoint "$CHECKPOINT" \
  --train "$TRAIN_DATA" --validation "$VALIDATION_DATA" \
  --node-ips "$NODE_IPS" --ray-address "$RAY_ADDRESS" --output "$OUTPUT" \
  --steps "${STEPS:-3}" --learning-rate "$LR" --weight-decay "$WEIGHT_DECAY" "$@"
