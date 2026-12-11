# DeepSeek-V4-Flash ROCm Plugin regression

M2F-1 candidate for official verl with the external RL-Kernel Plugin. **GPU
regression: NOT_RUN.** AMD's M2F-1–3 success is reported by the project owner;
the corresponding source/image/configuration receipts are unavailable. The
historical [fork Recipe](TWO-NODE.md) remains available until Plugin regression passes.

## Runtime

Use identical Linux gfx942/MI308X environments on both eight-GPU nodes, with
enough host RAM for level-one Rollout sleep and Actor/optimizer offload.

| Component | Candidate pin |
| --- | --- |
| Official verl | `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e` |
| RL-Kernel | `c85db2d3121425dc9780f1e4e8b4c2220da3f61c` (RL-Kernel #1037 candidate) |
| vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Megatron-Core | `97b50bdd936022ef58031c35db6d10581c181be0` |
| PyTorch / HIP build | `2.13.0+rocm10.0.0` |
| AITER / Transformers | `amd-aiter==0.1.29` / `5.13.1` |
| Historical Triton / TE / Bridge | `3.8.0+git669b31ac` / `2.21.0.dev0` / Bridge 0.7 ABI |

The API pin was inspected against #1037; latest verl and CUDA's pin are not
substitutes. The [historical dependency image](AMD-RUNBOOK.md),
`vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f`,
is a build reference, not a qualified Plugin image. Use a derived image with
the pinned official verl replacing the fork, and install the reviewed RL-Kernel
checkout with `python -m pip install --no-deps -e .`. Build compiled dependencies
from the listed revisions; the launcher requires VCS provenance for source pins.
Retain the final image digest (`RUNTIME_IMAGE_DIGEST`), host driver/RCCL build
details and installed package manifest. Runtime receipts capture actual HIP,
RCCL, kernel, TE, Bridge and Triton versions on every worker; matching the
historical AMD binaries remains unverified.

## Launch

Use a dedicated Ray cluster with exactly the two allocated GPU hosts and eight
GPUs per host. NODE_IPS must follow official verl's lexicographic node-IP order. Mount checkpoint, data and output at identical shared paths. Use the
original 43-layer checkpoint revision
`deepseek-ai/DeepSeek-V4-Flash@60d8d70770c6776ff598c94bb586a859a38244f1`,
including all safetensors shards, index and tokenizer, and the same native
DAPO-Math-17k train/validation files and reward fields used by AMD.

```bash
export RL_KERNEL_COMMIT=c85db2d3121425dc9780f1e4e8b4c2220da3f61c
export CHECKPOINT=/shared/models/DeepSeek-V4-Flash
export TRAIN_DATA=/shared/data/dapo-train.parquet
export VALIDATION_DATA=/shared/data/dapo-val.parquet
export NODE_IPS=10.0.0.1,10.0.0.2  # replace with ordered actual Ray node IPs
export RAY_ADDRESS=10.0.0.1:6379
export OUTPUT=/shared/runs/m2f1-plugin-qualification  # must not exist
# Set LR and WEIGHT_DECAY from the AMD command; neither is inferred.
export LR WEIGHT_DECAY
STEPS=3 bash models/deepseek-v4/rocm/full-43l-no-dp/run_plugin.sh
```

`--dry-run` prints configuration only. Execution performs runtime/source and
asset checks, then invokes **`python -m verl.trainer.main_ppo`** with packaged
`dsv4_rocm_m2f1` configuration. There is no fork Trainer or topology fallback.
Actual rank/communicator and physical PCI placement must match before admission.

The shared config preserves public M2F-1 geometry: Actor TP1/PP2/EP8, split
22/21, dense DP8/expert DP1; two node-local TP8/PP1/EP1 Rollout engines.
It retains original FP4/FP8 frozen bases and BF16/FP32 native trainable state,
8 prompts × 16 responses, 1024/7168 caps, seed 1234, one PPO epoch, no KL,
Adam betas 0.9/0.999 and clip 1.0. This is neither LoRA nor full-parameter RL.
LR/weight decay are mandatory because official defaults differ from the old
native runner. Without AMD's configuration receipt, exact historical optimizer
and dataset equivalence cannot be established; review those settings before
making a matched comparison.

## Acceptance

The launcher checks retained evidence after a successful trainer exit. Require
three effective updates with finite/nonzero gradients and changed trainable
weights, zero raw FP32 response-logprob **bit** mismatches and mean absolute
difference zero. Both engines' eight TP workers must verify checkpoint and
every version v0–v3, including actual local loader readback and complete TP
coverage. Missing/stale receipts fail. Retain `launch.json`, `actor-placement.json`,
per-rank update receipts, policy manifests, Rollout receipts, `metrics.jsonl`,
`qualification.json` and the native console log.

After qualification, use a fresh `OUTPUT` and `STEPS=28` for three qualification
steps, five warmups and twenty measured steps, where resources permit:

```bash
python -m rl_engine.integrations.orchestrators.verl.m2f1_report "$OUTPUT" \
  --warmup 8 --measured 20 > "$OUTPUT/performance.json"
```

Reports retain native step/phase times, logical tokens/s, per-worker sync
latency and peak allocated/reserved GPU memory. Receipt verification does not
independently execute GPU math. Compare against AMD only with matched model,
data, precision, optimizer, topology and workload; historical comparison remains
NOT_RUN until a matching baseline and raw artifacts exist. Do not mark a
dry-run, CPU check, image build or different topology as GPU acceptance.
