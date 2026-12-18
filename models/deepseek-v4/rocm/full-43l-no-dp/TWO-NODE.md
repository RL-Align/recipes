# DeepSeek V4 Flash — two-node full-model validation

For the validated official verl Plugin path (pins, launch and results), see
[PLUGIN.md](PLUGIN.md). This page retains the matrix definition and the historical fork workflow.

**Status: M2F-1, M2F-2 and M2F-3 PASS through the official verl Plugin (see [PLUGIN.md](PLUGIN.md)); M2F-4/5 NOT_RUN.** This is a resource-constrained alternative milestone using two eight-GPU MI308X nodes. The existing four-node Matrix A and seven-layer N1–N5 are unchanged. The M2F prefix distinguishes this full-model matrix from the legacy M2-1–M2-3 diagnostics; do not relabel old receipts. The four-layer two-node smoke result is not full-model acceptance.

## Matrix

| Group | Actor TP/PP/EP | Rollout TP/PP/EP | Engines | GPUs per phase | Priority | Status | Focus |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| [M2F-1](topology-matrix/configs/m2f-1.json) | 1/2/8 | 8/1/1 | 2 | 16 | Required | PASS | Full-model two-node reference, two local TP8 engines |
| [M2F-2](topology-matrix/configs/m2f-2.json) | 1/2/8 | 4/1/1 | 4 | 16 | Required | PASS | Rollout TP4 vs TP8, four local engines |
| [M2F-3](topology-matrix/configs/m2f-3.json) | 1/2/4 | 8/1/1 | 2 | 16 | Required | PASS | Actor EP4 vs EP8, two expert groups per PP stage |
| [M2F-4](topology-matrix/configs/m2f-4.json) | 1/2/8 | 8/1/1 | 2 | 16 | Optional | NOT_RUN | Cross-node Rollout TP8, each engine uses 4+4 GPUs |
| [M2F-5](topology-matrix/configs/m2f-5.json) | 1/2/8 | 8/1/1 | 2 | 16 | Optional | NOT_RUN | Cross-node Actor EP8, each PP stage uses 4+4 GPUs |

PASS: three effective GRPO updates with zero raw FP32 mismatches and verified readback, via the Plugin at RL-Kernel `15b25b94` ([PLUGIN.md](PLUGIN.md)). The topology JSON files remain planning specifications; their status fields are not updated by GPU runs.

All cases use the original 43 layers, Actor PP2 (22/21 layers), TP1, ETP1, CP1, Rollout PP1/EP1. Actor and Rollout reuse all 16 physical GPUs sequentially. Actor dense DP8 and expert DP1 (EP8) or DP2 (EP4) are derived from Megatron rank semantics; this is not a DP-free topology. M2F-1 is a 16-GPU adaptation of the M4-1 layout.

M2F-1–3, required for the **two-node flexible-TP/EP milestone**, have passed. M2F-4/5 are optional. A two-node PASS is separate from four-node acceptance and cannot be relabelled as an M4 PASS.

## Rank placement

In the local Actor layout, PP stage 0 occupies node 0 GPUs 0–7 and stage 1 occupies node 1 GPUs 0–7. EP4 divides the eight stage ranks into two expert groups of four. Local Rollout TP8 uses one engine per node; TP4 uses two engines per node (GPUs 0–3 and 4–7). M2F-4 splits each TP8 engine over both nodes (4+4), with engine 0 using local GPUs 0–3 on both hosts and engine 1 using 4–7. M2F-5 applies the same 4+4 mapping to Actor stages, keeping Rollout local. This also changes physical PP and DP routes; do not attribute all timing changes to EP alone. Exact ordered maps are in the JSON files. Collect actual runtime rank maps, TP/EP/PP/DP membership and RCCL evidence, not just planned placement.

## Capacity and runtime gates

M2F-1–3 fit with the Plugin configuration (parameters on GPU, optimizer state offloaded between phases; M2F-1 peak allocated memory 116.5 GiB per GPU). PP2 assigns roughly twice as many layers per Actor stage as PP4; EP4 increases expert replication and TP4 increases per-engine weight/KV/workspace demand. First check real GPU and host memory with the original checkpoint, actual optimizer/offload/recompute and precision. No layer truncation, silent precision change or topology fallback is accepted. If blocked, report the exact allocation or implementation failure; discuss a separately labelled alternative with the team. Reuse the AMD four-layer integration where applicable, but capture its actual GPU/parallel settings before reusing any code.

See [AMD-RUNBOOK.md](AMD-RUNBOOK.md) for source pins, original model/data, image build and troubleshooting. The scripts here are CPU preflight and reporting only; GPU runs use the Plugin launcher in [PLUGIN.md](PLUGIN.md). Record updated source/image locks for any patches.

## Quick start (CPU only)

```bash
git clone https://github.com/RL-Align/recipes.git
cd recipes
git rev-parse HEAD
export WORK=/shared/dsv4-43l-m2f
export PROFILE=M2F-1
export GPU_ARCH=gfx942
mkdir -p "$WORK"
BOOK=models/deepseek-v4/rocm/full-43l-no-dp
cp "$BOOK/topology-matrix/configs/m2f-1.json" "$WORK/m2f-1.json"
bash "$BOOK/amd_preflight.sh"
# Fill actual two node IPs, network interface, RDMA bool, shared path,
# hardware.model=MI308X, hardware.architecture=gfx942,
# original checkpoint and train/validation parquet paths.
bash "$BOOK/amd_preflight.sh" --check-site
python3 "$BOOK/build_image.py" --work "$WORK" --arch gfx942 --dry-run
# Optional after source/site review; build is not GPU qualification:
python3 "$BOOK/build_image.py" --work "$WORK" --arch gfx942 --export
```

Transfer the identical derived image to both hosts and verify hashes. For M2F-2 through M2F-5 set PROFILE and copy its corresponding JSON; keep receipts separate from M4 and legacy M2. Do not use the root four-layer runner for this workload.

## Acceptance and performance

Use native DAPO-Math-17k and original model revision. Run capacity and real math smoke first, then three effective GRPO updates (8 prompts × 16 responses, 1024/7168 caps, seed 1234, KL loss disabled) with nonzero advantages, finite gradients/loss, changed weights and v0–v3 readback. Independently compare every valid response token's raw finite FP32 logprob between Actor and its actual Rollout engine on the same policy version; all engines must be verified, with zero mismatch and fresh/fixed audits. For every case independently compare Actor and Rollout against M2F-1 on the same frozen checkpoint, prompt/response IDs, precision and routing contract. Keep separate positive counts and zero mismatch for both; no cross-trajectory equality claim. Capture exact rank membership and weight readback.

After qualification, five warmups and twenty measured steps with identical workload, reporting logical tokens/s, E2E, Actor logprob/train, generation, sync/RCCL, peak HBM and host offload. Recommended separate 100-step long run with per-step independent verification. A full dataset input does not imply a full epoch. Run a **matched 16-GPU native verl baseline** only if feasible; do not compare unmatched 32-GPU or MI355X measurements as a speedup. Two-node results cannot prove four-node scaling.

Use [PERFORMANCE.md](PERFORMANCE.md), with receipt names `m2f-1.json` through `m2f-5.json`, schema 4, gpu_count 16, Actor PP2 and reference_group M2F-1. All three required cases must PASS for the two-node flexible-parallelism milestone. Missing optional rows remain NOT_RUN.

```bash
python3 "$BOOK/aggregate_performance.py" --matrix m2f \
  --receipts "$WORK/receipts" --output "$WORK/performance-report"
```

Retain raw verifier, actual communicator/rank receipts, first-divergence traces, checksums and W&B Offline ZIP. The aggregator checks receipt contracts and hashes; it does not independently run GPU calculations.
