# DeepSeek V4 Flash — full 43-layer ROCm performance and consistency Recipe

**Status: candidate planning + CPU-only contracts. Four-node MI308X GPU training, performance and strict numerical acceptance are NOT RUN.**

**AMD handoff:** [AMD-RUNBOOK.md](AMD-RUNBOOK.md) defines the environment, original checkpoint and DAPO files, source/image pins, functional baseline, full-model memory check, workload stages, performance report and submission requirements. [amd_preflight.sh](amd_preflight.sh) validates topology and prints a Docker build plan only.

The original full-model project remains in the historical directory `full-43l-no-dp` for stable links. The 32-GPU Actor EP8/EP4 matrix intentionally follows the **verl-like training allocation** and must not be represented as a four-rank or replica-free Actor.

## Matrix A — four-node flexible parallelism and performance

| Group | Priority | Actor TP/PP/EP | Rollout TP/PP/EP | Engines | GPUs per phase | Validation focus |
|---|---|---|---|---:|---:|---|
| [M4-1](topology-matrix/configs/m4-1.json) | Required | 1/4/8 | 8/1/1 | 4 | 32 | verl-aligned full-model multi-node reference |
| [M4-2](topology-matrix/configs/m4-2.json) | Required | 1/4/8 | 4/1/1 | 8 | 32 | Rollout TP4 vs TP8; two independent TP4 engines per node |
| [M4-3](topology-matrix/configs/m4-3.json) | Required | 1/4/4 | 8/1/1 | 4 | 32 | Actor EP4 vs EP8; two expert replicas per stage |
| [M4-4](topology-matrix/configs/m4-4.json) | Optional | 1/4/8 | 8/1/1 | 4 | 32 | Cross-node Rollout TP8 (4+4) |
| [M4-5](topology-matrix/configs/m4-5.json) | Optional | 1/4/8 | 8/1/1 | 4 | 32 | Cross-node Actor EP8 (4+4) |

**Required delivery: M4-1, M4-2 and M4-3 must all PASS.** M4-1 is the first bring-up milestone, not the complete delivery. M4-4 and M4-5 are optional cross-node TP/EP extensions; they may remain `NOT_RUN` without blocking delivery. A required case that is capacity- or implementation-blocked remains incomplete, not waived. All five are candidate configurations, not validated launchers.

Actor TP1/PP4, ETP1, CP1 and the original 11/11/11/10 layer split remain fixed. All 32 GPUs are used in each phase, sequentially. M4-2 changes Rollout TP to 4 (two independent full-model engines per node, local GPUs 0–3 and 4–7); M4-3 changes Actor EP to 4 (two expert groups per stage, expert DP2, dense DP8). Rollout EP1 throughout. M4-4/M4-5 retain M4-1 TP/EP/PP sizes and four engines, changing only the intended physical placement of Rollout TP or Actor EP respectively. In M4-1–M4-3, TP and EP groups are node-local; Actor PP4 already spans nodes. All five use Rollout PP1. Equal GPU allocation does not guarantee equal memory, concurrency or throughput.

**Physical rank contract:** Each ordered `[node, local_gpu]` pair in `actor.stage_rank_map` is a dense-DP rank within the named PP stage (outer index 0–3); EP8 uses all eight ranks, EP4 uses two ordered groups of four (expert DP2). Each ordered pair in `rollout.engine_rank_map` is a TP rank within its engine (outer index). M4-4 maps engines 0/1 to nodes 0+1 and 2/3 to nodes 2+3; each uses four local GPUs per node (0–3 for the first engine of a pair, 4–7 for the second). M4-5 uses the same 4+4 pattern for Actor stages 0/1 and 2/3, while Rollout remains node-local. Logical Megatron ranks can be assigned stage-major (global rank = stage × 8 + dense-DP rank) only after verifying the actual process-group rank order. EP4 group ordering must also be confirmed. M4-5 can change PP and dense-DP communication routes alongside EP; do not attribute all performance effects to EP alone. The runtime must honor the explicit maps, capture actual ordered worker/rank/GPU and TP/EP/PP/DP communicator membership, and verify inter-node RCCL traffic. CPU geometry checks are not runtime placement evidence. Record the actual maps in the report; a node-local fallback cannot pass M4-4/M4-5. These cases test two-node groups across a four-node job, not a single TP/EP communicator spanning all four nodes.

**Capacity gates:** TP4 must fit the entire 43-layer checkpoint, KV cache and workspace per four-GPU engine; EP4 duplicates expert weights/optimizer ownership relative to EP8 and must fit HBM/host memory with actual offload. Record `BLOCKED` with evidence if either fails; do not silently change precision, reduce layers, or substitute PP. MI308X is the planned target; MI300X/MI355X runs are separately identified and not interchangeable.

**Two independent bitwise gates:** (1) each case's Actor vs every Rollout engine, over identical valid response-token IDs and policy version, with zero raw finite FP32 logprob bit mismatches; (2) each case vs M4-1 on the same frozen original checkpoint, tokenizer, prompt and response-token IDs, precision and routing contract. Compare Actor-to-Actor and Rollout-to-reference independently; record separate positive compared-token counts and zero mismatches for both. M4-1 establishes the fixed-token reference; compare its engines against that reference too. Independent training trajectories need not be bitwise identical; do not compare different sampled sequences or changed policy weights across cases. Each accepted case also requires three effective native DAPO GRPO updates, all engine/stage readbacks and fresh/fixed audits, then five warmup + twenty measured steps. Use a matched same-hardware native verl baseline for performance; M4-1 matches its physical topology, not necessarily its arithmetic. A separately labelled 100-step long-run is recommended after qualification, with per-step independent bitwise checks; it is not a full dataset epoch by default.

Schema v4 replaces earlier PP-extension candidates. Previous Rollout PP2/PP4 experiments are outside Matrix A; do not relabel old receipts.

## Numeric acceptance and realistic performance comparison

Use original 43-layer DeepSeek-V4-Flash and native DAPO-Math-17k math rewards. Match checkpoint, precision, seed, batch, temperature, prompt and response caps. Formal acceptance: 8 prompts × 16 responses, 1024/7168 caps, three effective updates with nonzero advantages, finite gradients/loss, changing weights and v0–v3 policy versions. Record independent per-engine/stage raw FP32 results and fixed-token cross-configuration comparisons. Then run five warmups and twenty measured steps with per-step logprobs, reward, loss, Actor/Rollout/sync/RCCL timings, useful tokens/s and peak HBM. See [PERFORMANCE.md](PERFORMANCE.md) and [AMD-RUNBOOK.md](AMD-RUNBOOK.md). No speedup or numerical PASS until measured.

## Two-node full-model alternative (16 GPUs)

See [TWO-NODE.md](TWO-NODE.md) for M2F-1–M2F-5, the two-node counterpart to Matrix A. It uses all 16 GPUs, Actor PP2/EP8 or EP4, Rollout PP1/TP8 or TP4, and the same strict numerical and performance contract. M2F-1–3, required for this separate milestone, PASS through the official verl Plugin ([PLUGIN.md](PLUGIN.md)); M2F-4/5 are optional and NOT_RUN. No M4 or legacy diagnostic result is replaced.

## Two-node and special topology diagnostics

The original [M2-1/M2-2/M2-3 candidate JSONs](topology-matrix/configs/) are unchanged and remain separate, unqualified **diagnostics**. Their smaller Actor layouts do not meet the primary 32-GPU full-model performance study. The former four-host cross-node TP8 stress configuration is preserved as an explicitly non-executable [diagnostic](topology-matrix/diagnostics/cross-node-tp8-4node.json), not as the new M4-1 throughput baseline.

Earlier PP-only [M1/M2/M3 candidates](configs/) are also separate CPU-only stage-mapping diagnostics. None is a successful full-depth strict GRPO run. Do not mix them with M4 performance figures.

## Current implementation blockers

- Strict Actor TP1/PP4/**EP8/EP4** and complete full-model expert/optimizer behavior need the actual AMD build and GPU qualification, including MI308X memory and offload feasibility.
- Multi-engine vLLM Rollout weight synchronization, **all engine receipts**, and independent raw-FP32 verification need explicit implementation. Four TP8 or eight TP4 engines are not automatically identical just because their configs match.
- Cross-node Rollout TP8 and Actor EP8 require explicit distributed rank placement, verified communicator membership, stage-local loading, RCCL ordering and safe phase handoff. Rollout PP2/PP4 is outside this Matrix A.
- The old strict trainer still has two-Stage assumptions; generalize stage and engine topology, complete checkpoint readback, fixed/fresh audits and accurate GPU timing before acceptance.
- Every proposed profile retains `CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED`; passing topology validation is **not** authorization to run a fabricated GRPO command or claim GPU PASS.

Preserve the original mathematical reward, bitwise equality and all independent verifier checks. AMD should submit minimal framework patches, rebuild the pinned image and rerun affected actual GPU checks.

## CPU preflight and Docker environment preparation

**Operational sequence:** see [AMD-RUNBOOK.md](AMD-RUNBOOK.md). The preflight commands are CPU-only and do not launch GPU training; the later Docker build is an explicit optional preparation step. AMD should use the runbook's M4-1 baseline example, actual site variables and `gfx942` for MI308X/MI300X.

Use the linked M4 and M2 files in [topology-matrix/configs](topology-matrix/configs/). With installed Git, Docker and Python on the AMD head node, clone `recipes:main`, copy one JSON to an actual writable shared work directory, fill node IPs, model path, Parquet, network interface/actual GPU architecture and confirmed RDMA status.

```bash
git clone --branch main https://github.com/RL-Align/recipes.git
cd recipes
export WORK=/shared/dsv4-43l
export PROFILE=M4-1
export GPU_ARCH=gfx942                  # MI308X / MI300X
mkdir -p "$WORK"
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-1.json "$WORK/m4-1.json"
# First run the CPU-only candidate check and Docker build dry-run:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh
# Fill the actual hardware, node IPs, network, checkpoint and data paths
# in $WORK/m4-1.json, then validate the completed site configuration:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh --check-site

# Optional explicit image build/export after source and site review
# (does not perform GPU or numerical acceptance):
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx942 --dry-run
python3 models/deepseek-v4/rocm/full-43l-no-dp/build_image.py --work "$WORK" --arch gfx942 --export
```

The preflight writes `m4-1-cpu-contract.json` and `m4-1-docker-plan.json` under `WORK`, matching the [AMD Runbook](AMD-RUNBOOK.md). The actual image builder pulls immutable `vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f`, fetches locked RL-Kernel dsv4-rocm and verl fork-main source revisions, and produces a **new** runtime image ID and optional verified tar archive. Use `--arch gfx942` on matching gfx942 nodes; **do not** assume a 4L dependency image is a validated 43L runtime. Distribute one identical image across all nodes; compare real source SHAs and binary manifests. Original 43L weights and DAPO assets must be obtained separately and SHA-locked; old 4L/7L checkpoints cannot substitute.

Static checker output deliberately shows `actual_gpu_execution_allowed=false`. Once framework integration is implemented and approved, run HIP/RCCL GPU qualifications, true real-model workloads and independent verification; this repo branch does not make a 43L execution claim.

## Proposed acceptance and W&B package

For each M2/M4 configuration record the *actual* CPU/GPU/node mapping, Actor TP/PP/EP/ETP/CP, Rollout TP/PP/EP, model/data digest, base and derived Docker digest, RL-Kernel/verl/recipes/GPU driver/ROCm/PyTorch/vLLM/TE/CK/AITER versions, original FP32 compared tokens, mismatch count, mean/max differences, three real GRPO updates, rewards, KL (N/A if disabled), advantage, policy loss, weight version readback, all stage audit receipts and real wall-clock times.

Build a [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style Rollout/Actor/Sync/Offload/E2E throughput and time matrix, plus traceable per-step CSV/JSON, plots, SHA256SUMS and W&B Offline Runs in a credential-free ZIP. Do not compare unlike architecture or truncated model results as equal experimental arms. One row can be PASS only when each target group has genuine independent verifier evidence.

## Historical measured seven-layer context

See [N1–N5 single-node results](../single-node-7l/README.md). All five passed Fixed and 3/3 Copy GRPO; DAPO achieved pre-update numerical parity but 0/3 math GRPO (zero advantages), and formal LCC passed N1–N3 only. N5's original eight-rank EP4 Actor topology is preserved in the experiment records; these historical results do not qualify the new 43-layer layouts.
