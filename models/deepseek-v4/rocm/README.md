# DeepSeek V4 Flash on AMD ROCm

RL-Align / RL-Kernel + verl + Megatron-LM Actor + vLLM Rollout.

**Current project direction: full 43-layer DeepSeek V4 Flash on four AMD nodes (planned MI308X), flexible TP/EP bitwise consistency first, then cross-node TP/EP extensions and measured performance.**

**Status:** 43L four-node topologies are candidates; full-model multi-stage synchronization and GPU acceptance are still pending. Do not claim production readiness from CPU preflight alone.

## AMD quick start and handoff

- **Start here:** [AMD four-node runbook](full-43l-no-dp/AMD-RUNBOOK.md) — prerequisites, input data, initial commands, rollout/actor configuration, implementation blockers, real GPU acceptance and deliverables.
- **CPU-only entry point:** [amd_preflight.sh](full-43l-no-dp/amd_preflight.sh) — inspect a selected M2/M4 candidate and produce a Docker build plan. It does **not** launch multi-node training.
- **Upstream reference:** [verl ROCm four-node GRPO launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh). Its Actor TP1/PP4/EP8 uses 32 GPU ranks. Our M4-1 matches the physical parallel layout for functional comparison; M4-2/M4-3 vary TP/EP; M4-4/M4-5 extend TP/EP to cross-node communicator placement.
- **Acceptance and performance:** full original 43-layer DAPO training, three effective GRPO updates, independent FP32 Zero Mismatch, then five warmups and twenty measured steps. See the [performance receipt and reporting contract](full-43l-no-dp/PERFORMANCE.md). CPU and Docker results are not GPU acceptance.


## Experimental families

| Experiment | Model | Nodes / GPUs | TP / PP / EP layout | GPU acceptance | Entry point |
|---|---|---|---|---|---|
| Current four-node full-model plan | Full 43 original layers | Four 8-GPU AMD nodes | Actor TP1/PP4/EP8 or EP4; Rollout TP8 or TP4, optional cross-node TP8/EP8 (32 GPUs per phase) | PLANNED; not yet GPU accepted | [Full-model validation plan](full-43l-no-dp/README.md) |
| Previously measured single-node N1–N5 | Original layers 0–6 | One 8-GPU MI300X; AMD MI308X follow-up | Actor **1/2/1** (N1–N4), **1/2/4** (N5); Rollout TP **1/2/4/8** | Fixed/Copy 3/3 all five; formal LCC only N1–N3 | [Seven-layer results](single-node-7l/README.md) |
| Archived four-layer development recipe | Original layers 0–3 | One/four nodes | Earlier PP2 worker layout; not the current topology | CPU acceptance for experimental topology; not the current target | [Legacy instructions](LEGACY-FOUR-LAYER-README.md) |

The archived four-layer `run.py` and configurations are retained for historical reproducibility. **Do not use the old `four-node-32gpu.json` or root `run.py` to launch the current 43-layer experiments**: those files implement an older worker layout and a truncated model. Their results are not full-model GPU acceptance.

## Two-node full-model alternative (16 GPUs)

When four nodes are unavailable, use the [two-node M2F matrix](full-43l-no-dp/TWO-NODE.md): M2F-1 baseline, M2F-2/3 TP/EP size sweep (required for the two-node milestone), M2F-4/5 cross-node TP/EP (optional). M2F-1–3 PASS through the official verl Plugin ([PLUGIN.md](full-43l-no-dp/PLUGIN.md)); M2F-4/5 NOT_RUN. It does not replace four-node acceptance or the historical N1–N5.

## Full 43-layer Matrix A — flexible TP/EP consistency and performance

| Group | Priority | Actor TP/PP/EP | Rollout TP/PP/EP | Engines | GPUs per phase | Validation focus |
|---|---|---|---|---:|---:|---|
| [M4-1](full-43l-no-dp/topology-matrix/configs/m4-1.json) | Required | 1/4/8 | 8/1/1 | 4 | 32 | verl-aligned full-model multi-node reference |
| [M4-2](full-43l-no-dp/topology-matrix/configs/m4-2.json) | Required | 1/4/8 | 4/1/1 | 8 | 32 | Rollout TP4 vs TP8; two independent TP4 engines per node |
| [M4-3](full-43l-no-dp/topology-matrix/configs/m4-3.json) | Required | 1/4/4 | 8/1/1 | 4 | 32 | Actor EP4 vs EP8; two expert replicas per stage |
| [M4-4](full-43l-no-dp/topology-matrix/configs/m4-4.json) | Optional | 1/4/8 | 8/1/1 | 4 | 32 | Cross-node Rollout TP8 (4+4) |
| [M4-5](full-43l-no-dp/topology-matrix/configs/m4-5.json) | Optional | 1/4/8 | 8/1/1 | 4 | 32 | Cross-node Actor EP8 (4+4) |

**Required delivery: M4-1, M4-2 and M4-3 must all PASS.** M4-1 is the first bring-up milestone, not the complete delivery. M4-4 and M4-5 are optional cross-node TP/EP extensions; they may remain `NOT_RUN` without blocking delivery. A required case that is capacity- or implementation-blocked remains incomplete, not waived. All five are candidate configurations, not validated launchers.

Actor TP1/PP4, ETP1, CP1 and the original 11/11/11/10 layer split remain fixed. All 32 GPUs are used in each phase, sequentially. M4-2 changes Rollout TP to 4 (two independent full-model engines per node, local GPUs 0–3 and 4–7); M4-3 changes Actor EP to 4 (two expert groups per stage, expert DP2, dense DP8). Rollout EP1 throughout. M4-4/M4-5 retain M4-1 TP/EP/PP sizes and four engines, changing only the intended physical placement of Rollout TP or Actor EP respectively. In M4-1–M4-3, TP and EP groups are node-local; Actor PP4 already spans nodes. All five use Rollout PP1. Equal GPU allocation does not guarantee equal memory, concurrency or throughput.

**Physical rank contract:** Each ordered `[node, local_gpu]` pair in `actor.stage_rank_map` is a dense-DP rank within the named PP stage (outer index 0–3); EP8 uses all eight ranks, EP4 uses two ordered groups of four (expert DP2). Each ordered pair in `rollout.engine_rank_map` is a TP rank within its engine (outer index). M4-4 maps engines 0/1 to nodes 0+1 and 2/3 to nodes 2+3; each uses four local GPUs per node (0–3 for the first engine of a pair, 4–7 for the second). M4-5 uses the same 4+4 pattern for Actor stages 0/1 and 2/3, while Rollout remains node-local. Logical Megatron ranks can be assigned stage-major (global rank = stage × 8 + dense-DP rank) only after verifying the actual process-group rank order. EP4 group ordering must also be confirmed. M4-5 can change PP and dense-DP communication routes alongside EP; do not attribute all performance effects to EP alone. The runtime must honor the explicit maps, capture actual ordered worker/rank/GPU and TP/EP/PP/DP communicator membership, and verify inter-node RCCL traffic. CPU geometry checks are not runtime placement evidence. Record the actual maps in the report; a node-local fallback cannot pass M4-4/M4-5. These cases test two-node groups across a four-node job, not a single TP/EP communicator spanning all four nodes.

**Capacity gates:** TP4 must fit the entire 43-layer checkpoint, KV cache and workspace per four-GPU engine; EP4 duplicates expert weights/optimizer ownership relative to EP8 and must fit HBM/host memory with actual offload. Record `BLOCKED` with evidence if either fails; do not silently change precision, reduce layers, or substitute PP. MI308X is the planned target; MI300X/MI355X runs are separately identified and not interchangeable.

**Two independent bitwise gates:** (1) each case's Actor vs every Rollout engine, over identical valid response-token IDs and policy version, with zero raw finite FP32 logprob bit mismatches; (2) each case vs M4-1 on the same frozen original checkpoint, tokenizer, prompt and response-token IDs, precision and routing contract. Compare Actor-to-Actor and Rollout-to-reference independently; record separate positive compared-token counts and zero mismatches for both. M4-1 establishes the fixed-token reference; compare its engines against that reference too. Independent training trajectories need not be bitwise identical; do not compare different sampled sequences or changed policy weights across cases. Each accepted case also requires three effective native DAPO GRPO updates, all engine/stage readbacks and fresh/fixed audits, then five warmup + twenty measured steps. Use a matched same-hardware native verl baseline for performance; M4-1 matches its physical topology, not necessarily its arithmetic. A separately labelled 100-step long-run is recommended after qualification, with per-step independent bitwise checks; it is not a full dataset epoch by default.

Schema v4 replaces earlier PP-extension candidates. Previous Rollout PP2/PP4 experiments are outside Matrix A; do not relabel old receipts.

See [performance and reporting contract](full-43l-no-dp/PERFORMANCE.md) for the measured metrics and [AMD Runbook](full-43l-no-dp/AMD-RUNBOOK.md) for implementation gates.

### Two-node and special communication diagnostics

The [M2-1/M2-2/M2-3 candidates](full-43l-no-dp/topology-matrix/configs/) remain **separate diagnostic prototypes**, not the main 32-GPU performance matrix. The original four-host **cross-node TP8 (2 ranks/host)** stress case is archived under [cross-node TP8 diagnostic](full-43l-no-dp/topology-matrix/diagnostics/cross-node-tp8-4node.json), not falsely presented as a throughput-optimal M4-1.

These earlier diagnostics have their own memory and integration constraints and are **not newly GPU-validated**. Future Actor TP8 variants require separate kernel and expert-rank validation; they must not silently replace the above EP8 baseline.

### Implementation status

The five M4 profiles are **CPU-only topology specifications, not runnable strict GRPO jobs**. Real MI308X work includes Actor EP8/EP4 strict training, four/eight-engine policy synchronization, Rollout TP4/TP8, optional cross-node TP8/EP8 rank placement, stage-local original checkpoint remapping, RCCL and independent verification of generated tokens and weight versions. GPU memory feasibility is a mandatory first gate.

See the [AMD four-node runbook](full-43l-no-dp/AMD-RUNBOOK.md) for the workload sequence, source pins, preparation commands, failure ownership, acceptance and W&B/CSV outputs.

## Historical N1–N5 single-node results — do not confuse workloads

| Result | N1 | N2 | N3 | N4 | N5 |
|---|---|---|---|---|---|
| Actor TP/PP/EP | 1/2/1 | 1/2/1 | 1/2/1 | 1/2/1 | 1/2/4 (8 Actor GPUs) |
| Rollout TP | 1 | 2 | 4 | 8 | 8 |
| Fixed-weight raw-FP32 parity (57/57) | PASS | PASS | PASS | PASS | PASS |
| Copy GRPO real effective updates | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| Pre-update DAPO FP32 parity (907,704 tokens) | 0 mismatch | 0 mismatch | 0 mismatch | 0 mismatch | 0 mismatch |
| **DAPO effective mathematical GRPO updates** | **0/3** | **0/3** | **0/3** | **0/3** | **0/3** |
| Formal long-context LCC 3-step | PASS | PASS | PASS | Not completed | Not run |

The original seven-layer model has insufficient language and mathematical ability. DAPO gave invalid answers and zero advantages; its Zero Mismatch is a **numeric parity** result, not successful DAPO training. Copy did perform real optimizer updates and post-update audits, but does not prove copied-text accuracy. The MI300X N1–N3 LCC results were obtained with a separate image from AMD's later MI308X N4/N5 Copy results. For versions, original evidence, Docker image IDs and task boundaries see [Seven-layer results](single-node-7l/README.md) and [PR #711 historical matrix](https://github.com/RL-Align/RL-Kernel/pull/711#issuecomment-7208249593).

## Baseline and software versions

| Source | Pinned reference / scope |
|---|---|
| RL-Kernel | [RL-Align/RL-Kernel dsv4-rocm](https://github.com/RL-Align/RL-Kernel/tree/dsv4-rocm), initial locked SHA 363686d13c870bf65e62b6224c92bd40395f8ab0 |
| verl fork | [RL-Align/verl main](https://github.com/RL-Align/verl/tree/main), initial locked SHA 31290b9af3b1225e928fb9385a1014557fc7484e |
| Pinned Docker Hub dependency base | vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f |
| vLLM base | c07d58dc82d75f7d1a947b3264b460384ec3e18d |
| Megatron-LM base | 97b50bdd936022ef58031c35db6d10581c181be0 |
| Full DeepSeek V4 Flash model | Original 43-layer revision 60d8d70770c6776ff598c94bb586a859a38244f1 |
| DAPO-Math-17k | Revision 65877096c24ffa7abc4e4fa5edb95cf3413a5674 |

See [43L source lock](full-43l-no-dp/sources.lock.json). The base image originated from **four-layer testing**, but the derived runtime pins the 43-layer-capable RL-Kernel/verl code. It does not contain a pre-validated 43-layer checkpoint. AMD must supply the complete original multi-shard checkpoint and verified original DAPO Parquet, build a derived GPU-architecture-specific image, and save exact SHA256, ROCm/driver, .so and GPU provenance.

## AMD first steps — CPU planning and Docker preparation

Run this from a clean `recipes:main` checkout on the AMD head node. This is an **inspection-only** starting point: the four-node runtime still needs the framework adaptations described above.

```bash
git clone --branch main https://github.com/RL-Align/recipes.git
cd recipes
git rev-parse HEAD                      # record exact recipe revision
export WORK=/shared/dsv4-43l
export PROFILE=M4-1
export GPU_ARCH=gfx942                  # MI308X / MI300X
mkdir -p "$WORK"
cp models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-1.json "$WORK/m4-1.json"

# Candidate geometry and Docker build command only:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh

# After editing the site/model/data placeholders in $WORK/m4-1.json:
bash models/deepseek-v4/rocm/full-43l-no-dp/amd_preflight.sh --check-site
```

The preflight emits `m4-1-cpu-contract.json` and `m4-1-docker-plan.json` under `WORK`. Actual image building is a separate, explicit step using [build_image.py](full-43l-no-dp/build_image.py). The original dependency image is **not** a prevalidated 43-layer runtime. AMD must verify the hardware, full checkpoint, original data, compiled libraries and source/image hashes before attempting real training.

The complete sequence, external verl comparison, MI300X memory feasibility gate, failure triage and handoff format are in the [AMD runbook](full-43l-no-dp/AMD-RUNBOOK.md). All current M2/M4 JSON profiles retain `CANDIDATE_NOT_EXECUTABLE_NOT_GPU_VALIDATED` and cannot be run directly through the old root `run.py`.

## Full-model GPU acceptance and report contract

Reference the [official verl ROCm DSV4 script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh) for full checkpoint import, DAPO reward and validated QAT/FP8/BF16 training setup. Do **not** assume that RL-Kernel strict TP8/PP4 is already GPU proven because upstream supports FP8 training. The current Matrix A requires explicit Actor stage mapping, multi-engine sync and cross-node TP/EP rank placement; Rollout PP2/PP4 integration is outside its scope.

For each selected M2/M4 config, run real short-smoke first, then consistent full-model DAPO-Math-17k (`8 prompts × 16 responses`, 1024 prompt cap, 7168 response cap, 3 genuinely effective updates), with raw FP32 compared token count and **zero bit mismatches** at v0/v1/v2/v3 and post-update fresh/fixed audits. After that, longer official-scale workloads can be compared to upstream verl with matching constraints and clearly separated run IDs.

Deliver [PR #377](https://github.com/RL-Align/RL-Kernel/pull/377)-style Actor Logprob/Train, Rollout Time/Throughput, Sync/Restore/Audit and End-to-End Time, real reward/advantage/policy loss, strict mismatch and independent verifier. Add full model/data/driver/ROCm/vLLM/CK/AITER/container SHA manifests and a credential-free W&B Offline ZIP. Keep two-node, four-node, local-TP8 and cross-node-TP8 performance separate, and mark KL as N/A when disabled.

## Preserved previous recipe

The old [four-layer README](LEGACY-FOUR-LAYER-README.md), [four-layer model/data lock](sources.lock.json), [four-node 4L template](configs/four-node-32gpu.json) and root `run.py` remain for historical reproducibility. **They are not the current full-model launch recipe.** Their earlier topology and evidence have not been reclassified as four-node 43-layer acceptance.
