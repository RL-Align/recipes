# DeepSeek-V4-Flash ROCm Plugin regression

Official verl with the external RL-Kernel Plugin on the original 43-layer
DeepSeek-V4-Flash, two eight-GPU gfx942 (MI308X) nodes.

**Status: M2F-1, M2F-2 and M2F-3 PASS** (AMD, 2026-12): three effective GRPO
updates per profile, zero raw FP32 response-logprob bit mismatches, verified
weight readback on every Rollout TP worker. M2F-4/5 (cross-node TP/EP) are
NOT_RUN and refused by the launcher. The historical fork workflow is in
[TWO-NODE.md](TWO-NODE.md).

## Runtime

Use identical Linux gfx942 environments on both nodes, with enough host RAM for
level-one Rollout sleep and optimizer offload.

| Component | Pin |
| --- | --- |
| Official verl | `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e` |
| RL-Kernel | `15b25b946232466fbd94e1c5dc0b0fb035ceae8c` (`dsv4-rocm`, [RL-Kernel#1248](https://github.com/RL-Align/RL-Kernel/pull/1248)) |
| vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Megatron-Core | `97b50bdd936022ef58031c35db6d10581c181be0` |
| PyTorch / HIP build | `2.13.0+rocm10.0.0` |
| AITER / Transformers | `amd-aiter==0.1.29` / `5.13.1` |
| Triton / TE / Bridge (historical image) | `3.8.0+git669b31ac` / `2.21.0.dev0` / Bridge 0.7 ABI |
| Model | `deepseek-ai/DeepSeek-V4-Flash@60d8d70770c6776ff598c94bb586a859a38244f1` |
| Dataset | DAPO-Math-17k `65877096c24ffa7abc4e4fa5edb95cf3413a5674` |

AMD's runs used `80efd9dd2fbcf967edaa8a3bb52ea7e327d1de03`, the pre-merge head
of RL-Kernel#1248; its `rl_engine/` tree is identical to `15b25b94` (the merge
adds only CI and test changes). The launcher checks the verl, vLLM,
Megatron-Core and RL-Kernel source commits on every worker, so install them as
VCS checkouts and set `RL_KERNEL_COMMIT` to the installed RL-Kernel commit.

Build a derived image from the
[historical dependency image](AMD-RUNBOOK.md)
(`vensenmu/rl-kernel@sha256:f3bf76c2d3863bf5b3f6a912d106a6eb2042ad9898c54f60b1e9015d6aeb225f`)
with the pinned official verl replacing the fork, then install RL-Kernel with
`python -m pip install --no-deps -e .`. Record the final image digest in
`RUNTIME_IMAGE_DIGEST`; runtime receipts capture HIP, RCCL, kernel, TE, Bridge
and Triton versions on every worker.

## Profiles

All profiles use Actor PP2 (22/21 layers, one stage per node), TP1, ETP1, CP1;
Actor and Rollout reuse the 16 GPUs in sequential phases; Rollout engines are
node-local.

| Profile | Actor TP/PP/EP | Actor dense DP / expert DP | Rollout TP/PP/EP | Engines |
| --- | --- | --- | --- | ---: |
| M2F-1 (default) | 1/2/8 | 8 / 1 | 8/1/1 | 2 |
| M2F-2 | 1/2/8 | 8 / 1 | 4/1/1 | 4 |
| M2F-3 | 1/2/4 | 8 / 2 | 8/1/1 | 2 |

## Launch

Mount checkpoint, data, output and the RL-Kernel checkout at the same paths on
both nodes. Start Ray inside the container on each node; set `RL_KERNEL_COMMIT`
and `VERL_FILE_LOGGER_PATH` before `ray start`, because Ray workers inherit
that environment. The head runs on the first node in `NODE_IPS`.

```bash
export RL_KERNEL_COMMIT=15b25b946232466fbd94e1c5dc0b0fb035ceae8c
export VERL_FILE_LOGGER_PATH=$OUTPUT/metrics.jsonl
ray start --head --node-ip-address=$NODE_IP --num-gpus=8 --port=16379   # first node
ray start --node-ip-address=$NODE_IP --num-gpus=8 --address=$HEAD_IP:16379   # second node
```

Then, on the head node, from a writable directory (Hydra writes its outputs
there):

```bash
export RL_KERNEL_COMMIT=15b25b946232466fbd94e1c5dc0b0fb035ceae8c
export CHECKPOINT=/shared/models/DeepSeek-V4-Flash
export TRAIN_DATA=/shared/data/dapo-math-17k-rows-128-151.parquet
export VALIDATION_DATA=$TRAIN_DATA
export NODE_IPS=10.0.0.1,10.0.0.2   # sorted; the first node holds PP stage 0
export RAY_ADDRESS=$HEAD_IP:16379
export OUTPUT=/shared/runs/m2f-1    # must not exist
export RUNTIME_IMAGE_DIGEST=<image digest>
PROFILE=M2F-1 STEPS=3 bash models/deepseek-v4/rocm/full-43l-no-dp/run_plugin.sh \
  --lr-decay-style linear --fixed-data-order
```

`PROFILE` selects M2F-1, M2F-2 or M2F-3. `LR` and `WEIGHT_DECAY` default to the
values of the reported runs (1e-4 and 0). The reported three-update runs use
rows 128–151 of the DAPO-Math-17k training file (24 prompts, 8 per step).
Extra arguments go to the launcher:

| Option | Effect |
| --- | --- |
| `--lr-decay-style linear` | Linear decay to 0 over `STEPS` (default: constant). |
| `--fixed-data-order` | `data.shuffle=False`. |
| `--no-per-request-seed` | Keep verl's sampling parameters (default: seed from dataset index and replicate number). |
| `--no-deterministic-batch-order` | Keep verl's completion order (default: order by dataset index, micro-batches by token rows). |
| `--record-raw-data` | Write raw samples, micro-batch tensors, gradient hashes and timers; not for performance runs. |
| `--dry-run` | Print the resolved command only. |

The per-request seed and deterministic batch order are needed only for
comparisons across profiles; train–rollout agreement within a run does not
depend on them.

The launcher checks the checkpoint, Ray nodes, source commits and actual
rank/communicator/PCI placement, then runs **`python -m verl.trainer.main_ppo`**
with the packaged `dsv4_rocm_m2f1` configuration. There is no fork Trainer or
topology fallback. Configuration: 8 prompts × 16 responses, 1024/7168 caps,
one PPO epoch, no KL loss, Adam betas 0.9/0.999, clip 1.0; original FP4/FP8
bases frozen, 834 BF16/FP32 tensors trained and synced.

## Acceptance

Every actor update compares each valid response token's recomputed FP32
logprob with the Rollout's raw FP32 logprob bit for bit; one mismatch stops the
run. After a successful trainer exit the launcher checks the retained receipts
(placement, per-rank effective updates, every Rollout TP worker's readback for
v0–v3) and writes `qualification.json` with `RECEIPTS_VERIFIED`. Retain
`launch.json`, `actor-placement.json`, per-rank update receipts, policy
manifests, Rollout receipts, `metrics.jsonl`, `qualification.json` and the
console log.

## Results

| Profile | Response tokens compared (updates 1 / 2 / 3) | Mismatched tokens | Mean abs. logprob diff | `qualification.json` |
| --- | --- | ---: | ---: | --- |
| M2F-1 | 149,761 / 409,624 / 387,307 | 0 | 0.0 | RECEIPTS_VERIFIED |
| M2F-2 | 149,761 / 409,624 / 387,307 | 0 | 0.0 | RECEIPTS_VERIFIED |
| M2F-3 | 149,761 / 409,624 / 387,307 | 0 | 0.0 | RECEIPTS_VERIFIED |

With the default seed and batch order, M2F-2, M2F-3 and a repeated M2F-1 run
match the first M2F-1 run in all three updates: 128/128 samples, 834/834
trained tensors and 7,704/7,704 gradient hashes.

## Performance

Use a fresh `OUTPUT` and `STEPS=28` on the full training set (3 qualification
steps, 5 warmups, 20 measured):

```bash
python -m rl_engine.integrations.orchestrators.verl.m2f1_report "$OUTPUT" \
  --warmup 8 --measured 20 > "$OUTPUT/performance.json"
```

M2F-1, mean over the 20 measured steps (0 mismatched tokens in all 28 steps):

| Metric | Value |
| --- | ---: |
| End-to-end step time | 5,034.9 s |
| Rollout throughput | 81.0 response tokens/s |
| Actor logprob + update | 2,367.1 s |
| Weight synchronization | 55.2 s |
| Peak allocated GPU memory | 116.5 GiB |

No matched native verl baseline has been run; do not report these numbers as a
speedup.
