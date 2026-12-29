# Qwen3-8B · CUDA · vime

Start with **h200** for the four-GPU, 20-step consistency check. It passed on
4 × H200 with zero bit mismatches ([record](h200-validation.md)). The
eight-GPU allocation awaits hardware results. Use it to hold topology fixed
relative to H100. Every row uses one dedicated node, colocated Megatron
training and vLLM rollout, PP1 and no DP.

| Config | GPUs | Trainer | Rollout | Full run | Evidence |
| --- | --- | --- | --- | ---: | --- |
| [h200](h200.json) | 4 × H200 | TP4 CP1 | 1 × TP4 | 20 | [Validated · 20 steps](h200-validation.md) |
| [h200-8gpu](h200-8gpu.json) | 8 × H200 | TP4 CP2 | 2 × TP4 | 20 | GPU validation pending |
| [h100](h100.json) | 8 × H100 80 GB | TP4 CP2 | 2 × TP4 | 200 | [Validated · 200 steps (#377)](https://github.com/RL-Align/RL-Kernel/pull/377) |

## Prepare the allocation

Use an exclusive host or container that exposes exactly the requested devices
to both nvidia-smi and CUDA, with working GPU peer access. A visibility mask on
a shared eight-GPU host alone is insufficient. Use an existing vime training
environment with Python 3.11.15, torch 2.9.1, vLLM 0.16.0, Ray 2.57.0
(with dashboard), Transformer Engine 2.18.0, CUDA 12.9 build tools, PyArrow,
sympy, pylatexenc and the Hugging Face CLI. The strict attention core also
imports FlashAttention 4 (`flash-attn-4`), and vime requires NumPy 1.x. APEX is
optional. Without such an environment, build one as described under
[Fresh environment](#fresh-environment). Use a fresh environment per build.
The recipe uses the active environment. No public image digest was supplied.
Record the actual image digest where applicable, driver and pip freeze with the run.

From the recipes root, run in Bash. Choose a **new** work directory on
persistent local storage, with space for both checkpoints and per-step rank
dumps. Change CFG, GPU count and work path together for another row.

```bash
set -euo pipefail
CFG=h200
GPUS=4
W=/data/qwen-h200-4
R="$PWD/models/qwen3-8b/run.py"
python3 "$R" sources "$CFG" --work "$W"
K="$W/RL-Kernel"
python3 "$R" plan "$CFG" --work "$W"
python3 -m pip install --no-deps -e "$W/vime"
KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1 \
  python3 -m pip install --no-build-isolation -e "$K"
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir "$W/checkpoints/Qwen3-8B"
python3 "$R" prepare "$CFG" --work "$W"
python3 -m pip freeze > "$W/environment.txt"
nvidia-smi > "$W/devices.txt"
```

For an existing full HF snapshot at that revision, replace the download with a
symlink to the same directory name. Preparation fetches DAPO-Math-17k at a
pinned revision and checks its SHA-256, deduplicates by source index, maps
prompt messages and ground truth to `prompt` and `label` for DeepScaler, and
converts the 36-layer checkpoint to Megatron torch-dist. Conversion disables
gradient-accumulation fusion, as training does, so it needs no APEX. The saved
weights do not depend on that flag. The runner checks the converted JSONL
SHA-256 against
[the upstream reproducibility record](https://github.com/RL-Align/RL-Kernel/blob/367022afdecd5cf4d9f6c0dad0a0e34c128e05d4/docs/integrations/orchestrators/vime/dense/REPRODUCTION.md).
Do not reuse a converted checkpoint from another snapshot.

### Fresh environment

Right after `sources`, run [build_env.sh](build_env.sh) on a GPU node of the
allocation. Then put the new environment first on PATH and continue without
the two `pip install` commands. The script needs conda and a host gcc/g++ that
CUDA 12.9 accepts. It creates `$W/env/py311` and a CUDA 12.9 toolchain in
`$W/env/cuda129`, and builds the Transformer Engine 2.18.0 PyTorch extension,
for which no torch 2.9.1 wheel exists. It also builds RL-Kernel and checks the
imports. [constraints.txt](constraints.txt) holds the pins of the environment
that ran the [h200 validation](h200-validation.md). pip then reports vLLM's
`transformers<5` and OpenCV's NumPy 2 requirements. Both are expected.

In the same shell, keep Transformer Engine on this environment's CUDA 12
libraries for `prepare`, which imports it during conversion, and for
`ray start`. It searches `NVRTC_HOME`, `CUDA_HOME` and `/usr/local/cuda` before
the pip wheels. With `CUDNN_HOME` set it loads only `libcudnn.so.9`.

```bash
bash models/qwen3-8b/cuda/build_env.sh "$W"
export PATH="$W/env/py311/bin:$PATH"
SITE=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export NVRTC_HOME="$SITE/nvidia/cuda_nvrtc" CURAND_HOME="$SITE/nvidia/curand"
unset CUDA_HOME CUDA_PATH CUDNN_HOME CUDNN_PATH
```

## Run and verify

Start a fresh local Ray head with a free dashboard port. The example reserves
200 GB of object store as in the H100 guide. Check host RAM and /dev/shm and
size it for the allocation. Never attach to a shared Ray head. Ray workers
need far more threads than a login node's typical soft process limit, which
Slurm propagates into jobs by default. Under it, workers abort with
`boost::thread_resource_error` and job submission times out with HTTP 504.
Raise the soft limit first.

```bash
ulimit -Su "$(ulimit -Hu)"
ray start --head --include-dashboard=true --dashboard-host=127.0.0.1 \
  --dashboard-port=8265 --num-gpus="$GPUS" --object-store-memory=200000000000
python3 "$R" smoke "$CFG" --work "$W"
python3 "$R" run "$CFG" --work "$W"
```

Smoke runs three real updates on the same workload in a separate directory.
Stop on failure. The full invocation starts from the initial checkpoint and
runs all 20 steps (200 on H100). To skip the extra billed smoke job, execute
only the full invocation after setup. For the paired H100 baseline also run
`python3 "$R" run h100 --work "$W" --native` in the H100 workspace.
No native arm runs implicitly. Stop only your own dedicated Ray instance with
`ray stop` after all jobs finish. If interrupted, inspect the printed job and
Ray status before releasing the allocation.

The launcher runs doctor, checks for busy devices and submits with a unique
ID under `$W/runs`. Keep failed directories. To recheck a full run on the same
trusted workspace, set RUN to its printed directory and execute:

```bash
python3 "$R" verify "$CFG" --work "$W" --run-dir "$RUN"
```

Add `--native` for a baseline. Keep manifest.json, run-validation.json, run.log,
ray-status.txt, readbacks, mismatch-sidecars, weight-audit and train-data.
Require Ray success, unchanged sources, expected graph and provider readbacks,
positive learning rates, nonzero gradient evidence, changed exported weights
and complete rank snapshots. Check worker logs for restarts before reporting.
For H200 G11 require 20 steps, 2,560 samples and zero bit mismatches and zero
maximum absolute gap over all valid response tokens. Report the actual
`train_rollout_logprob.element_count`, never the padded maximum. Four GPUs
produce 80 rank files. Leave baseline metrics missing unless measured.
A short run tests within-run agreement only.

## What is held fixed

Full-model GRPO updates the actor, with frozen reference weights. Each step
uses 8 prompts × 16 samples, seeds 1234, max response 7,168, 4,096 tokens/GPU,
temperature 1, top-p 1, LR 5e-7, KL 0.001, vLLM fraction 0.4 and full decode
graphs. The runner selects #377's G11 (aligned) or G10 (native) explicitly
from the dense runner. Both reuse rollout scores for the loss and independently
recompute training scores for comparison. The
[quick path](https://github.com/RL-Align/RL-Kernel/blob/367022afdecd5cf4d9f6c0dad0a0e34c128e05d4/docs/usage/qwen3-vime-consistency.md#cuda-quick-path)
defaults to a smaller no-reuse workload.

[Source setup](../sources.py) pins RL-Kernel and reconstructs its CUDA vime
tree from the public base and verified patch alongside pinned Megatron.
The H100 results used different historical revisions. These commands target
the workload on the pinned integration. Only the four-card checkout receives
[the allocation patch](h200-4gpu.patch), checked by SHA-256 and resulting Git
tree. It keeps virtual TP8 and padded vocabulary 152576. CP1 removes context
sharding and one rollout engine handles all samples. Check peak memory during
smoke. If that configuration fails, preserve the failure and use a fresh
h200-8gpu workspace with GPUS=8. Report any change of workload separately.
