# Qwen3-8B · ROCm · vime

One dedicated node with 8 × MI300X 192 GB (gfx942), Megatron TP4 CP2 PP1,
two colocated TP4 vLLM engines. Full 36-layer actor updates with frozen
reference weights. The [allocation](mi300x.json) follows
[#400](https://github.com/RL-Align/RL-Kernel/pull/400) for 200 GRPO steps,
one prompt × eight samples per step, both seeds 1234, KL 0.001, max response
7,168, token budget 4,096 per GPU and vLLM fraction 0.38.

## Historical results and scope

The [archived G10/G11 comparison](https://github.com/RL-Align/RL-Kernel/tree/367022afdecd5cf4d9f6c0dad0a0e34c128e05d4/reports/archive/experiments/dense/pr396_rocm_s1234_g10_g11_200)
used RL-Kernel 7a9f3b5657ac380ae2419539975498513d18c490, rollout-logprob reuse
for the loss and independent mismatch metrics. Both arms finished 200 steps.
G11 had zero mismatches. The
[current ROCm integration](https://github.com/RL-Align/RL-Kernel/blob/367022afdecd5cf4d9f6c0dad0a0e34c128e05d4/docs/usage/qwen3-vime-consistency.md#rocm-mi300x-and-gfx942)
disables reuse in both arms. This recipe exercises that path with the #400
workload. Keep results separate. Source reconstruction and plan checked on CPU,
new GPU validation pending.

## Build in an isolated environment

Use a clean HIP environment with Python 3.12, compatible Ray, AITER/CK,
Triton, PyArrow, HF CLI, vime training dependencies and ROCm vLLM build tools.
The upstream companion record cites torch 2.12.0+rocm7.14.0a20260608 and
HIP 7.14.60850. No portable image digest was published with this recipe.
Record the host image digest if applicable and package versions. Start in the
recipes root with persistent space for source builds, two checkpoints and dumps.

```bash
set -euo pipefail
W=/data/qwen-mi300x
R="$PWD/models/qwen3-8b/run.py"
python3 "$R" sources mi300x --work "$W"
K="$W/RL-Kernel"
python3 "$R" plan mi300x --work "$W"
python3 -m pip install --no-deps -e "$W/vime"
VLLM_TARGET_DEVICE=rocm python3 -m pip install --no-build-isolation -e "$W/vllm"
python3 -m pip install --no-build-isolation -e "$K"
export PYTHONPATH="$K:$W/vime:$W/Megatron-LM:$W/vllm"
python3 -c 'import vllm, vllm._C, vllm.cumem_allocator; print(vllm.__file__, vllm._C.__file__, vllm.cumem_allocator.__file__)'
python3 -m pip freeze > "$W/environment.txt"
```

The [bootstrap](../sources.py) applies the pinned ROCm vime and Megatron
patches, then reconstructs vLLM from public b22afe45 plus vllm-base.patch
and vllm.patch. It verifies SHA-256 and intermediate/final Git trees.
All module paths must point into this build. See the pinned
[companion instructions](https://github.com/RL-Align/RL-Kernel/blob/367022afdecd5cf4d9f6c0dad0a0e34c128e05d4/rl_engine/integrations/orchestrators/vime/patches/rocm_attention/README.md)
for build checks. Keep generated artifacts outside tracked sources.

## Prepare and run

```bash
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir "$W/checkpoints/Qwen3-8B"
mkdir -p "$W/data/datasets"
python3 "$K/rl_engine/integrations/orchestrators/vime/experiments/dense/prepare_dapo_data.py" \
  --download --source "$W/data/datasets/dapo-math-17k.parquet" \
  --output "$W/data/datasets/dapo-math-17k.vime.jsonl"
(
  cd "$W/vime"
  source scripts/models/qwen3-8B.sh
  python3 tools/convert_hf_to_torch_dist.py "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$W/checkpoints/Qwen3-8B" --save "$W/checkpoints/Qwen3-8B_torch_dist"
)
python3 "$R" smoke mi300x --work "$W"
python3 "$R" run mi300x --work "$W"
python3 "$R" run mi300x --work "$W" --native
```

The converter maps DAPO prompt messages and reward ground truth to prompt/label
for DeepScaler. The runner checks the same JSONL digest as CUDA. The three-step
smoke and full runs are independent. Use devices 0–7 with no existing Ray
cluster. The upstream runner manages its own Ray lifecycle (base ports
8090 and 48025). Preserve each printed run directory under `$W/runs`.

Set RUN to a trusted full run and repeat the raw tensor comparison with
`python3 "$R" verify mi300x --work "$W" --run-dir "$RUN"` (add `--native` for P/P).
Require single-arm-summary.json passed, unchanged frozen inputs, complete
provider readbacks, 1,600 samples with positive compared token count and
bitwise equality on R/R. Native mismatches are measured. Keep arms/*/validation.json,
launcher.log, dumps and mismatch_sidecars. Check the logs for optimizer updates
and worker restarts before publishing. ROCm lacks CUDA's exported-weight audit,
so this check alone cannot certify weight synchronization or trajectory equality.
