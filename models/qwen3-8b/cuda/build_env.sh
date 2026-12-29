#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build a fresh CUDA runtime for a workspace created by `run.py sources`.
# Usage: build_env.sh WORK [ENV_PREFIX] [TOOLCHAIN_PREFIX]
# Run on a GPU node of the allocation. Needs conda and a host gcc/g++ that CUDA 12.9
# accepts (11.5 was used). The pins come from the environment of the h200 runs.
set -euo pipefail
W=$(realpath "$1")
ENV=${2:-$W/env/py311}
TC=${3:-$W/env/cuda129}
C="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/constraints.txt"
PY=$ENV/bin/python3
install() { "$PY" -m pip install -c "$C" "$@"; }
for repo in RL-Kernel vime Megatron-LM; do
  test -d "$W/$repo/.git" || { echo "run 'run.py sources' first: $W/$repo" >&2; exit 1; }
done
for prefix in "$ENV" "$TC"; do
  test ! -e "$prefix" || { echo "use a fresh prefix: $prefix" >&2; exit 1; }
done
# nvcc uses the host compiler, so the built extensions need no newer libstdc++ than the host.
CC=${CC:-$(command -v gcc)} || { echo "need gcc on PATH or CC" >&2; exit 1; }
CXX=${CXX:-$(command -v g++)} || { echo "need g++ on PATH or CXX" >&2; exit 1; }
command -v conda >/dev/null || { echo "need conda on PATH" >&2; exit 1; }
unset CUDA_HOME CUDA_PATH CPATH LIBRARY_PATH NVCC_PREPEND_FLAGS PYTHONPATH CUDNN_HOME CUDNN_PATH
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

conda create -y -q -p "$ENV" --override-channels -c conda-forge "python=3.11.15=*_cpython" pip
conda create -y -q -p "$TC" --override-channels -c conda-forge \
  cuda-version=12.9 cuda-toolkit=12.9.1 cuda-nvcc=12.9.86 gcc_linux-64=13 gxx_linux-64=13
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')

install "setuptools>=77,<81" wheel packaging ninja
install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1
"$PY" -c 'import torch; assert torch.version.cuda == "12.8", torch.version.cuda
assert torch.cuda.is_available(), "run on a GPU node"'
install vllm==0.16.0 "ray[default,cgraph]==2.57.0" nvidia-cudnn-frontend==1.28.0

# NVTX3 headers come from the pip wheel; the conda toolkit has none.
LIBS=$TC/lib:$TC/lib/stubs:$TC/targets/x86_64-linux/lib:$TC/targets/x86_64-linux/lib/stubs
BUILD=(CUDA_HOME="$TC" PATH="$TC/bin:$ENV/bin:$PATH" CC="$CC" CXX="$CXX" NVCC_PREPEND_FLAGS="-ccbin=$CXX"
  MAX_JOBS="${MAX_JOBS:-12}" LIBRARY_PATH="$LIBS")
INC=$TC/targets/x86_64-linux/include:$SITE/nvidia/nvtx/include
test -f "$SITE/nvidia/nvtx/include/nvtx3/nvToolsExt.h" || { echo "missing pip NVTX3 headers" >&2; exit 1; }

# Transformer Engine 2.18.0 publishes no PyTorch extension wheel for torch 2.9.1.
env "${BUILD[@]}" CPATH="$INC:$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include" \
  NVTE_FRAMEWORK=pytorch NVTE_WITH_NCCL_EP=0 NVTE_PYTORCH_FORCE_BUILD=TRUE \
  "$PY" -m pip install --no-build-isolation -c "$C" "transformer_engine[pytorch,core_cu12]==2.18.0"

install pylatexenc pyarrow wandb vllm-router==0.1.15 torch-memory-saver==0.0.10 \
  einops psutil regex six pydantic nvidia-ml-py httpx safetensors
install --no-deps "mbridge @ git+https://github.com/ISEEKYAN/mbridge.git@89eb10887887bc74853f89a4de258c0702932a1c"
install --no-deps -e "$W/vime"
# Strict CUDA attention imports the FlashAttention 4 CuTe API, which vLLM 0.16.0 does not bundle.
install flash-attn-4==4.0.0b45
env "${BUILD[@]}" CPATH="$INC" RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1 \
  "$PY" -m pip install --no-build-isolation -c "$C" -e "$W/RL-Kernel"
# RL-Kernel pins transformers 5.13.1; pip then reports vLLM's <5 requirement.
install transformers==5.13.1
# Megatron through vime asserts NumPy 1.x; pin the packages whose newer releases need NumPy 2.
install "numpy<2" "scipy<1.18" "ml_dtypes<0.6" pyarrow==19.0.1

# Same loader settings as for prepare and the Ray head (README): keep TE on pip CUDA 12 libraries.
test ! -e "$SITE/nvidia/cu13" || { echo "CUDA 13 wheels were pulled in: $SITE/nvidia/cu13" >&2; exit 1; }
NVRTC_HOME=$SITE/nvidia/cuda_nvrtc CURAND_HOME=$SITE/nvidia/curand \
  PYTHONPATH="$W/RL-Kernel:$W/vime:$W/Megatron-LM" "$PY" - <<'EOF'
from importlib.metadata import entry_points, version

want = {
    "torch": "2.9.1",
    "vllm": "0.16.0",
    "ray": "2.57.0",
    "transformer_engine": "2.18.0",
    "transformers": "5.13.1",
    "flash-attn-4": "4.0.0b45",
}
got = {name: version(name).split("+")[0] for name in want}
assert got == want, got
import numpy

assert numpy.__version__.startswith("1."), numpy.__version__
assert any(e.name == "rl_kernel" for e in entry_points(group="vllm.general_plugins"))
import megatron.training.training
import onnx
import pyarrow.parquet
import rl_engine._C
import transformer_engine.pytorch
import vime.backends.megatron_utils.actor
import vllm
from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core, _load_fa4_cute_op

StrictFlashAttention4Core._validate_api(_load_fa4_cute_op()[0])
print("environment OK:", got)
EOF
