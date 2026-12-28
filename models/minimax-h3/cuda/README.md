# MiniMax-H3 on NVIDIA H100

FlowGRPO LoRA training of MiniMax-H3 text-to-audio-video (T2VA) on eight H100
GPUs with verl-omni. The actor and the vLLM-Omni rollout both run RL-Kernel's
H3 DiT, and every step checks bit for bit that they agree.

**Status: PASS on 2 nodes × 4 H100** (2026-12): zero train–rollout mismatches in
the 2-step gate, 8-step and 100-step runs. See [Status](#status) for what has not
been run.

## Scope

| Item | Value |
| --- | --- |
| Model | MiniMax-H3 FL2VA pipeline, all layers; the base weights are frozen |
| Trained | DiT LoRA, rank 64 / alpha 128, learning rate 3e-4 |
| Hardware | 8 × H100 (94 GB), as 2 nodes × 4 GPUs |
| Actor | TP4 × DP2, one TP4 grid per node |
| Rollout | 2 × TP4 vLLM-Omni engines, one per node, on the actor's GPUs |
| Step | 4 prompts × 4 samples, 2 optimizer steps |
| Sample | 256 × 384, 121 frames, 10 denoising steps; a 3-step window within the first 8 is trained |
| Reward | CLAP + ImageBind |
| Data | 16 training and 4 test prompts, from the RL-Kernel checkout |

Three variants run this workload:

- `gate`: RL-Kernel on both sides, 2 steps. Run it first.
- `rr`: the same for `STEPS` steps (default 8).
- `stock`: unmodified verl-omni code paths, with an FSDP2 + Ulysses SP2 actor and
  the FlashAttention-3 pair, for `STEPS` steps. It is the baseline for speed and
  for the size of the usual train–rollout gap.

## Pins

[`sources.lock.json`](sources.lock.json) holds the versions, and `run.sh` reads
them from there.

| Component | Pin |
| --- | --- |
| RL-Kernel | `32a6ded5e123fa03c412dbbfeac3d9f8d828a901`, tree `69c74d56daa4c3461df78ef663d162f340f425fe` ([RL-Kernel#1090](https://github.com/RL-Align/RL-Kernel/pull/1090)) |
| verl-omni | [`fusheng-ji/verl-omni`](https://github.com/fusheng-ji/verl-omni) `d87ba139312c5cb509fcdd05cc91086f2b92433f`, tree `7f089cfd7cd2aacd9e288501d7f7593f5f3e9c74` |
| Python packages | RL-Kernel's `h3-env.lock.txt`, SHA-256 `9ca923b4e3845464d977ec55f9e2048091b4c006e9e3436e5d4b24ee925a1c4c`: Python 3.12.13, PyTorch 2.14.0+cu130, vLLM 0.33.0, vLLM-Omni `6039984e`, verl `2b4ed682`, Diffusers 0.43.0, Transformers 5.19.0 |
| Reward code | ImageBind `53680b02d7e37b19b124fa37bae4b6c98c38f5be`, pytorchvideo `6cdc929315aab1b5674b6dcf73b16ec99147735f` |
| Base image | `nvidia/cuda:13.0.3-devel-ubuntu24.04`, `sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266` |
| Model | `MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe` |
| CLAP | `laion/larger_clap_general@ada0c23a36c4e8582805bb38fec3905903f18b41` |
| ImageBind weights | `seung275/imagebind_huge.pth@b17ac77b71715c0dcefe5600b6a4b25f7cbc8012`, SHA-256 `d6f6c22bedcc90708448d5d2fbb7b2db9c73f505dc89bd0b2e09b23af1b62157` |
| `stock` attention | `kernels-community/flash-attn3` v1, `acb0f42e6901d3e9effa8a83bd32bc2bf0cfdfc2` |

The verl-omni fork adds the RL-Kernel actor engine and the two launchers. RL-Kernel's
`test-h3` branch has since moved this integration into a plug-in for unmodified
verl-omni; this recipe stays on the versions behind the H100 results below.

The MiniMax-H3 weights have their own license; read it on the model page first.

## Prepare

You need:

- a workspace with 300 GB free that both nodes can see;
- NVIDIA driver R580 or newer, and `python3` and `git` on the host;
- for the host environment also `uv`, `ffmpeg`, a CUDA 13.0 toolkit and, across
  nodes, the InfiniBand user libraries (`libibverbs1`, `ibverbs-providers`).

```bash
export H3_E2E_ROOT=/shared/h3-verl-omni
RECIPE=$PWD/models/minimax-h3/cuda/run.sh   # from the root of this repository
bash $RECIPE plan     # prints pins, paths and commands; changes nothing
bash $RECIPE fetch    # RL-Kernel at the pinned commit, source tree checked
bash $RECIPE setup    # Python environment, weights (about 210 GB), prompts
```

Run `setup` on an H100 host if you want the `stock` variant: only there does it
download the FlashAttention-3 kernel. It can be rerun, and skips what is complete.
It ends with `data ok`.

### With a container

The image holds the Python environment and verl-omni, not the weights. Build it
after `fetch`, then set `CONTAINER` for every later command:

```bash
cd $H3_E2E_ROOT/src/RL-Kernel
docker build -f docker/Dockerfile.h3 -t rl-kernel:h3-verl-omni --build-arg \
  BASE_IMAGE=nvidia/cuda@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266 .
enroot import -o $H3_E2E_ROOT/h3.sqsh dockerd://rl-kernel:h3-verl-omni
export CONTAINER=$H3_E2E_ROOT/h3.sqsh
```

`CONTAINER` takes a Docker image name, an enroot `.sqsh` or an Apptainer `.sif`.
RL-Kernel's
[guide](https://github.com/RL-Align/RL-Kernel/blob/32a6ded5e123fa03c412dbbfeac3d9f8d828a901/scripts/h3_verl_omni/README.md#with-the-image-recommended)
also builds the image without Docker. If your weights are symlinks, list the
directories they point to in `H3_EXTRA_BINDS` (colon-separated).

## Run

Under Slurm, on 2 nodes × 4 GPUs:

```bash
bash $RECIPE slurm gate -p <partition>
STEPS=8 bash $RECIPE slurm rr -p <partition>
STEPS=8 bash $RECIPE slurm stock -p <partition>
```

Options after the variant go to `sbatch` and override the defaults `-N 2
--gpus-per-node=4`. The template takes whole nodes and asks for 4 hours.

Without Slurm, start the same command on both nodes, with `NODE_RANK=0` on the
first and `NODE_RANK=1` on the second:

```bash
export NNODES=2 NODE_RANK=0 MASTER_ADDR=<address of the first node> RUN_TAG=gate-1
bash $RECIPE gate
```

On one node with eight GPUs, `bash $RECIPE gate` needs no other settings.

`run.sh` builds RL-Kernel's CUDA extension on the GPUs it runs on, which takes about
a minute. It stops if the GPUs are in use or RL-Kernel is not at the pinned commit.
Each run writes a new directory, `$H3_E2E_ROOT/runs/<variant>-<layout>-<tag>/`, and
failed runs are kept. Runs at the same time need separate checkouts: set
`RL_KERNEL_DIR` for `fetch` and for the run.

## Check the result

```bash
bash $RECIPE verify $H3_E2E_ROOT/runs/<variant>-<layout>-<tag>
```

`verify` exits 0 and prints `"verdict": "PASS"` only if all of this holds:

- the run exited 0 at the pinned commits, and logged every planned step once;
- on every step, all 192 rollout digests (velocities and SDE means, video and
  audio) equal the actor's recomputation;
- on every step, all 96 training digests of the first optimizer step do too. The
  second one starts from updated weights, so it has no rollout to compare with;
- `logprob_abs_diff_max` is exactly 0 on every step;
- every step has a finite, non-zero gradient norm and learning rate.

There is no tolerance. The digest counts belong to the workload above, so a run with
another batch shape fails the check. The comparison on step N + 1 also covers the LoRA sync after
step N, because a rollout on old weights would not match. The sync after the last
step has no later comparison. `verify` reports step times without judging them, and
never passes a `stock` run, which has no such gate.

## H100 results

2 nodes × 4 H100, driver 580.178.04. Times are medians from step 2 on, in seconds;
memory is the highest value on any GPU.

| Run | Steps | Step | Rollout | Old log-prob | Actor update | Weight sync | Peak MiB | Largest log-prob gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gate`, host environment | 2 | 77.60 | 30.74 | 8.08 | 31.66 | 5.87 | 79,361 | 0 |
| `gate`, enroot image | 2 | 72.90 | 28.42 | 8.11 | 29.75 | 5.10 | 79,431 | 0 |
| `rr` | 8 | **72.30** | 28.16 | 7.92 | 28.98 | 5.59 | 79,999 | 0 |
| `stock` | 8 | **78.22** | 32.47 | 13.28 | 24.95 | 5.38 | 66,849 | 2.6e-5 to 3.5e-4, never 0 |
| `rr`, 100 steps | 100 | **74.94** | 29.41 | 8.12 | 30.14 | 5.89 | 80,079 | 0 |
| `stock`, 100 steps | 100 | **77.11** | 30.10 | 13.19 | 25.10 | 6.30 | 66,635 | 8.1e-6 to 1.9e-4, never 0 |
| `rr`, actor TP4 × CP2 | 8 | 131.35 | 28.87 | 12.88 | 81.48 | 6.41 | 78,219 | 0 |

- `rr` took 0.92 (8 steps) and 0.97 (100 steps) of the `stock` step time, and about
  13 GB more memory per GPU.
- The gate must be 0 on your machine too. Step times vary between runs: `gate` and
  `rr` run the same code.
- TP4 × CP2 (`ACTOR_CP=2 ACTOR_DP=1`) is correct but slow here; keep the default.

These runs used earlier commits of the same code: RL-Kernel `70fd7c5f` for the
2- and 8-step rows and `f9ff5b92` for the 100-step `rr`, whose `rl_engine/`, `csrc/`
and `setup.py` are identical to the pin. The 100-step `stock` run used fork commit
`fe69a89a`, which differs from the pin only in the RL-Kernel integration and its
launchers. To check a run of another commit, pass `--rl-kernel` and `--verl-omni`
to `verify`.

## Status

| Item | State |
| --- | --- |
| `gate`, `rr`, `stock` on 2 × 4 H100, host environment | Measured |
| `gate` on 2 × 4 H100, enroot image | Measured |
| `docker build`, Apptainer | Not run; the measured image was built with enroot |
| This `run.sh` on H100 | Not run; the RL-Kernel scripts it starts were |
| This `run.sh` on 1 node × 8 B200 | `fetch`, a new Python environment and `gate` passed with 0 mismatches; a launcher check, not an H100 result |
| 1 node × 8 H100 | Not run |
| Other GPU counts, larger video | Not covered |

The recipe reproduces train–rollout agreement and step time. It makes no claim about
reward: 16 prompts are too few to judge a trained model.

## If something fails

| Symptom | Cause |
| --- | --- |
| Exit 96, `need 4 idle GPUs` | The GPUs are in use, or Slurm gave the node without them: keep `--gpus-per-node` |
| `another run uses this RL-Kernel checkout` | Another run is active, or one was killed; the message names the lock directory to remove |
| `stock` or CP2 is several times slower across nodes | NCCL fell back to TCP: install the InfiniBand user libraries |
| The nodes do not find each other | Set `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the interface that connects them |
| Model path not found in the container | The weights are symlinks: set `H3_EXTRA_BINDS` |
| Out of memory with TP1 or TP2 | Only TP4 layouts fit in 94 GB |
