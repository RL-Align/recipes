# h200 validation record — 2026-12-29

The [h200](h200.json) config, aligned arm G11, ran with this recipe's
commands on one dedicated Slurm node with 4 × NVIDIA H200 143,771 MiB,
driver 580.196.11. The workspace was prepared with the data revision and
conversion flag that `prepare` now applies. The 3-step smoke ran first, then
the 20-step run from the initial checkpoint.

| Input | Value |
| --- | --- |
| RL-Kernel | 367022afd with [h200-4gpu.patch](h200-4gpu.patch), tree `6824daca604e96d1295c5612c09a59295baefafe` |
| vime | tree `f1e20b7ab0af3c50890eb4008e46f479984135a2` |
| Megatron-LM | `1dcf0dafa884ad52ffb243625717a3471643e087` |
| Model | Qwen/Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218` |
| Data | DAPO-Math-17k `65877096c24ffa7abc4e4fa5edb95cf3413a5674`, converted JSONL SHA-256 `73e2166517fd635e1157aff17202f86a5cced44ca1669e6f49d2d63a59bf509d` |
| Environment | Python 3.11.15, torch 2.9.1 (CUDA 12.8), vLLM 0.16.0, Ray 2.57.0, Transformer Engine 2.18.0, transformers 5.13.1, flash-attn-4 4.0.0b45, NumPy 1.26.4, NCCL 2.27.5 |

The runs used an environment built with the pins in
[constraints.txt](constraints.txt) before [build_env.sh](build_env.sh)
existed. A later build_env.sh build from scratch on the same cluster differed
from it only in fastapi, httpcore2, httpx2 and typer patch versions, and
`prepare` ran end to end on it. Training was not repeated on that build.

## Results

| Run | Steps | Samples | Response tokens compared | Bit mismatches | Max. abs. gap | KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoke | 3 | 384 | 2,342,587 | 0 | 0 | 0 |
| Full | 20 | 2,560 | 16,081,629 | 0 | 0 | 0 |

Token counts are `train_rollout_logprob.element_count`. Both validation
reports pass without errors. In every step, the runtime logprob metrics
report zero mismatches. All 80 (smoke: 12) rank snapshots are comparable.
Readbacks show the RL-Kernel attention, FFN and logprob backends in all 4
training and 8 rollout processes. Ray reports the job succeeded, and every
actor reports zero restarts. The only actor exit came after the last step.
`run.py verify` from this checkout and from main both regenerate the report
byte for byte.

## Performance

Measured during the same runs, not acceptance evidence.

| Run | Step time, mean (min–max) | Training phase, mean | Peak GPU memory | Peak job host memory |
| --- | ---: | ---: | ---: | ---: |
| Smoke | 317 s (305–325) | 173 s | 100,407 MiB | 137.8 GB |
| Full | 324 s (299–348) | 174 s | 100,519 MiB | 143.8 GB |

Step times are vime's `perf/step_time`. GPU memory was sampled every 15 s.
Host memory is the job cgroup peak. No native G10 baseline ran, so there is
no overhead figure. Twenty steps test within-run agreement only. They do not
establish a long-run, eight-GPU or cross-node result.

## Retained evidence

The run directories, logs and pip freeze stay outside the repository because
they contain host paths. A `SHA256SUMS` list covers every file of each run
directory.

| Item | SHA-256 |
| --- | --- |
| Full run `SHA256SUMS` (10,325 files) | `a8b8dfe3e40e7bcb230181778013fc5b2abe87f151967edf960b389812831f78` |
| Smoke `SHA256SUMS` (1,552 files) | `3f8de71a9d98846d3f0bafc4b6d7039a98040b65f3738e56cfd81c22f57cb682` |
| Full run `manifest.json` | `796882f4dfd3fe7608a3987bb9e7f8fded3d415355cd7012de1ec3dcbe58f116` |
| Full run `run-validation.json` | `5bc36d4d056c5c9b2c3a5f3d81c01f884c2265d2478432bac0667d6986ffada4` |
| Evidence archive: reports, manifests, readbacks, weight audits, logs, pip freeze and nvidia-smi | `5433b4fa3722366fb3d8ead9b8ad6575203529a94c9a976df98701a271c71b17` |
