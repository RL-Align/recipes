# SPDX-License-Identifier: MIT
"""Qwen3-8B vime recipe. Run from a dedicated single-node allocation."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from uuid import uuid4

import sources

HERE = Path(__file__).resolve().parent
CONFIGS = {p.stem: p for backend in ("cuda", "rocm") for p in (HERE / backend).glob("*.json")}
DATA_SHA = "73e2166517fd635e1157aff17202f86a5cced44ca1669e6f49d2d63a59bf509d"
# The pinned CLI downloads from the dataset's main branch, where its old file name returns 404.
DAPO_URL = (
    "https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/"
    "65877096c24ffa7abc4e4fa5edb95cf3413a5674/data/dapo-math-17k.parquet"
)
DAPO_SHA = "534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 23), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_dapo(path, url=DAPO_URL, digest=DAPO_SHA):
    """Place the pinned parquet where the CLI looks, so it skips its own download."""
    source = path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        source = path.with_name(path.name + ".partial")
        with urllib.request.urlopen(url) as response, source.open("wb") as output:
            shutil.copyfileobj(response, output)
    if sha256(source) != digest:
        raise ValueError(f"unexpected DAPO-Math-17k parquet checksum: {source}")
    source.replace(path)


def convert_checkpoint(paths, env):
    """Run the CLI's converter command with gradient-accumulation fusion off.

    Megatron enables that fusion by default and then requires APEX's CUDA extension. The dense
    runner trains with --no-gradient-accumulation-fusion, and the flag does not change the saved
    weights. The CLI's prepare skips its own conversion once the reference checkpoint exists.
    """
    ref = Path(paths["ref_load"])
    if ref.exists():
        if not (ref / "latest_checkpointed_iteration.txt").is_file():
            raise ValueError(f"incomplete reference checkpoint; move it aside: {ref}")
        return
    vime = Path(paths["vime_root"])
    script = 'set -euo pipefail; source "$1"; shift; exec "$@" "${MODEL_ARGS[@]}"'
    command = [
        "bash",
        "-c",
        script,
        "convert",
        vime / "scripts/models/qwen3-8B.sh",
        paths["python"],
        vime / "tools/convert_hf_to_torch_dist.py",
        "--no-gradient-accumulation-fusion",
        "--hf-checkpoint",
        paths["model_root"],
        "--save",
        ref,
    ]
    # One converter process: keep it from adopting a multi-task Slurm step's SLURM_NTASKS as world size.
    single = dict(WORLD_SIZE="1", RANK="0", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1")
    ref.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        list(map(str, command)), env={**env, **single, "PYTHONPATH": paths["megatron_root"]}, check=True
    )


def profile(root, work, cfg, model, rocm):
    base = root / "configs/integrations/orchestrators/vime"
    if rocm:
        data = json.loads((base / "rocm_attention/mi300x-qwen3-8b.json").read_text())
        data["paths"] = {"vllm_root": str(work / "vllm"), "python": sys.executable}
        data["defaults"] = {"backend": "rocm", "ray-port": 8090, "ray-dashboard-port": 48025}
    else:
        data = json.loads((base / "dense/qwen3-8b-tp4-cp2.json").read_text())
        data["requirements"].update(gpu_model=cfg["gpu"], gpus=cfg["gpus"], context_parallel=cfg["cp"])
        # Keep the local commits reconstructed from the companion locks.
        for repo in data["repositories"].values():
            repo["revisions"] = {}
        data["runner_args"] = [
            ["--rollout-batch-size", str(cfg["prompts"])],
            ["--n-samples-per-prompt", str(cfg["samples"])],
            ["--global-batch-size", str(cfg["prompts"] * cfg["samples"])],
            ["--router-policy", "round_robin"],
        ]
    data["name"] = f"qwen3-8b-{cfg['gpus']}x{cfg['gpu']}"
    data["paths"].update(workspace=str(work), model_root=str(model), output_root=str(work / "runs"))
    return data


def flags(cfg, mode, steps, rocm):
    args = [
        "--mode",
        mode,
        "--tp",
        cfg["tp"],
        "--cp",
        cfg["cp"],
        "--rollout-tp",
        cfg["rollout_tp"],
        "--rollout-cp-size",
        1,
        "--steps",
        steps,
        "--seed",
        1234,
        "--rollout-seed",
        1234,
        "--temperature",
        1,
        "--top-p",
        1,
        "--kl-coef",
        0.001,
        "--max-response-len",
        7168,
        "--max-tokens-per-gpu",
        4096,
        "--vllm-gpu-memory-utilization",
        cfg["memory"],
        "--wait",
    ]
    if rocm:
        args.extend(
            [
                "--samples-per-prompt",
                cfg["samples"],
                "--rollout-batch-size",
                cfg["prompts"],
                "--global-batch-size",
                cfg["prompts"] * cfg["samples"],
            ]
        )
    else:
        args.extend(["--require-updates", "--ray-address", "http://127.0.0.1:8265"])
    return list(map(str, args))


def check_result(run, cfg, mode, steps, rocm):
    if rocm:
        result = json.loads((run / "single-arm-summary.json").read_text())
        if not (
            result["passed"]
            and result["metrics"]["element_count"] > 0
            and result["metrics"]["sample_count"] == steps * cfg["prompts"] * cfg["samples"]
            and (mode == "native" or result["metrics"]["bitwise_equal"])
            and result["topology_evidence"] == "reference"
            and result["mode"] == mode
            and result["num_rollout"] == steps
            and result["frozen_sources_match"]
            and result["launcher_returncode"] == 0
        ):
            raise ValueError("ROCm validation failed")
        return
    m = json.loads((run / "manifest.json").read_text())
    t = m["topology"]
    group = "G10" if mode == "native" else "G11"
    expected = {
        "gpus": cfg["gpus"],
        "tp": cfg["tp"],
        "cp": cfg["cp"],
        "rollout_tp": cfg["rollout_tp"],
        "rollout_engines": cfg["gpus"] // cfg["rollout_tp"],
        "pp": 1,
        "rollout_cp": 1,
    }
    if (
        any(t[k] != v for k, v in expected.items())
        or len(m["gpu_inventory"]) != cfg["gpus"]
        or any(cfg["gpu"] not in gpu["name"] for gpu in m["gpu_inventory"])
        or m["prompt_data_sha256"] != DATA_SHA
        or m["num_rollout"] != steps
        or m["arm"]["group"] != group
        or not m["algorithm"]["require_updates"]
        or "--use-rollout-logprobs" not in m["train_command"]
        or m["batching"]["global_batch_size"] != cfg["prompts"] * cfg["samples"]
    ):
        raise ValueError("manifest differs from requested workload")
    snapshots = {p.name for p in (run / "train-data").glob("*.pt") if p.stat().st_size}
    expected_files = {f"{step}.rank{rank}.pt" for step in range(steps) for rank in range(cfg["gpus"])}
    if snapshots != expected_files:
        raise ValueError("missing or unexpected training step/rank snapshots")
    report = json.loads((run / "run-validation.json").read_text())
    scores = report["train_rollout_logprob"]
    if (
        not report["passed"]
        or scores["element_count"] <= 0
        or scores["sample_count"] != steps * cfg["prompts"] * cfg["samples"]
        or (mode == "consistency" and not scores["bitwise_equal"])
        or (mode == "consistency" and not report["runtime_scalar_logprob"]["bitwise_zero"])
    ):
        raise ValueError("incomplete or failed CUDA validation")
    print("Compared response tokens:", scores["element_count"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sources", "prepare", "plan", "smoke", "run", "verify"])
    parser.add_argument("config", choices=sorted(CONFIGS))
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    cfg = json.loads(CONFIGS[args.config].read_text())
    work = args.work.resolve()
    root = work / "RL-Kernel"
    rocm = cfg["gpu"] == "MI300X"
    if cfg["gpus"] != cfg["tp"] * cfg["cp"] or cfg["gpus"] % cfg["rollout_tp"]:
        parser.error("invalid colocated topology")
    if args.action == "sources":
        sources.prepare(work, cfg)
        return
    if args.action == "prepare" and rocm:
        parser.error("follow rocm/README.md for the HIP checkpoint and data")
    if args.action == "verify" and not args.run_dir:
        parser.error("provide --run-dir for the full evidence run")
    mode = "native" if args.native else "consistency"
    steps = 3 if args.action == "smoke" else cfg["steps"]
    model = (args.model or work / "checkpoints/Qwen3-8B").resolve()
    sources.verify(work, cfg)
    data = profile(root, work, cfg, model, rocm)
    env = {k: v for k, v in os.environ.items() if not k.startswith("RLK_REPRO_")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        map(str, [root, work / "vime", work / "Megatron-LM", *([work / "vllm"] if rocm else [])])
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile.json"
        path.write_text(json.dumps(data))

        def cli(action, *opts, capture=False):
            return subprocess.run(
                [sys.executable, root / "rl_engine/entrypoints/repro.py", action, "--profile", path, *opts],
                cwd=root,
                env=env,
                check=True,
                stdout=subprocess.PIPE if capture else None,
                text=True,
            ).stdout

        options = flags(cfg, mode, steps, rocm)
        plan = json.loads(cli("plan", *options, capture=True))
        if args.action == "prepare":
            stage_dapo(Path(plan["paths"]["data_root"]) / "datasets/dapo-math-17k.parquet")
            convert_checkpoint(plan["paths"], env)
            cli("prepare", "--mode", mode, "--download-data", "--convert-checkpoint")
            return
        command = plan["runner_command"]
        if not rocm:
            # The CLI only exposes the no-reuse modes. The dense runner also
            # has #377's G10/G11 arms, both with independent mismatch sidecars.
            command[command.index("--group") + 1] = "G10" if args.native else "G11"
        if args.action == "plan":
            print(json.dumps(plan, indent=2))
            return
        if args.action == "verify":
            run = args.run_dir.resolve()
            if rocm:
                sys.path.insert(0, str(root))
                from rl_engine.integrations.orchestrators.vime.experiments.rocm_attention.validate_artifacts import (
                    compare_train_rollout_logps,
                )

                saved = json.loads((run / "single-arm-summary.json").read_text())["metrics"]
                arm = "p-p" if args.native else "r-r"
                replay = compare_train_rollout_logps(
                    run / "arms" / arm / "mismatch_sidecars",
                    require_exact=not args.native,
                    tensor_parallel_size=cfg["tp"],
                    context_parallel_size=cfg["cp"],
                )
                if not replay["passed"] or any(
                    replay[k] != saved[k]
                    for k in ["sample_count", "element_count", "bitwise_mismatch_count", "max_abs_diff"]
                ):
                    raise ValueError("ROCm tensor replay failed")
        else:
            run = work / "runs" / f"{args.config}-{mode}-{steps}-{uuid4().hex[:10]}"
            print("Run directory:", run, flush=True)
            if hashlib.sha256(Path(plan["paths"]["prompt_data"]).read_bytes()).hexdigest() != DATA_SHA:
                raise ValueError("unexpected DAPO JSONL checksum")
            if rocm:
                cli("run", *options, "--run-id", run.name)
            else:
                cli("doctor", "--mode", mode, "--ray-address", "http://127.0.0.1:8265")
                if subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
                ).strip():
                    raise RuntimeError("GPU allocation is busy")
                env["CUDNN_FRONTEND_CUDART_LIB_NAME"] = str(
                    Path(plan["paths"]["cuda_runtime_root"]) / "lib/libcudart.so.12"
                )
                subprocess.run([*command, "--run-id", run.name], cwd=root, env=env, check=True)
        if not rocm:
            cli("validate", "--run-dir", run)
        sources.verify(work, cfg)
        check_result(run, cfg, mode, steps, rocm)
        print("Validation passed:", run)


if __name__ == "__main__":
    main()
