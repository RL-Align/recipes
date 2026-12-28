# SPDX-License-Identifier: MIT
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "models/qwen3-8b"


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.delitem(sys.modules, "sources", raising=False)
    return runpy.run_path(str(ROOT / "run.py"))


@pytest.mark.parametrize(
    ("name", "n", "cp", "steps", "batch"),
    [
        ("h100", 8, 2, 200, 128),
        ("h200", 4, 1, 20, 128),
        ("h200-8gpu", 8, 2, 20, 128),
        ("mi300x", 8, 2, 200, 8),
    ],
)
def test_config(recipe, name, n, cp, steps, batch):
    c = json.loads(recipe["CONFIGS"][name].read_text())
    assert c["tp"] == c["rollout_tp"] == 4
    assert c["gpus"] == c["tp"] * c["cp"] == n
    assert c["cp"] == cp and c["steps"] == steps
    assert c["prompts"] * c["samples"] == batch
    args = recipe["flags"](c, "consistency", steps, name == "mi300x")
    assert args[args.index("--steps") + 1] == str(steps)
    assert ("--require-updates" in args) == (name != "mi300x")
    assert (
        hashlib.sha256((ROOT / "cuda/h200-4gpu.patch").read_bytes()).hexdigest()
        == recipe["sources"].PATCH_SHA
    )


def test_h200_missing_rank_and_bad_bits(recipe, tmp_path):
    cfg = json.loads(recipe["CONFIGS"]["h200"].read_text())
    m = dict(
        topology=dict(gpus=4, tp=4, cp=1, rollout_tp=4, rollout_cp=1, rollout_engines=1, pp=1),
        gpu_inventory=[{"name": "H200"}] * 4,
        prompt_data_sha256=recipe["DATA_SHA"],
        num_rollout=20,
        arm={"group": "G11"},
        algorithm={"require_updates": True},
        train_command=["--use-rollout-logprobs"],
        batching={"global_batch_size": 128},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    scores = dict(element_count=10000, sample_count=2560, bitwise_equal=True)
    report = dict(passed=True, train_rollout_logprob=scores, runtime_scalar_logprob={"bitwise_zero": True})
    path = tmp_path / "run-validation.json"
    path.write_text(json.dumps(report))
    dumps = tmp_path / "train-data"
    dumps.mkdir()
    for step in range(20):
        for rank in range(4):
            (dumps / f"{step}.rank{rank}.pt").write_bytes(b"x")

    def check():
        recipe["check_result"](tmp_path, cfg, "consistency", 20, False)

    check()
    scores["bitwise_equal"] = False
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="failed CUDA"):
        check()
    (dumps / "19.rank3.pt").unlink()
    with pytest.raises(ValueError, match="snapshots"):
        check()


@pytest.mark.parametrize("name", ["h100", "h200", "h200-8gpu", "mi300x"])
def test_real_plan(recipe, name, tmp_path, monkeypatch):
    # Optional integration check against the pinned, prebuilt source workspaces.
    work = os.getenv("QWEN_WORK_" + name.upper().replace("-", "_"))
    if not work:
        pytest.skip("set QWEN_WORK_<CONFIG> to exercise the upstream CLI")
    command = [sys.executable, ROOT / "run.py", "plan", name, "--work", work]
    plan = json.loads(subprocess.check_output(command))
    args = plan["runner_command"]
    if name == "mi300x":
        assert args[args.index("--global-batch-size") + 1] == "8"
        assert args[args.index("--rollouts") + 1] == "200"
        return
    assert args[args.index("--group") + 1] == "G11"
    # No GPU inventory or Ray on CPU. Only generate the real runner's manifest.
    (tmp_path / "nvidia-smi").symlink_to("/bin/true")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    for flag in ["--model-root", "--ref-load", "--output-root", "--ray-bin", "--prompt-data"]:
        args[args.index(flag) + 1] = "/dev/null" if flag in ("--ray-bin", "--prompt-data") else str(tmp_path)
    subprocess.run([*args, "--run-id", "dry", "--dry-run"], check=True)
    m = json.loads((tmp_path / "dry/manifest.json").read_text())
    n = 4 if name == "h200" else 8
    assert m["topology"]["actor_gpus"] == m["topology"]["rollout_gpus"] == n
    assert m["topology"]["rollout_engines"] == n // 4
    assert m["num_rollout"] == (200 if name == "h100" else 20)
    assert m["runtime_env"]["env_vars"]["RL_KERNEL_STRICT_CANONICAL_TP"] == "8"
    assert m["batching"]["global_batch_size"] == 128
    assert "--use-rollout-logprobs" in m["train_command"]
