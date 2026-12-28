# SPDX-License-Identifier: MIT
"""CPU-only tests for the MiniMax-H3 recipe: pins, the non-mutating plan and the acceptance check."""

import json
import os
import re
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "models/minimax-h3/cuda"
LOCK = json.loads((BOOK / "sources.lock.json").read_text())
KERNEL, OMNI = LOCK["rl_kernel"]["commit"], LOCK["verl_omni"]["commit"]
verify = runpy.run_path(str(BOOK / "verify.py"))["verify"]

GATE = {
    "rollout_corr/rlk_velocity_mismatch": 0.0,
    "rollout_corr/rlk_mean_mismatch": 0.0,
    "rollout_corr/rlk_digests_compared": 192.0,
    "rollout_corr/logprob_abs_diff_max": 0.0,
    "actor/rollout_corr/rlk_train_velocity_mismatch": 0.0,
    "actor/rollout_corr/rlk_train_mean_mismatch": 0.0,
    "actor/rollout_corr/rlk_train_digests_compared": 96.0,
}
COMMON = {
    "actor/grad_norm": 5e-4,
    "actor/lr": 3e-4,
    "train/nonfinite_grad_steps": 0,
    "timing_s/gen": 28.0,
    "timing_s/old_log_prob": 8.0,
    "timing_s/update_actor": 29.0,
    "timing_s/update_weights": 5.0,
    "timing_s/step": 72.0,
}


def leaves(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from leaves(value)
    else:
        yield str(node)


class TestMiniMaxH3(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def launcher(self, *args, **env):
        return subprocess.run(
            ["bash", str(BOOK / "run.sh"), *args],
            env={"PATH": os.environ["PATH"], "HOME": str(self.scratch), **env},
            capture_output=True,
            text=True,
        )

    def report(self, variant="rr", planned=2, code=0, kernel=KERNEL, steps=None):
        """verify() on a synthetic run; `steps` maps a step number to its metric overrides."""
        lines = []
        for number, changes in (steps or {1: {}, 2: {}}).items():
            metrics = {**(GATE if variant != "stock" else {}), **COMMON, **changes}
            body = " - ".join(f"{k}:{v}" for k, v in metrics.items() if v is not None)
            lines.append(f"(TaskRunner pid=1) step:{number} - {body}")
        (self.scratch / "train.log").write_text("noise\n" + "\n".join(lines) + "\n")
        (self.scratch / "run_info.txt").write_text(
            f"variant {variant} layout tp4cp1dp2 nodes 2 gpus 8 rollout_tp 4 steps {planned}\n"
            f"rl-kernel {kernel}\nverl-omni {OMNI}\n      4 NVIDIA H100, 580.0\nexit {code}\n"
        )
        return verify(self.scratch, KERNEL, OMNI)

    def test_pins_are_immutable_and_documented(self):
        guide = (BOOK / "README.md").read_text()
        for value in leaves(LOCK):
            if re.fullmatch(r"(sha256:)?[0-9a-f]{40,64}", value):
                self.assertIn(value, guide)
        for source in ("rl_kernel", "verl_omni"):
            for key in ("commit", "tree"):
                self.assertRegex(LOCK[source][key], r"^[0-9a-f]{40}$")
        for asset in LOCK["assets"].values():
            self.assertRegex(asset["revision"], r"^[0-9a-f]{40}$")

    def test_plan_changes_nothing(self):
        root = self.scratch / "workspace"
        for variant in ("gate", "rr", "stock"):
            result = self.launcher("plan", variant, H3_E2E_ROOT=str(root), VERL_OMNI_COMMIT="0" * 40)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(KERNEL, result.stdout)
            self.assertIn(OMNI, result.stdout)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_launcher_refuses_a_wrong_or_missing_source(self):
        self.assertEqual(self.launcher("train").returncode, 2)
        self.assertIn("H3_E2E_ROOT", self.launcher("plan").stderr)
        env = {"H3_E2E_ROOT": str(self.scratch / "workspace")}
        for action in (("setup",), ("gate",), ("slurm", "rr")):
            self.assertIn("run.sh fetch", self.launcher(*action, **env).stderr)
        repo = self.scratch / "other"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(
            ["git", "-C", str(repo), *identity, "commit", "-q", "--allow-empty", "-m", "x"], check=True
        )
        for action in ("fetch", "gate"):
            result = self.launcher(action, RL_KERNEL_DIR=str(repo), **env)
            self.assertEqual(result.returncode, 1)
            self.assertIn(KERNEL, result.stderr)

    def test_acceptance_passes_a_clean_run(self):
        for variant in ("gate", "rr"):
            report = self.report(variant)
            self.assertEqual((report["verdict"], report["errors"]), ("PASS", []))
        self.assertEqual(report["median_seconds_from_step_2"]["step"], 72.0)

    def test_acceptance_ignores_speed(self):
        self.assertEqual(self.report(steps={1: {}, 2: {"timing_s/step": 9999.0}})["verdict"], "PASS")

    def test_acceptance_rejects_one_changed_value(self):
        for name in GATE:
            for value in (1.0, None):
                with self.subTest(name=name, value=value):
                    self.assertEqual(self.report(steps={1: {}, 2: {name: value}})["verdict"], "FAIL")
        for name, value in (
            ("rollout_corr/logprob_abs_diff_max", 1e-12),
            ("actor/grad_norm", 0.0),
            ("actor/grad_norm", "nan"),
            ("actor/grad_norm", "inf"),
            ("actor/grad_norm", None),
            ("actor/lr", 0.0),
            ("train/nonfinite_grad_steps", 1),
        ):
            with self.subTest(name=name, value=value):
                self.assertEqual(self.report(steps={1: {}, 2: {name: value}})["verdict"], "FAIL")

    def test_acceptance_rejects_incomplete_or_foreign_runs(self):
        for name, run in {
            "failed": {"code": 1},
            "other commit": {"kernel": "0" * 40},
            "stopped early": {"planned": 8},
            "missing step": {"steps": {1: {}, 3: {}}},
            "stock": {"variant": "stock", "steps": {1: {"rollout_corr/logprob_abs_diff_max": 3e-5}, 2: {}}},
        }.items():
            with self.subTest(name=name):
                self.assertEqual(self.report(**run)["verdict"], "FAIL")
