# SPDX-License-Identifier: MIT
"""Acceptance check for one MiniMax-H3 run directory.

usage: verify.py RUN [--rl-kernel COMMIT] [--verl-omni COMMIT]

Reads run_info.txt and train.log only, not the summary.json that the training side writes.
Prints a JSON report; exit 0 means every check passed. Step times are reported, never judged.
"""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

LOCK = json.loads((Path(__file__).resolve().parent / "sources.lock.json").read_text())
ROLLOUT = "rollout_corr/rlk_"
TRAINING = "actor/rollout_corr/rlk_train_"
GAP = "rollout_corr/logprob_abs_diff_max"
PHASES = ("step", "gen", "old_log_prob", "update_actor", "update_weights")


def read_info(text):
    """The `key value` lines of run_info.txt that acceptance needs."""
    info = {}
    for line in text.splitlines():
        words = line.split()
        if words[:1] == ["variant"]:
            info.update(zip(words[::2], words[1::2], strict=False))
        elif len(words) == 2 and words[0] in ("rl-kernel", "verl-omni", "exit"):
            info[words[0]] = words[1]
    return info


def read_steps(text):
    """[(step, {metric: value})] in log order, one entry per training-step line."""
    steps = []
    for line in text.splitlines():
        found = re.search(r"\bstep:(\d+) - ", line)
        if not found or " timing_s/step:" not in line:
            continue
        metrics = {}
        for item in line[found.end() :].split(" - "):
            name, _, value = item.strip().rpartition(":")
            try:
                metrics[name] = float(value)
            except ValueError:
                continue
        steps.append((int(found[1]), metrics))
    return steps


def verify(run, rl_kernel, verl_omni):
    info = read_info((run / "run_info.txt").read_text())
    steps = read_steps((run / "train.log").read_text(errors="replace"))
    want = LOCK["acceptance"]
    errors = []

    def check(ok, message):
        if not ok:
            errors.append(message)

    check(info.get("exit") == "0", f"exit code is {info.get('exit')}, not 0")
    check(info.get("rl-kernel") == rl_kernel, f"rl-kernel is {info.get('rl-kernel')}, not {rl_kernel}")
    check(info.get("verl-omni") == verl_omni, f"verl-omni is {info.get('verl-omni')}, not {verl_omni}")
    gated = info.get("variant") in ("gate", "rr")
    check(gated, f"variant {info.get('variant')} has no bitwise gate: this check never passes it")
    logged = [number for number, _ in steps]
    planned = int(info.get("steps", 0))
    check(planned > 0 and logged == list(range(1, planned + 1)), f"logged steps {logged}, planned {planned}")

    for number, m in steps:
        equal = {"train/nonfinite_grad_steps": 0}
        if gated:
            equal |= {
                ROLLOUT + "digests_compared": want["rollout_digests_per_step"],
                ROLLOUT + "velocity_mismatch": 0,
                ROLLOUT + "mean_mismatch": 0,
                TRAINING + "digests_compared": want["training_digests_per_step"],
                TRAINING + "velocity_mismatch": 0,
                TRAINING + "mean_mismatch": 0,
                GAP: 0,
            }
        for name, value in equal.items():
            check(m.get(name) == value, f"step {number}: {name} is {m.get(name)}, not {value}")
        for name in ("actor/grad_norm", "actor/lr"):
            value = m.get(name, math.nan)
            check(
                math.isfinite(value) and value > 0, f"step {number}: {name} is {value}, no optimizer update"
            )

    gaps = [m[GAP] for _, m in steps if GAP in m]
    later = [m for number, m in steps if number >= 2]
    return {
        "verdict": "FAIL" if errors else "PASS",
        "variant": info.get("variant"),
        "steps": len(steps),
        "logprob_abs_diff_max": [min(gaps), max(gaps)] if gaps else None,
        "median_seconds_from_step_2": {
            phase: round(statistics.median(m["timing_s/" + phase] for m in later), 2)
            for phase in PHASES
            if later and all("timing_s/" + phase in m for m in later)
        },
        "errors": errors,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--rl-kernel", default=LOCK["rl_kernel"]["commit"])
    parser.add_argument("--verl-omni", default=LOCK["verl_omni"]["commit"])
    args = parser.parse_args(argv)
    report = verify(args.run, args.rl_kernel, args.verl_omni)
    print(json.dumps(report, indent=2))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
