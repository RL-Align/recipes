# SPDX-License-Identifier: MIT
"""Materialize the exact companion trees in a fresh workspace."""

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "367022afdecd5cf4d9f6c0dad0a0e34c128e05d4"
FOUR_TREE = "6824daca604e96d1295c5612c09a59295baefafe"
PATCH_SHA = "7e12145a82ce9ac7cc5b01477e94ce1d8bd30c9b78c0b3b3bef31fbb74da1545"
PATCHES = "rl_engine/integrations/orchestrators/vime/patches"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def checkout(path, project, revision):
    path.mkdir()
    git(path, "init", "-q")
    git(path, "remote", "add", "origin", f"https://github.com/{project}.git")
    git(path, "fetch", "--depth=1", "origin", revision)
    git(path, "checkout", "-q", "--detach", revision)


def apply(repo, patch, checksum, tree):
    if hashlib.sha256(patch.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"patch checksum mismatch: {patch}")
    git(repo, "apply", "--index", str(patch))
    if git(repo, "write-tree") != tree:
        raise ValueError(f"unexpected source tree after {patch}")
    git(
        repo,
        "-c",
        "user.name=Recipe",
        "-c",
        "user.email=recipe@example.invalid",
        "commit",
        "-qm",
        f"Apply {patch.name} ({checksum})",
    )


def bundle(root, rocm):
    directory = root / PATCHES / ("rocm_attention" if rocm else "dense")
    return directory, json.loads((directory / "sources.json").read_text())


def prepare(work, cfg):
    work.mkdir(parents=True, exist_ok=False)
    root = work / "RL-Kernel"
    checkout(root, "RL-Align/RL-Kernel", PIN)
    if cfg["gpus"] == 4:
        apply(root, HERE / "cuda/h200-4gpu.patch", PATCH_SHA, FOUR_TREE)
    rocm = cfg["gpu"] == "MI300X"
    directory, locks = bundle(root, rocm)
    for name, project, folder in [
        ("vime", "RL-Align/vime", "vime"),
        ("megatron", "NVIDIA/Megatron-LM", "Megatron-LM"),
        ("vllm", "vllm-project/vllm", "vllm"),
    ]:
        if name not in locks:
            continue
        item = locks[name]
        repo = work / folder
        revision = item.get("upstream_base") or item.get("base") or item["tested_commit"]
        checkout(repo, project, revision)
        if name == "vllm":
            apply(repo, directory / item["base_patch"], item["base_patch_sha256"], item["base_tree"])
        if "tree" in item:
            apply(repo, directory / f"{name}.patch", item.get("patch_sha256") or item["sha256"], item["tree"])
    verify(work, cfg)


def verify(work, cfg):
    root = work / "RL-Kernel"
    expected = FOUR_TREE if cfg["gpus"] == 4 else "0bcc72ef6ca9e39c29dc039e1834dfa5d011311b"
    if git(root, "rev-parse", "HEAD^{tree}") != expected or git(root, "status", "--porcelain"):
        raise ValueError("wrong or dirty RL-Kernel checkout for this allocation")
    _, locks = bundle(root, cfg["gpu"] == "MI300X")
    for key, item in locks.items():
        path = work / ("Megatron-LM" if key == "megatron" else key)
        ref = "HEAD^{tree}" if "tree" in item else "HEAD"
        if git(path, "rev-parse", ref) != (item.get("tree") or item["tested_commit"]) or git(
            path, "status", "--porcelain"
        ):
            raise ValueError(f"wrong or dirty companion source: {path}")
