# SPDX-License-Identifier: MIT
"""Build from immutable clean commits and save exact source/image provenance."""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "models/deepseek-v4/rocm/seven-layer"


def output(argv):
    return subprocess.check_output(argv, text=True).strip()


def select_base(pins, base_image, provenance_path, inspect_id):
    """Pinned registry reference, or a local content-equivalent flattening of exactly that reference.

    A host whose Docker storage cannot stack the pinned layers may build from a local flattened
    image only with a provenance record naming the same pinned reference and the image's actual ID.
    """
    pinned = pins["base_image"]["reference"]
    if base_image is None:
        if provenance_path is not None:
            raise ValueError("--base-provenance requires --base-image")
        return pinned, None
    if provenance_path is None:
        raise ValueError("a local base image requires --base-provenance")
    record = json.loads(Path(provenance_path).read_text())
    if record.get("status") != "CONTENT_EQUIVALENT_FLATTENED_BASE":
        raise ValueError("base provenance is not a verified flattening record")
    if record["source"]["reference"] != pinned:
        raise ValueError("flattened base derives from a different reference than the pinned base")
    if not record["result"].get("tree_digest_rootfs_vs_image_identical"):
        raise ValueError("flattened base lacks an identical rootfs/image tree digest")
    actual = inspect_id(base_image)
    if actual != record["result"]["image_id"]:
        raise ValueError(f"local base image {actual} differs from provenance {record['result']['image_id']}")
    return base_image, dict(
        image=base_image,
        image_id=actual,
        derived_from=pinned,
        provenance=record,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--base-image", help="local flattened base (default: pinned registry reference)")
    ap.add_argument("--base-provenance", type=Path, help="verification record of --base-image")
    args = ap.parse_args()
    if output(["git", "-C", str(ROOT), "status", "--porcelain"]):
        raise ValueError("commit recipe changes before rebuilding")
    pins = json.loads((BOOK / "sources.lock.json").read_text())
    base, local_base = select_base(
        pins,
        args.base_image,
        args.base_provenance,
        lambda image: output(["docker", "image", "inspect", "--format={{.Id}}", image]),
    )
    recipe_commit = output(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    tag = "rl-align/dsv4-seven-layer:actor-tp1-" + recipe_commit[:12]
    values = dict(
        BASE_IMAGE=base,
        RLK_SHA=pins["kernel"]["commit"],
        RLK_TREE=pins["kernel"]["tree"],
        VERL_SHA=pins["verl"]["commit"],
        VERL_TREE=pins["verl"]["tree"],
        RECIPE_COMMIT=recipe_commit,
    )
    command = ["docker", "build", "--pull=false", "--file", str(BOOK / "Dockerfile"), "--tag", tag]
    for key, value in values.items():
        command += ["--build-arg", key + "=" + value]
    command.append(str(ROOT))
    subprocess.run(command, check=True)
    image_id = output(["docker", "image", "inspect", "--format={{.Id}}", tag])
    info = dict(
        image=tag,
        image_id=image_id,
        recipe_commit=recipe_commit,
        sources=pins,
        local_base=local_base,
        build_command=command,
        scope="Experimental actor-TP1 real scoring and native three-update phase execution; GPU acceptance pending; N5 EP4 experimental, GPU acceptance pending",
    )
    runtime = args.work / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    path = runtime / ("runtime-" + recipe_commit[:12] + ".lock.json")
    if path.exists():
        raise FileExistsError("retain prior build lock: " + str(path))
    path.write_text(json.dumps(info, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
