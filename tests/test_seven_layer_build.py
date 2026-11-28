# SPDX-License-Identifier: MIT
"""Base image selection for the seven-layer build; no image is built here."""

import importlib.util
import json
from pathlib import Path

import pytest

PINNED = "vensenmu/rl-kernel@sha256:" + "f" * 64


def load():
    path = Path(__file__).resolve().parents[1] / "scripts/seven_layer/build.py"
    spec = importlib.util.spec_from_file_location("seven_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(tmp_path, **changes):
    value = dict(
        status="CONTENT_EQUIVALENT_FLATTENED_BASE",
        source=dict(reference=PINNED),
        result=dict(image_id="sha256:local", tree_digest_rootfs_vs_image_identical=True),
    )
    for key, item in changes.items():
        section, field = key.split("__")
        value[section][field] = item
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(value))
    return path


PINS = dict(base_image=dict(reference=PINNED))


def test_default_is_the_pinned_reference():
    assert load().select_base(PINS, None, None, lambda image: pytest.fail("no inspect")) == (PINNED, None)


def test_local_base_is_recorded_with_its_provenance(tmp_path):
    base, local = load().select_base(PINS, "flat:tag", record(tmp_path), lambda image: "sha256:local")
    assert base == "flat:tag"
    assert (local["image_id"], local["derived_from"]) == ("sha256:local", PINNED)


@pytest.mark.parametrize(
    "changes, inspected, message",
    [
        (dict(source__reference="other@sha256:" + "0" * 64), "sha256:local", "different reference"),
        (dict(result__image_id="sha256:other"), "sha256:local", "differs from provenance"),
        (dict(result__tree_digest_rootfs_vs_image_identical=False), "sha256:local", "tree digest"),
    ],
)
def test_local_base_mismatch_fails(tmp_path, changes, inspected, message):
    with pytest.raises(ValueError, match=message):
        load().select_base(PINS, "flat:tag", record(tmp_path, **changes), lambda image: inspected)


def test_local_base_requires_provenance_and_vice_versa(tmp_path):
    build = load()
    with pytest.raises(ValueError, match="requires --base-provenance"):
        build.select_base(PINS, "flat:tag", None, lambda image: "sha256:local")
    with pytest.raises(ValueError, match="requires --base-image"):
        build.select_base(PINS, None, record(tmp_path), lambda image: "sha256:local")
