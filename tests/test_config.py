"""Tests for configuration composition, overrides and validation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from seisres.utils.config import (
    ConfigError,
    deep_merge,
    get_by_path,
    load_config,
    save_config,
)

ALL_CONFIGS = ["base", "synthetic", "f3", "volve", "stage_a", "stage_b", "stage_c"]

# Strings that YAML 1.1 failed to parse as numbers (e.g. `1e-5`)
_NUMERIC_LOOKING = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _walk(node: Any, prefix: str = ""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{prefix}[{i}]")
    else:
        yield prefix, node


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_all_configs_load_and_validate(config_dir: Path, name: str) -> None:
    cfg = load_config(config_dir / f"{name}.yaml")
    assert "defaults" not in cfg
    assert cfg["experiment"]["seed"] == 42


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_no_numbers_parsed_as_strings(config_dir: Path, name: str) -> None:
    cfg = load_config(config_dir / f"{name}.yaml")
    bad = [k for k, v in _walk(cfg) if isinstance(v, str) and _NUMERIC_LOOKING.match(v)]
    assert not bad, f"Numeric-looking strings (write floats as 1.0e-5 / 3.0e+6): {bad}"


def test_inheritance_and_stage_values(config_dir: Path) -> None:
    a = load_config(config_dir / "stage_a.yaml")
    b = load_config(config_dir / "stage_b.yaml")
    c = load_config(config_dir / "stage_c.yaml")
    assert (a["experiment"]["stage"], b["experiment"]["stage"], c["experiment"]["stage"]) == ("A", "B", "C")
    assert a["data"]["dataset"] == "synthetic" and "synthetic" in a
    assert b["data"]["dataset"] == "f3" and "field" in b
    # Values from base survive when not overridden
    assert b["physics"]["window_ms"] == 40.0
    assert b["physics"]["blend"] == "input"
    assert b["physics"]["attenuation"]["tau_convention"] == "twt"
    assert b["physics"]["overlap"] == 0.5
    assert b["physics"]["attenuation"]["q"] == 100.0
    assert b["train"]["lr"] == pytest.approx(1.0e-5)
    assert isinstance(b["train"]["lr"], float)
    # Stage C uses well loss; Stage A does not
    assert c["loss"]["well"] > 0 and a["loss"]["well"] == 0


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1, "c": [1, 2]}}
    upd = {"a": {"c": [3]}}
    out = deep_merge(base, upd)
    assert out == {"a": {"b": 1, "c": [3]}}
    assert base == {"a": {"b": 1, "c": [1, 2]}}


def test_overrides(config_dir: Path) -> None:
    cfg = load_config(
        config_dir / "base.yaml",
        overrides=["train.lr=3.0e-4", "physics.attenuation.q=80", "+experiment.tag=dbg"],
    )
    assert cfg["train"]["lr"] == pytest.approx(3.0e-4)
    assert get_by_path(cfg, "physics.attenuation.q") == 80
    assert cfg["experiment"]["tag"] == "dbg"


def test_unknown_override_key_fails(config_dir: Path) -> None:
    with pytest.raises(ConfigError, match="Unknown config key"):
        load_config(config_dir / "base.yaml", overrides=["train.learning_rate=1.0"])


def test_malformed_override_fails(config_dir: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(config_dir / "base.yaml", overrides=["train.lr"])


@pytest.mark.parametrize(
    "override, match",
    [
        ("physics.overlap=1.0", "overlap"),
        ("physics.overlap=0.0", "overlap"),
        ("physics.blend=mixed", "physics.blend"),
        ("physics.attenuation.tau_convention=owt", "two-way time"),
        ("physics.window_ms=0", "window_ms"),
        ("physics.attenuation.q=-5", "q must be positive"),
        ("loss.sparsity=-0.1", "non-negative"),
        ("loss.supervised_mix=1.5", "batch fraction"),
        ("experiment.stage=D", "stage"),
        ("experiment.seed=1.5", "seed"),
    ],
)
def test_validation_rejects_bad_values(config_dir: Path, override: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        load_config(config_dir / "base.yaml", overrides=[override])


def test_blind_and_train_wells_must_be_disjoint(config_dir: Path) -> None:
    with pytest.raises(ConfigError, match="both training and blind"):
        load_config(
            config_dir / "f3.yaml",
            overrides=["blind_well.train_wells=[W1, W2]", "blind_well.blind_wells=[W2]"],
        )


def test_circular_defaults_detected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("defaults: [b.yaml]\nx: 1\n")
    (tmp_path / "b.yaml").write_text("defaults: [a.yaml]\ny: 2\n")
    with pytest.raises(ConfigError, match="Circular"):
        load_config(tmp_path / "a.yaml", validate=False)


def test_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_save_load_roundtrip(config_dir: Path, tmp_path: Path) -> None:
    cfg = load_config(config_dir / "stage_b.yaml")
    out = save_config(cfg, tmp_path / "resolved.yaml")
    assert yaml.safe_load(out.read_text()) == cfg
    assert load_config(out) == cfg
