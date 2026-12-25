"""Tests for ablation-plan expansion and the forward-operator ablation config."""

from __future__ import annotations

from pathlib import Path

import pytest

from seisres.physics.forward import forward_setup_from_config, n_windows
from seisres.utils.ablation import expand_ablation
from seisres.utils.config import ConfigError, load_config


def test_forward_operator_ablation_grid(config_dir: Path) -> None:
    runs = expand_ablation(config_dir / "ablations" / "forward_operator.yaml")
    assert len(runs) == 10
    grid = {(r.params["physics.window_ms"], r.params["physics.blend"]) for r in runs}
    assert grid == {(w, b) for w in (40.0, 60.0, 80.0, 100.0, 200.0) for b in ("input", "output")}
    for r in runs:
        assert r.config["physics"]["window_ms"] == r.params["physics.window_ms"]
        assert r.config["physics"]["blend"] == r.params["physics.blend"]
        assert r.config["experiment"]["name"] == r.name
        assert r.config["physics"]["attenuation"]["tau_convention"] == "twt"
    assert len({r.name for r in runs}) == 10
    canonical = [r for r in runs if r.is_canonical]
    assert len(canonical) == 1
    assert canonical[0].params == {"physics.window_ms": 40.0, "physics.blend": "input"}


def test_ablation_runs_build_forward_setups(config_dir: Path) -> None:
    for r in expand_ablation(config_dir / "ablations" / "forward_operator.yaml"):
        setup = forward_setup_from_config(r.config, 512)
        W = round(r.params["physics.window_ms"] / r.config["data"]["dt_ms"])
        assert setup["window_len"] == W and setup["blend"] == r.params["physics.blend"]
        assert setup["wavelets"].shape[0] == n_windows(512, W, 0.5)


def test_canonical_matches_base_defaults(config_dir: Path) -> None:
    base = load_config(config_dir / "base.yaml")
    assert base["physics"]["window_ms"] == 40.0
    assert base["physics"]["blend"] == "input"
    assert base["physics"]["attenuation"]["tau_convention"] == "twt"


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "abl.yaml"
    p.write_text(body)
    return p


def test_unknown_parameter_key_rejected(tmp_path: Path, config_dir: Path) -> None:
    p = _write(tmp_path, f"ablation:\n  name: x\n  base_config: {config_dir / 'base.yaml'}\n"
                         "  parameters:\n    physics.window_length: [40.0]\n")
    with pytest.raises(ConfigError, match="Unknown config key"):
        expand_ablation(p)


def test_canonical_off_grid_rejected(tmp_path: Path, config_dir: Path) -> None:
    p = _write(tmp_path, f"ablation:\n  name: x\n  base_config: {config_dir / 'base.yaml'}\n"
                         "  parameters:\n    physics.window_ms: [40.0, 60.0]\n"
                         "  canonical:\n    physics.window_ms: 50.0\n")
    with pytest.raises(ConfigError, match="not on the ablation grid"):
        expand_ablation(p)


def test_invalid_values_fail_validation(tmp_path: Path, config_dir: Path) -> None:
    p = _write(tmp_path, f"ablation:\n  name: x\n  base_config: {config_dir / 'base.yaml'}\n"
                         "  parameters:\n    physics.blend: [input, mixed]\n")
    with pytest.raises(ConfigError, match="physics.blend"):
        expand_ablation(p)
