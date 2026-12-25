"""Ablation plans: expand a YAML parameter grid into validated run configs.

An ablation file looks like::

    ablation:
      name: forward_operator
      base_config: ../base.yaml        # relative to the ablation file
      mode: grid                       # Cartesian product of parameter lists
      parameters:
        physics.window_ms: [40.0, 60.0]
        physics.blend: [input, output]
      canonical:                       # reference point; must lie on the grid
        physics.window_ms: 40.0
        physics.blend: input

Every parameter key must already exist in the base config (the same strict
rule as command-line overrides), so a typo cannot silently create a new key.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from seisres.utils.config import ConfigError, load_config


@dataclass(frozen=True)
class AblationRun:
    """One point of an ablation grid."""

    name: str
    params: dict[str, Any]
    overrides: list[str]
    config: dict[str, Any] = field(repr=False)
    is_canonical: bool = False


def _format_value(v: Any) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def _yaml_scalar(v: Any) -> str:
    """Serialize a value for a ``key=value`` override so YAML parses it back unchanged."""
    return yaml.safe_dump(v, default_flow_style=True).strip().removesuffix("...").strip()


def load_ablation_spec(path: str | Path) -> dict[str, Any]:
    """Read and structurally validate an ablation spec."""
    path = Path(path)
    with path.open() as f:
        raw = yaml.safe_load(f) or {}
    spec = raw.get("ablation")
    if not isinstance(spec, dict):
        raise ConfigError(f"{path}: top-level 'ablation' mapping missing")
    for key in ("name", "base_config", "parameters"):
        if key not in spec:
            raise ConfigError(f"{path}: ablation.{key} is required")
    if spec.get("mode", "grid") != "grid":
        raise ConfigError(f"{path}: only mode 'grid' is supported, got {spec['mode']!r}")
    params = spec["parameters"]
    if not isinstance(params, dict) or not params:
        raise ConfigError(f"{path}: ablation.parameters must be a non-empty mapping")
    for k, vals in params.items():
        if not isinstance(vals, list) or not vals:
            raise ConfigError(f"{path}: ablation.parameters.{k} must be a non-empty list")
        if len({_yaml_scalar(v) for v in vals}) != len(vals):
            raise ConfigError(f"{path}: duplicate values in ablation.parameters.{k}")
    canonical = spec.get("canonical") or {}
    for k, v in canonical.items():
        if k not in params or v not in params[k]:
            raise ConfigError(f"{path}: canonical {k}={v!r} is not on the ablation grid")
    spec["_base_path"] = (path.parent / spec["base_config"]).resolve()
    return spec


def expand_ablation(path: str | Path, extra_overrides: list[str] | None = None) -> list[AblationRun]:
    """Expand an ablation spec into fully loaded and validated run configs."""
    spec = load_ablation_spec(path)
    keys = list(spec["parameters"])
    canonical = spec.get("canonical") or {}
    runs: list[AblationRun] = []
    for values in itertools.product(*(spec["parameters"][k] for k in keys)):
        params = dict(zip(keys, values))
        suffix = "__".join(f"{k.split('.')[-1]}-{_format_value(v)}" for k, v in params.items())
        name = f"{spec['name']}__{suffix}"
        overrides = [f"{k}={_yaml_scalar(v)}" for k, v in params.items()]
        overrides += list(extra_overrides or []) + [f"experiment.name={name}"]
        cfg = load_config(spec["_base_path"], overrides=overrides)
        is_canonical = bool(canonical) and all(params.get(k) == v for k, v in canonical.items())
        runs.append(AblationRun(name, params, overrides, cfg, is_canonical))
    return runs
