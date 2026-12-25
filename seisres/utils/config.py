"""YAML configuration loading, composition, overrides and validation.

Composition rules
-----------------
* A config file may contain ``defaults: [other.yaml, ...]``. Those files are
  resolved relative to the including file, loaded recursively and merged in
  order *before* the file's own keys.
* Merging is a recursive dict merge; non-dict values (including lists) are
  replaced, never concatenated.
* Command-line overrides use dotted keys (``train.lr=1.0e-5``). An override
  must target an existing key, so typos fail loudly. Prefix with ``+`` to add a
  new key deliberately (``+experiment.tag=test``).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

DEFAULTS_KEY = "defaults"

REQUIRED_SECTIONS = (
    "experiment",
    "paths",
    "data",
    "wavelet",
    "physics",
    "target_wavelet",
    "model",
    "loss",
    "train",
    "inference",
    "evaluation",
)


class ConfigError(ValueError):
    """Raised for invalid configuration files, overrides or values."""


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``update`` recursively merged into ``base``."""
    out = copy.deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_file(path: Path, _stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in _stack:
        chain = " -> ".join(p.name for p in (*_stack, path))
        raise ConfigError(f"Circular config defaults: {chain}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    with path.open() as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Top level of {path} must be a mapping")

    defaults = raw.pop(DEFAULTS_KEY, []) or []
    if isinstance(defaults, str):
        defaults = [defaults]

    merged: dict[str, Any] = {}
    for parent in defaults:
        merged = deep_merge(merged, _load_file(path.parent / parent, (*_stack, path)))
    return deep_merge(merged, raw)


def parse_override(override: str) -> tuple[str, Any, bool]:
    """Parse ``[+]a.b.c=value`` into (dotted key, YAML-parsed value, is_new)."""
    if "=" not in override:
        raise ConfigError(f"Override must look like key.path=value, got: {override!r}")
    key, raw_value = override.split("=", 1)
    key = key.strip()
    is_new = key.startswith("+")
    key = key.lstrip("+")
    if not key:
        raise ConfigError(f"Empty key in override: {override!r}")
    return key, yaml.safe_load(raw_value), is_new


def get_by_path(cfg: Mapping[str, Any], dotted: str) -> Any:
    """Return ``cfg[a][b][c]`` for ``dotted == "a.b.c"`` (KeyError if absent)."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any, allow_new: bool = False) -> None:
    """Set ``cfg[a][b][c] = value``. Missing keys raise unless ``allow_new``."""
    parts = dotted.split(".")
    node = cfg
    for i, part in enumerate(parts[:-1]):
        if part not in node:
            if not allow_new:
                raise ConfigError(f"Unknown config key: {'.'.join(parts[: i + 1])}")
            node[part] = {}
        node = node[part]
        if not isinstance(node, dict):
            raise ConfigError(f"Cannot set {dotted}: {'.'.join(parts[: i + 1])} is not a mapping")
    if parts[-1] not in node and not allow_new:
        raise ConfigError(f"Unknown config key: {dotted} (use +{dotted}=... to add a new key)")
    node[parts[-1]] = value


def load_config(
    *paths: str | Path,
    overrides: Iterable[str] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Load, compose and optionally validate one or more config files.

    Files are merged left to right, then ``overrides`` are applied.
    """
    if not paths:
        raise ConfigError("At least one config path is required")
    cfg: dict[str, Any] = {}
    for p in paths:
        cfg = deep_merge(cfg, _load_file(Path(p)))
    for ov in overrides or ():
        key, value, is_new = parse_override(ov)
        set_by_path(cfg, key, value, allow_new=is_new)
    if validate:
        validate_config(cfg)
    return cfg


def save_config(cfg: Mapping[str, Any], path: str | Path) -> Path:
    """Write a fully resolved config to YAML (key order preserved)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False, default_flow_style=False)
    return path


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Basic structural and scientific sanity checks.

    This deliberately checks only invariants that are unambiguous at the
    repository-setup stage; module-specific validation lives with each module.
    """
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"Missing required config sections: {missing}")

    seed = cfg["experiment"].get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigError(f"experiment.seed must be an integer, got {seed!r}")

    stage = cfg["experiment"].get("stage")
    if stage not in (None, "A", "B", "C"):
        raise ConfigError(f"experiment.stage must be A, B, C or null, got {stage!r}")

    overlap = cfg["physics"].get("overlap")
    if not isinstance(overlap, (int, float)) or not 0.0 < overlap < 1.0:
        raise ConfigError(f"physics.overlap must be in (0, 1) for Hann blending, got {overlap!r}")

    window_ms = cfg["physics"].get("window_ms")
    if not isinstance(window_ms, (int, float)) or window_ms <= 0:
        raise ConfigError(f"physics.window_ms must be positive, got {window_ms!r}")

    blend = cfg["physics"].get("blend", "input")
    if blend not in ("input", "output"):
        raise ConfigError(f"physics.blend must be 'input' (canonical) or 'output' (ablation), got {blend!r}")

    tau_conv = cfg["physics"].get("attenuation", {}).get("tau_convention", "twt")
    if tau_conv != "twt":
        raise ConfigError(f"physics.attenuation.tau_convention must be 'twt' (two-way time), got {tau_conv!r}")

    q = cfg["physics"].get("attenuation", {}).get("q")
    if q is not None and (not isinstance(q, (int, float)) or q <= 0):
        raise ConfigError(f"physics.attenuation.q must be positive, got {q!r}")

    dt = cfg["data"].get("dt_ms")
    if not isinstance(dt, (int, float)) or dt <= 0:
        raise ConfigError(f"data.dt_ms must be positive, got {dt!r}")

    for name, weight in cfg["loss"].items():
        if name in ("data", "sparsity", "structural", "well", "supervised", "supervised_mix"):
            if not isinstance(weight, (int, float)) or weight < 0:
                raise ConfigError(f"loss.{name} must be a non-negative number, got {weight!r}")
    if not 0.0 <= cfg["loss"].get("supervised_mix", 0.0) <= 1.0:
        raise ConfigError("loss.supervised_mix is a batch fraction and must lie in [0, 1]")

    # Data-leakage guard: a blind well can never also be a training well.
    bw = cfg.get("blind_well", {})
    overlap_wells = set(bw.get("train_wells") or []) & set(bw.get("blind_wells") or [])
    if overlap_wells:
        raise ConfigError(f"Wells listed as both training and blind: {sorted(overlap_wells)}")
