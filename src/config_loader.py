"""
Minimal YAML config loader for the simulation code base.

``src/*_constants.py`` modules import ``get_section(name)`` to read their
parameters from ``config/simulation_config.yaml``. The loader caches the parsed
document so repeated imports are cheap.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict


_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "simulation_config.yaml"
)


@lru_cache(maxsize=1)
def _load(path: str | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Simulation config not found at {cfg_path}")

    try:
        import yaml  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "PyYAML is required to load simulation_config.yaml. "
            "Install with: pip install pyyaml"
        ) from exc

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected top-level mapping in {cfg_path}, got {type(data).__name__}"
        )
    return data


def get_config(path: str | None = None) -> Dict[str, Any]:
    """Return the full parsed config document."""
    return _load(path)


def get_section(section: str, path: str | None = None) -> Dict[str, Any]:
    """Return ``config[section]`` as a dict, raising if missing."""
    data = _load(path)
    if section not in data:
        raise KeyError(
            f"Missing section '{section}' in simulation config; "
            f"available: {sorted(data.keys())}"
        )
    value = data[section]
    if not isinstance(value, dict):
        raise TypeError(
            f"Section '{section}' must be a mapping, got {type(value).__name__}"
        )
    return value
