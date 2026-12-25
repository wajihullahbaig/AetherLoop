"""YAML configuration loading, inheritance merging, CLI overrides, and snapshotting."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating either input.

    Nested mappings are merged key-by-key; all other values in ``override``
    replace values in ``base``.
    """
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and verify its top-level structure is a mapping.

    Args:
        path: Path to the ``.yaml`` or ``.yml`` file.

    Returns:
        Parsed configuration dictionary.
    """
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected top-level YAML mapping in {yaml_path}, got {type(data).__name__}."
        )
    return data


def apply_overrides(
    config: Mapping[str, Any],
    overrides: Sequence[str],
) -> dict[str, Any]:
    """Apply dot-separated ``key.subkey=value`` overrides to a config dictionary.

    Values are parsed with ``yaml.safe_load`` so integers, floats, booleans,
    lists, and ``null`` are typed automatically.

    Args:
        config: Base configuration mapping.
        overrides: Sequence of ``"path.to.key=value"`` strings.

    Returns:
        New configuration dictionary with overrides applied.
    """
    updated: dict[str, Any] = copy.deepcopy(dict(config))
    for item in overrides:
        if "=" not in item:
            raise ValueError(
                f"Invalid override '{item}'. Expected format 'section.key=value'."
            )
        key_path, raw_value = item.split("=", maxsplit=1)
        keys = [part.strip() for part in key_path.split(".") if part.strip()]
        if not keys:
            raise ValueError(f"Empty key path in override '{item}'.")

        parsed_value = yaml.safe_load(raw_value)
        cursor: dict[str, Any] = updated
        for key in keys[:-1]:
            next_node = cursor.get(key)
            if not isinstance(next_node, dict):
                next_node = {}
                cursor[key] = next_node
            cursor = next_node
        cursor[keys[-1]] = parsed_value
    return updated


def load_config(
    config_path: str | Path,
    base_config_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load a YAML config with optional base inheritance and CLI overrides.

    Base inheritance can be specified either explicitly via ``base_config_path``
    or declaratively via a ``_base_`` key inside the YAML file (resolved
    relative to ``config_path.parent``).

    Args:
        config_path: Path to the target experiment YAML file.
        base_config_path: Optional explicit base YAML file to inherit from.
        overrides: Optional sequence of ``"a.b=value"`` override strings.

    Returns:
        Fully resolved configuration dictionary.
    """
    target_path = Path(config_path)
    target_cfg = load_yaml(target_path)

    resolved: dict[str, Any] = {}
    if base_config_path is not None:
        resolved = load_config(base_config_path)

    declared_base = target_cfg.pop("_base_", None)
    if declared_base is not None:
        declared_path = Path(declared_base)
        if not declared_path.is_absolute():
            declared_path = target_path.parent / declared_path
        resolved = deep_merge(resolved, load_config(declared_path))

    resolved = deep_merge(resolved, target_cfg)

    if overrides:
        resolved = apply_overrides(resolved, overrides)
    return resolved


def save_config(config: Mapping[str, Any], destination: str | Path) -> Path:
    """Persist a resolved configuration dictionary as a YAML snapshot.

    Args:
        config: Resolved configuration mapping to serialize.
        destination: Output file path (parent directories are created if needed).

    Returns:
        Path to the saved YAML snapshot.
    """
    dest_path = Path(destination)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=False, default_flow_style=False)
    return dest_path
