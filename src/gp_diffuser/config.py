"""Config loading and path resolution.

One YAML file (``configs/base.yaml``) carries every tunable; helpers here give
dotted access and a stable set of defaults so a partial config still runs.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "base.yaml")


def project_path(*parts: str) -> str:
    """Resolve ``parts`` against the project root."""
    return os.path.join(PROJECT_ROOT, *parts)


def load_config(path: str | None = None) -> Dict[str, Any]:
    """Load a YAML config and fill in the defaults from ``configs/base.yaml``.

    An optional top-level ``extends: <path>`` (a string or a list) is applied
    BEFORE the file's own keys, so a new experiment config can layer on top of an
    existing one (e.g. the Portal config on the k4p branch-A config) without
    copying it.  Existing configs have no ``extends`` key and are unchanged.
    """
    base: Dict[str, Any] = {}
    if os.path.exists(DEFAULT_CONFIG):
        with open(DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
            base = yaml.safe_load(fh) or {}
    if path is None:
        return base
    with open(path, "r", encoding="utf-8") as fh:
        override = yaml.safe_load(fh) or {}
    parents = override.pop("extends", None)
    if parents:
        if isinstance(parents, str):
            parents = [parents]
        merged = copy.deepcopy(base)
        for parent in parents:
            resolved = parent if os.path.isabs(str(parent)) else project_path(str(parent))
            with open(resolved, "r", encoding="utf-8") as fh:
                merged = deep_update(merged, yaml.safe_load(fh) or {})
        return deep_update(merged, override)
    return deep_update(copy.deepcopy(base), override)


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def cfg_get(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """``cfg_get(cfg, "diffusion.hidden_dim", 384)``."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def resolve_checkpoint(cfg: Dict[str, Any]) -> str:
    """Absolute path of the PathSafe-EllipseNet weights.

    ``map_encoder.checkpoint`` wins when it is set: a path that does not exist is an
    error, never a silent fallback (a typo would otherwise swap the weights without
    a word).  Empty -> the ``pathsafe-ellipse`` package's own weights
    (``ellipsenet.assets.default_checkpoint``, which honours ``ELLIPSENET_CHECKPOINT``
    and ``ELLIPSENET_ASSETS``).
    """
    rel = str(cfg_get(cfg, "map_encoder.checkpoint", "") or "").strip()
    if rel:
        candidates = [rel, project_path(rel)]
        for candidate in candidates:
            if os.path.exists(candidate):
                return os.path.abspath(candidate)
        raise FileNotFoundError(
            "PathSafe-EllipseNet checkpoint '%s' (config: map_encoder.checkpoint) does "
            "not exist; clear that key to use the installed pathsafe-ellipse weights"
            % rel)
    try:
        from ellipsenet.assets import default_checkpoint
    except ImportError as exc:  # pragma: no cover - install error, not a code path
        raise ImportError(
            "map_encoder.checkpoint is empty and the pathsafe-ellipse package is not "
            "installed: pip install ./references/pathsafe_ellipse-3.0.0") from exc
    path = str(default_checkpoint())
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "pathsafe-ellipse is installed but ships no weights at %s; set "
            "ELLIPSENET_CHECKPOINT or map_encoder.checkpoint" % path)
    return os.path.abspath(path)
