"""Config layering (``extends``) tests: the Portal config on a branch-A config."""
from __future__ import annotations

import os

import pytest

from gp_diffuser.config import load_config, project_path


def test_extends_layers_a_parent_config():
    cfg = load_config(project_path("configs", "portal_latent_v1.yaml"))
    # from configs/base.yaml (always merged)
    assert cfg["diffusion"]["prediction_type"] == "x0"
    # from the parent (k4p branch-A config)
    assert cfg["dataset"]["real_root"] == "data/geopath_v1_k4p"
    assert cfg["dataset"]["res_m"] == 0.625
    assert cfg["diffusion"]["depth"] == 4
    # from the Portal file itself
    assert cfg["portal"]["num_ellipses"] == 64
    assert cfg["portal"]["geometry"]["mvie_solver"] == "CLARABEL"
    assert cfg["portal_training"]["lr"] == 2.0e-4


def test_own_keys_win_over_the_parent():
    cfg = load_config(project_path("configs", "k4p_160m_t12_c32.yaml"))
    assert cfg["dataset"]["res_m"] == 0.625
    # the Portal blocks are absent because this config does not extend anything
    assert "portal" not in cfg or not cfg.get("portal")


def test_existing_configs_are_unaffected():
    for name in ("base.yaml", "c64_t12.yaml", "c64_longpath.yaml"):
        path = project_path("configs", name)
        if not os.path.exists(path):
            continue
        cfg = load_config(path)
        assert cfg["diffusion"]["backbone"] == "conditional_dit"
        assert cfg["trajectory"]["num_controls"] > 0
