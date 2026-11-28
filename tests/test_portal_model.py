"""Portal latent DiT tests (spec §5.3 / §5.4 / §13.3)."""
from __future__ import annotations

import pytest
import torch

from gp_diffuser.models.portal_latent_dit import (PORTAL_ARCHITECTURE_VERSION,
                                                  PortalLatentDiT)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return PortalLatentDiT(hidden_dim=32, depth=2, num_heads=4, mlp_ratio=2.0)


def inputs(model, N: int = 5, B: int = 2, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    u_t = torch.randn(B, N, 2, generator=g)
    features = torch.randn(B, N, 6, generator=g)
    start_goal = torch.randn(B, 2, 2, generator=g)
    heading = torch.randn(B, 2, 2, generator=g)
    heading_valid = torch.ones(B, 2, dtype=torch.bool)
    t = torch.randint(0, 12, (B,), generator=g)
    return u_t, t, features, start_goal, heading, heading_valid


def test_forward_shapes_for_any_portal_count(model):
    for N in (2, 5, 17):
        u_t, t, features, start_goal, heading, heading_valid = inputs(model, N=N)
        out = model(u_t=u_t, t=t, ellipse_feature=features,
                    start_goal=start_goal, heading=heading,
                    heading_valid=heading_valid)
        assert out.shape == (2, N, 2)


def test_zero_init_predicts_the_portal_centres(model):
    N = 4
    u_t, t, features, start_goal, heading, heading_valid = inputs(model, N=N)
    out = model(u_t=u_t, t=t, ellipse_feature=features, start_goal=start_goal,
                heading=heading, heading_valid=heading_valid)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


def test_condition_has_n_plus_two_tokens(model):
    N = 6
    _u, _t, features, start_goal, heading, heading_valid = inputs(model, N=N)
    condition = model.build_condition(features, start_goal, heading, heading_valid)
    assert condition.shape == (2, N + 2, model.hidden_dim)
    kv = model.build_condition_kv(condition)
    assert len(kv) == model.depth
    out = model(u_t=_u, t=_t, condition=condition, condition_kv=kv)
    assert out.shape == (2, N, 2)


def test_condition_mismatch_is_rejected(model):
    u_t, t, features, start_goal, heading, heading_valid = inputs(model, N=4)
    condition = model.build_condition(features[:, :2], start_goal, heading,
                                      heading_valid)      # N=2 -> 4 tokens
    with pytest.raises(ValueError):
        model(u_t=u_t, t=t, condition=condition)


def test_heading_is_optional(model):
    N = 3
    u_t, t, features, start_goal, _h, _v = inputs(model, N=N)
    out = model(u_t=u_t, t=t, ellipse_feature=features, start_goal=start_goal)
    assert out.shape == (2, N, 2)


def test_gradients_reach_every_parameter(model):
    N = 5
    u_t, t, features, start_goal, heading, heading_valid = inputs(model, N=N)
    out = model(u_t=u_t, t=t, ellipse_feature=features, start_goal=start_goal,
                heading=heading, heading_valid=heading_valid)
    out.pow(2).sum().backward()
    missing = [name for name, p in model.named_parameters()
               if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing


def test_model_has_no_map_input(model):
    """Branch B must never consume Occupancy / SDF / map features (spec §5.3)."""
    import inspect
    signature = inspect.signature(model.forward)
    assert not {"occupancy", "sdf", "map_context", "map_memory"} & set(signature.parameters)


def test_config_dict_records_the_independent_state(model):
    cfg = model.config_dict()
    assert cfg["architecture_version"] == PORTAL_ARCHITECTURE_VERSION
    assert cfg["state"] == "portal_latent"
    assert cfg["prediction_type"] == "x0"
    assert cfg["map_features"] is False
    assert cfg["parameters"] > 0


def test_max_portals_is_enforced():
    torch.manual_seed(0)
    small = PortalLatentDiT(hidden_dim=16, depth=1, num_heads=2, max_portals=4)
    u_t, t, features, start_goal, _h, _v = inputs(small, N=5)
    with pytest.raises(ValueError):
        small(u_t=u_t, t=t, ellipse_feature=features, start_goal=start_goal)
