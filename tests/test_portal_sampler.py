"""Portal sampler tests (spec §5.5 / §7.1 / §13.3)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from gp_diffuser.diffusion.portal_sampler import (PortalSampler,
                                                  decode_portal_path,
                                                  project_unit_disk_torch)
from gp_diffuser.diffusion.schedule import NoiseSchedule
from gp_diffuser.models.portal_latent_dit import PortalLatentDiT


def regions_along_line(count: int = 4, spacing: float = 0.12, half: float = 0.10):
    regions = []
    for i in range(count):
        cy = -0.18 + i * spacing
        A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        b = np.array([half, half, cy + half, -cy + half])
        regions.append({"A": A, "b": b, "anchor": i / max(1, count - 1),
                        "index": i})
    return regions


@pytest.fixture
def portal_setup():
    from gp_diffuser.safety.portal_geometry import build_portal_set

    torch.manual_seed(0)
    regions = regions_along_line(4)
    portals = build_portal_set(regions)
    assert portals.valid, portals.failure_reason
    N = portals.num_portals
    model = PortalLatentDiT(hidden_dim=32, depth=2, num_heads=4, max_portals=8)
    schedule = NoiseSchedule(12, "squaredcos_cap_v2")
    sampler = PortalSampler(model, schedule, device="cpu",
                            cfg={"portal_sampling": {"steps": 12}})
    start_goal = torch.tensor([[[0.0, -0.28], [0.0, 0.28]]], dtype=torch.float32)
    return {"portals": portals, "model": model, "sampler": sampler,
            "regions": regions, "N": N, "start_goal": start_goal}


def _tensors(portals, N, batch=1):
    centers = torch.as_tensor(portals.centers, dtype=torch.float32)[None].repeat(batch, 1, 1)
    matrices = torch.as_tensor(portals.matrices, dtype=torch.float32)[None].repeat(batch, 1, 1, 1)
    features = torch.as_tensor(portals.features, dtype=torch.float32)[None].repeat(batch, 1, 1)
    return centers, matrices, features


def test_sampler_returns_latents_inside_the_unit_disk(portal_setup):
    setup = portal_setup
    centers, matrices, features = _tensors(setup["portals"], setup["N"])
    out = setup["sampler"].sample(centers, matrices, features,
                                  setup["start_goal"], seed=0)
    latents = out["latents"]
    assert latents.shape == (1, setup["N"], 2)
    assert float(torch.linalg.norm(latents, dim=-1).max()) < 1.0


def test_sampler_path_has_fixed_endpoints(portal_setup):
    setup = portal_setup
    centers, matrices, features = _tensors(setup["portals"], setup["N"])
    out = setup["sampler"].sample(centers, matrices, features,
                                  setup["start_goal"], seed=1)
    path = out["path"]
    assert path.shape == (1, setup["N"] + 2, 2)
    assert torch.allclose(path[0, 0], setup["start_goal"][0, 0])
    assert torch.allclose(path[0, -1], setup["start_goal"][0, 1])


def test_sampler_is_deterministic_for_a_fixed_seed(portal_setup):
    setup = portal_setup
    centers, matrices, features = _tensors(setup["portals"], setup["N"])
    a = setup["sampler"].sample(centers, matrices, features, setup["start_goal"], seed=3)
    b = setup["sampler"].sample(centers, matrices, features, setup["start_goal"], seed=3)
    assert torch.allclose(a["latents"], b["latents"])


def test_decoded_portals_certify_by_construction(portal_setup):
    """With the untrained model the Portals decode to the ellipse centres, which
    lie in every adjacent intersection -> the certificate must pass (§8)."""
    setup = portal_setup
    centers, matrices, features = _tensors(setup["portals"], setup["N"])
    out = setup["sampler"].sample(centers, matrices, features, setup["start_goal"],
                                  seed=0, regions=[setup["regions"]])
    certificate = out["certificates"][0]
    assert certificate["ok"], certificate
    assert certificate["worst_violation_scene"] <= 1e-6


def test_projection_keeps_small_latents_untouched():
    latents = torch.tensor([[[0.1, 0.0], [5.0, 0.0]]])
    projected = project_unit_disk_torch(latents, epsilon=1e-3)
    assert torch.allclose(projected[0, 0], latents[0, 0])
    assert float(torch.linalg.norm(projected[0, 1])) <= 1.0 - 1e-3 + 1e-6


def test_decode_uses_the_affine_map():
    centers = torch.tensor([[[0.0, 0.0]]])
    matrices = torch.tensor([[[[0.1, 0.0], [0.0, 0.2]]]])
    latents = torch.tensor([[[1.0, 1.0]]])
    start_goal = torch.tensor([[[0.0, -0.5], [0.0, 0.5]]])
    path = decode_portal_path(centers, matrices, latents, start_goal)
    assert torch.allclose(path[0, 1], torch.tensor([0.1, 0.2]))
