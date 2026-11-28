"""Branch A guidance: extract the clean ``x0`` prediction of a MAP-ONLY run.

Two-stage design spec §3.  Branch A is the existing map-conditioned DiT **without
any safety features**; its diffusion state, codec, DiT body, noise schedule and
DDIM implementation are reused verbatim.  The only thing this module adds is the
ability to stop the reverse process at a configured intermediate timestep and read
the model's clean prediction

    P_guide = Decode( x0_hat^(t_g) )

which is then handed to the Portal geometry chain.  Nothing here builds a path
any other way: there is no A*, no second generator and no post-hoc correction.

Two things the spec is explicit about and this module enforces:

* ``t_g`` is a **config item**, never a hard-coded step, and the *executed* reverse
  steps are not the training timesteps (``sampling.steps`` vs
  ``diffusion.train_diffusion_steps``);
* the returned ``x_t`` state is **never** handed to branch B (spec §3.3) - only
  the decoded physical curve is returned for the geometry stage.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import torch

from .sampler_conditional_dit import ddim_step, pick_times

__all__ = ["resolve_guide_timestep", "guide_reverse_steps", "extract_guide_trajectory"]


def resolve_guide_timestep(num_timesteps: int, timestep: Optional[int] = None,
                           fraction: Optional[float] = None) -> int:
    """Absolute forward timestep ``t_g`` at which the guide is read.

    ``timestep`` wins over ``fraction``; both are clamped to the noise table.  A
    fraction of ``0.0`` is the noisiest step, ``1.0`` the cleanest.
    """
    if timestep is not None:
        return int(max(0, min(int(timestep), int(num_timesteps) - 1)))
    if fraction is None:
        fraction = 0.5
    frac = float(max(0.0, min(1.0, fraction)))
    return int(round(frac * (int(num_timesteps) - 1)))


def guide_reverse_steps(num_timesteps: int, steps: Optional[int],
                        timestep: int) -> Dict:
    """The executed reverse chain and where ``t_g`` falls inside it.

    Returns ``{"times", "reverse", "stop_index", "t_g"}`` where ``reverse`` is the
    descending list of executed timesteps and ``stop_index`` the position whose
    forward pass yields the guide (the first executed step at or below ``t_g``).
    """
    times = pick_times(int(num_timesteps), steps) or list(range(int(num_timesteps)))
    reverse = list(reversed(times))
    t_g = int(timestep)
    stop_index = len(reverse) - 1
    for i, t_cur in enumerate(reverse):
        if int(t_cur) <= t_g:
            stop_index = i
            break
    return {"times": times, "reverse": reverse, "stop_index": int(stop_index),
            "t_g": t_g}


@torch.no_grad()
def extract_guide_trajectory(model, codec, schedule, map_encoder,
                             map_condition_encoder, boundary,
                             occupancy: torch.Tensor, sdf: torch.Tensor,
                             start_goal: torch.Tensor,
                             heading: Optional[torch.Tensor] = None,
                             heading_valid: Optional[torch.Tensor] = None,
                             steps: Optional[int] = None,
                             timestep: Optional[int] = None,
                             fraction: Optional[float] = None,
                             seed: Optional[int] = None,
                             device: str = "cpu") -> Dict:
    """Run branch A (map-only) to ``t_g`` and return the clean guide trajectory.

    Returns ``{"controls", "curve_scene", "x_t", "t_g", "stop_index",
    "reverse_steps", "timing_s"}``.  ``controls`` are the endpoint-corrected
    control polygon of the clean prediction and ``curve_scene`` its decoded
    ``[B, curve_points, 2]`` curve in the normalised scene frame.
    """
    if seed is not None:
        torch.manual_seed(int(seed))
    t_all = time.perf_counter()
    occupancy = occupancy.to(device)
    sdf = sdf.to(device)
    start_goal = start_goal.to(device)
    if heading is not None:
        heading = heading.to(device)
    if heading_valid is not None:
        heading_valid = heading_valid.to(device)

    B = int(start_goal.shape[0])
    C = int(model.num_controls)
    plan = guide_reverse_steps(int(schedule.num_timesteps), steps,
                               resolve_guide_timestep(int(schedule.num_timesteps),
                                                      timestep, fraction))
    reverse = plan["reverse"]
    t_g = plan["t_g"]

    features = map_encoder.encode(occupancy, sdf)
    map_memory = map_condition_encoder(features["occ_bottleneck"],
                                       features["sdf_bottleneck"])
    map_context = model.build_map_context(map_memory, start_goal, heading,
                                         heading_valid)
    map_kv = model.build_map_kv(map_context)

    q = torch.randn(B, C, 2, device=device, dtype=torch.float32)
    q = boundary(q, start_goal, heading, heading_valid)
    sqrt_ab = schedule.sqrt_alphas_cumprod.to(device).float()
    sqrt_1ma = schedule.sqrt_one_minus_alphas_cumprod.to(device).float()

    controls = None
    x_t = None
    executed = 0
    for i, t_cur in enumerate(reverse):
        t_prev = reverse[i + 1] if i + 1 < len(reverse) else -1
        t_tensor = torch.full((B,), int(t_cur), device=device, dtype=torch.long)
        pred = model(q_t=q, t=t_tensor, map_context=map_context, map_kv=map_kv)
        pred = boundary(pred, start_goal, heading, heading_valid)
        executed += 1
        if i >= int(plan["stop_index"]):
            # the guide is the FIRST executed step at or below t_g: stopping here
            # keeps the cost proportional to how early the caller asks for it
            controls = pred
            x_t = q
            break
        q = ddim_step(q, pred, sqrt_ab, sqrt_1ma, int(t_cur), int(t_prev))
        x_t = q

    curve_scene = codec.decode_controls(controls)
    return {"controls": controls, "curve_scene": curve_scene, "x_t": x_t,
            "t_g": int(t_g), "stop_index": int(plan["stop_index"]),
            "reverse_steps": int(len(reverse)), "executed_steps": int(executed),
            "timing_s": time.perf_counter() - t_all}
