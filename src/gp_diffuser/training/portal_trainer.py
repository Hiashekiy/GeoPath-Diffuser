"""Branch B trainer (two-stage design Stage C, spec §7 / §9).

Independent of branch A: own model, own noise state, own schedule instance, own
optimizer, own checkpoint.  Branch A is frozen long before this runs and is never
imported here.

    U_0 GT -> U_t = sqrt(ab_t) U_0 + sqrt(1-ab_t) eps
    pred  = PortalLatentDiT(U_t, t, portal ellipses, S, G, heading)      (x0)
    L_B   = L_x0 + lp L_phys + lt L_turn + lk L_curv

The physical term decodes with the affine map only (no disk projection) so the
gradient of the position error is not cut; the projection is applied at sampling
time, where the hard guarantee lives (spec §5.5 / §7.2).
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from .portal_losses import (DEFAULT_PORTAL_LOSS_WEIGHTS, portal_curvature_loss,
                            portal_physical_loss, portal_total_loss,
                            portal_turn_loss, portal_x0_loss)

__all__ = ["PortalTrainer"]


class PortalTrainer:
    """Trainer for the Portal latent diffusion model (branch B)."""

    def __init__(self, cfg: dict, model, schedule, device: str = "cpu",
                 scene_scale: float = 32.0):
        self.cfg = dict(cfg or {})
        self.model = model.to(device)
        self.schedule = schedule.to(device)
        self.device = device
        self.scene_scale = float(scene_scale)
        train_cfg = dict(self.cfg.get("portal_training") or {})
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=float(train_cfg.get("lr", 2e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        weights = dict(DEFAULT_PORTAL_LOSS_WEIGHTS)
        weights.update({k: float(v) for k, v in
                        (self.cfg.get("portal_loss_weights") or {}).items()
                        if k in weights})
        self.weights = weights
        self.history: List[Dict] = []
        self.skipped_steps = 0
        self.reconstruction: Optional[Dict] = None

    # ------------------------------------------------------------------ helpers
    def trainable_parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def _batch(self, batch: List[Dict], key: str) -> torch.Tensor:
        return torch.stack([item[key] for item in batch]).to(self.device)

    def _decode(self, predicted_latents: torch.Tensor, centers: torch.Tensor,
                matrices: torch.Tensor, start_goal: torch.Tensor) -> torch.Tensor:
        """Affine decode WITHOUT projection -> polyline ``[B,N+2,2]``."""
        points = centers + torch.einsum("bnij,bnj->bni", matrices,
                                        predicted_latents)
        return torch.cat([start_goal[:, 0:1], points, start_goal[:, 1:2]], dim=1)

    # ---------------------------------------------------------------- objective
    def _compute(self, batch: List[Dict]):
        latents = self._batch(batch, "latents_gt")
        centers = self._batch(batch, "centers")
        matrices = self._batch(batch, "matrices")
        features = self._batch(batch, "features")
        start_goal = self._batch(batch, "start_goal")
        heading = self._batch(batch, "heading")
        heading_valid = self._batch(batch, "heading_valid")
        gt_points = self._batch(batch, "gt_points")
        gt_spacing = self._batch(batch, "gt_spacing")
        B = latents.shape[0]

        T = int(self.schedule.num_timesteps)
        t = torch.randint(0, T, (B,), device=self.device)
        eps = torch.randn_like(latents)
        u_t = self.schedule.q_sample(latents, t, eps).to(latents.dtype)

        condition = self.model.build_condition(features, start_goal, heading,
                                               heading_valid)
        predicted = self.model(u_t=u_t, t=t, condition=condition)

        loss_x0 = portal_x0_loss(predicted, latents)
        predicted_points = centers + torch.einsum("bnij,bnj->bni", matrices,
                                                 predicted)
        loss_phys = portal_physical_loss(predicted_points, gt_points,
                                         scene_scale=self.scene_scale)
        path = torch.cat([start_goal[:, 0:1], predicted_points,
                          start_goal[:, 1:2]], dim=1)
        loss_turn = portal_turn_loss(path)
        loss_curv = portal_curvature_loss(path, reference_spacing=gt_spacing)
        loss = portal_total_loss(loss_x0, loss_phys, loss_turn, loss_curv,
                                 self.weights)
        stats = {
            "loss": float(loss.item()),
            "loss_x0": float(loss_x0.mean().item()),
            "loss_phys": float(loss_phys.mean().item()),
            "loss_turn": float(loss_turn.mean().item()),
            "loss_curv": float(loss_curv.mean().item()),
            "physical_error_scene": float(
                torch.linalg.norm(predicted_points - gt_points, dim=-1).mean().item()),
            "latent_error_mean": float(
                torch.linalg.norm(predicted - latents, dim=-1).mean().item()),
            "timestep_mean": float(t.float().mean().item()),
            "batch": int(B),
        }
        return loss, stats

    # -------------------------------------------------------------- train step
    def train_step(self, batch: List[Dict]) -> Dict[str, float]:
        self.model.train()
        loss, stats = self._compute(batch)
        if not torch.isfinite(loss):
            self.skipped_steps += 1
            stats["skipped"] = 1.0
            self.history.append(stats)
            return stats
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        if not all(torch.isfinite(g).all() for g in grads):
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_steps += 1
            stats["skipped"] = 1.0
            self.history.append(stats)
            return stats
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.grad_clip)
        self.optimizer.step()
        stats["skipped"] = 0.0
        self.history.append(stats)
        return stats

    @torch.no_grad()
    def eval_step(self, batch: List[Dict]) -> Dict[str, float]:
        self.model.eval()
        _loss, stats = self._compute(batch)
        return stats

    # ---------------------------------------------------------------------- ckpt
    def weights_are_finite(self) -> bool:
        return all(bool(torch.isfinite(p).all()) for p in self.model.parameters())

    def save_checkpoint(self, path: str, epoch: int, steps: int,
                        with_optimizer: bool = False, extra: Optional[Dict] = None
                        ) -> str:
        if not self.weights_are_finite():
            print("[guard] REFUSING to save %s: non-finite weights" % path, flush=True)
            return ""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {"architecture_version": self.model.architecture_version,
                   "model": self.model.state_dict(),
                   "config": self.model.config_dict(),
                   "portal_loss_weights": self.weights,
                   "epoch": int(epoch), "steps": int(steps)}
        if extra:
            payload.update(extra)
        if with_optimizer:
            payload["optimizer"] = self.optimizer.state_dict()
        torch.save(payload, path)
        return path

    def load_optimizer_state(self, payload: Dict) -> bool:
        state = (payload or {}).get("optimizer")
        if not state:
            return False
        try:
            self.optimizer.load_state_dict(state)
            return True
        except (ValueError, KeyError):
            return False

    # ----------------------------------------------------------------------- fit
    def fit(self, items: List[Dict], epochs: int = 1, batch_size: int = 4,
            log_every: int = 10, seed: int = 0, max_steps: Optional[int] = None,
            ckpt_dir: Optional[str] = None, ckpt_every: int = 0,
            ckpt_prefix: str = "portal", start_epoch: int = 0,
            sampler_fn=None) -> Dict:
        """Iterate the branch B objective over ``items``.

        ``sampler_fn(trainer)`` is called after every epoch; it is how a run
        performs the periodic "sample + certificate" check of spec §9 Stage C.
        """
        torch.manual_seed(int(seed) + int(start_epoch))
        generator = np.random.default_rng(int(seed) + int(start_epoch))
        n = len(items)
        steps = 0
        start = time.perf_counter()
        for epoch in range(int(start_epoch), int(start_epoch) + int(epochs)):
            order = generator.permutation(n)
            for begin in range(0, n, int(batch_size)):
                index = order[begin:begin + int(batch_size)]
                if len(index) < 2:
                    continue
                batch = [items[int(i)] for i in index]
                stats = self.train_step(batch)
                steps += 1
                if stats.get("skipped"):
                    print("portal epoch %d step %4d | [guard] non-finite loss/gradient"
                          " - skipped (%d so far) %.1fs"
                          % (epoch + 1, steps, self.skipped_steps,
                             time.perf_counter() - start), flush=True)
                elif steps % max(1, int(log_every)) == 0:
                    print("portal epoch %d step %4d | loss %.5f (x0 %.5f phys %.3e "
                          "turn %.4f curv %.4f) |p-p_gt| %.4f |u| %.4f %.1fs"
                          % (epoch + 1, steps, stats["loss"], stats["loss_x0"],
                             stats["loss_phys"], stats["loss_turn"],
                             stats["loss_curv"], stats["physical_error_scene"],
                             stats["latent_error_mean"],
                             time.perf_counter() - start), flush=True)
                if max_steps and steps >= int(max_steps):
                    break
            if ckpt_dir:
                self.save_checkpoint(os.path.join(ckpt_dir, "portal_last.pt"),
                                     epoch + 1, steps, with_optimizer=True)
                if ckpt_every and (epoch + 1) % int(ckpt_every) == 0:
                    self.save_checkpoint(
                        os.path.join(ckpt_dir, "%s_ep%03d.pt"
                                     % (ckpt_prefix, epoch + 1)), epoch + 1, steps)
            if sampler_fn is not None:
                self.reconstruction = sampler_fn(self)
            if max_steps and steps >= int(max_steps):
                break
        return {"steps": steps, "epochs": int(epochs),
                "seconds": time.perf_counter() - start,
                "skipped_steps": int(self.skipped_steps),
                "weights_finite": bool(self.weights_are_finite()),
                "last": self.history[-1] if self.history else None,
                "trainable_parameters": self.trainable_parameter_count(),
                "loss_weights": dict(self.weights)}
