"""Explicit image <-> LiDAR beam correspondence.

The association runs in both directions:

* **training direction** (``data/geometry.py``): every measured return carries its
  ring index, so each image patch knows the set of beams that actually crossed
  it.  The point encoder embeds that ring index, so the teacher's geometry token
  is beam-aware rather than just depth-aware.
* **deployment direction** (here): every *pixel* of the student's dense depth map
  becomes a 3D point, which is mapped back to the beam and azimuth cell it would
  have been measured by.  That makes the claim "every point in the image maps to
  a point in the LiDAR" concrete and, more usefully, checkable: on pixels where
  a real return exists we can compare the predicted ring index against the
  measured one.
"""

from __future__ import annotations

import math

import torch

from ..render.beam_render import HDL32E_ELEV_DEG


def scene_to_sensor(points: torch.Tensor, lidar_T: torch.Tensor) -> torch.Tensor:
    """[...,3] scene-frame points -> LiDAR sensor frame."""
    R = lidar_T[:3, :3]
    t = lidar_T[:3, 3]
    return (points - t) @ R


def assign_beams(points: torch.Tensor, lidar_T: torch.Tensor, n_az: int = 1024,
                 elev_deg=None):
    """Map scene points to (beam index, azimuth index, range) in the sweep.

    Returns ``(ring [...], az_idx [...], rng [...])``.
    """
    elev_deg = HDL32E_ELEV_DEG if elev_deg is None else elev_deg
    rel = scene_to_sensor(points, lidar_T)
    rng = rel.norm(dim=-1).clamp(min=1e-6)
    el = torch.asin((rel[..., 2] / rng).clamp(-1 + 1e-6, 1 - 1e-6))
    az = torch.atan2(rel[..., 1], rel[..., 0])

    el_t = torch.tensor([math.radians(e) for e in elev_deg], device=points.device)
    ring = (el.unsqueeze(-1) - el_t).abs().argmin(-1)
    az_idx = (((az + math.pi) / (2 * math.pi)) * n_az).long().clamp(0, n_az - 1)
    return ring, az_idx, rng


@torch.no_grad()
def beam_assignment_accuracy(pred_points, lidar_T, gt_ring, valid, tol: int = 1,
                             elev_deg=None):
    """How often the beam a predicted pixel would belong to is the beam that
    actually measured it.

    ``tol`` allows an off-by-one beam, since adjacent HDL-32E beams are 1.33 deg
    apart and a small depth error can shift a pixel across that boundary.
    """
    if valid.sum() == 0:
        return {}
    ring, _, _ = assign_beams(pred_points, lidar_T, elev_deg=elev_deg)
    d = (ring[valid].long() - gt_ring[valid].long()).abs()
    return {
        "beam_exact": (d == 0).float().mean().item(),
        f"beam_within{tol}": (d <= tol).float().mean().item(),
        "beam_mae": d.float().mean().item(),
    }


@torch.no_grad()
def pixel_ring_map(depth, K, cam2ref, lidar_T, n_az: int = 1024):
    """Per-pixel beam index for a whole view stack -- the deployment-time
    "which LiDAR beam does this pixel belong to" map."""
    from .branches import unproject_dense

    pts = unproject_dense(depth, K, cam2ref)
    ring, az_idx, rng = assign_beams(pts, lidar_T, n_az)
    return ring, az_idx, rng, pts
