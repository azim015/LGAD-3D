"""Differentiable LiDAR synthesis: cast the real sensor's beams through the
Gaussian scene and composite range (and intensity) along each ray.

This is the deployment-time "compute LiDAR from images" output.  Rather than
re-using the pinhole rasteriser (which cannot cover 360 deg), rays are binned in
spherical coordinates and each Gaussian is evaluated with the exact ray-Gaussian
response: for ray ``o + t d`` and Gaussian ``(mu, Sigma)`` with ``A = Sigma^-1``,

    f(t) = (o - mu + t d)^T A (o - mu + t d)

is quadratic in t, minimised at ``t* = -(d^T A e) / (d^T A d)`` with ``e = o - mu``,
giving peak response ``exp(-0.5 (e^T A e - (d^T A e)^2 / (d^T A d)))`` at range
``t*``.  Responses are composited front-to-back exactly as in rasterisation, so
the rendered range is the expected first-return range.
"""

from __future__ import annotations

from dataclasses import dataclass

import math
import torch

from .binning import tile_topk
from .gaussian3d import build_inv_covariance

# Velodyne HDL-32E beam elevations in degrees, **indexed by the ring id that
# nuScenes stores in the 5th field of LIDAR_TOP**.
#
# Measured from the data (median elevation of each ring id over several scenes),
# not taken from the datasheet.  The datasheet lists the beams from +10.67 deg
# downwards, but nuScenes' ring 0 is the *bottom* beam -- the ordering is
# reversed.  Assuming the datasheet order silently flips every beam index and
# makes any pixel-to-beam comparison meaningless while leaving range metrics
# looking fine, because those use the same table on both sides.
HDL32E_ELEV_DEG = [
     -30.62,  -29.32,  -28.00,  -26.66,
     -25.33,  -24.03,  -22.83,  -21.61,
     -20.09,  -18.75,  -17.39,  -16.03,
     -14.71,  -13.38,  -12.05,  -10.71,
      -9.36,   -8.02,   -6.68,   -5.34,
      -4.01,   -2.68,   -1.34,   -0.01,
       1.32,    2.66,    3.99,    5.33,
       6.67,    8.00,    9.33,   10.66,
]


@dataclass
class BeamOut:
    range_img: torch.Tensor  # [B,A] metric range (0 where no return)
    alpha: torch.Tensor  # [B,A] accumulated opacity along the beam
    feat: torch.Tensor | None  # [B,A,C] composited per-ray features


def beam_directions(
    n_az: int = 1024,
    elev_deg=None,
    device="cuda",
    dtype=torch.float32,
):
    """Unit directions of a rotating multi-beam LiDAR in the sensor frame.

    Returns ``dirs [B,A,3]``, ``az [A]``, ``el [B]`` (radians).
    """
    elev_deg = HDL32E_ELEV_DEG if elev_deg is None else elev_deg
    el = torch.tensor([math.radians(e) for e in elev_deg], device=device, dtype=dtype)
    az = torch.linspace(-math.pi, math.pi, n_az + 1, device=device, dtype=dtype)[:-1]
    ce, se = torch.cos(el)[:, None], torch.sin(el)[:, None]
    ca, sa = torch.cos(az)[None, :], torch.sin(az)[None, :]
    dirs = torch.stack([ce * ca, ce * sa, se.expand(-1, az.numel())], -1)
    return dirs, az, el


def render_beams(
    means: torch.Tensor,  # [N,3] scene frame
    scales: torch.Tensor,  # [N,3]
    quats: torch.Tensor,  # [N,4]
    opacities: torch.Tensor,  # [N]
    origin: torch.Tensor,  # [3] sensor origin in the scene frame
    dirs: torch.Tensor,  # [B,A,3] unit directions in the *sensor* frame
    rot: torch.Tensor | None = None,  # [3,3] sensor -> scene rotation
    feats: torch.Tensor | None = None,  # [N,C] e.g. predicted intensity
    topk: int = 96,
    n_az_tiles: int = 128,
    max_range: float = 80.0,
    min_range: float = 1.0,
    min_opacity: float = 0.02,
) -> BeamOut:
    device = means.device
    B, A = dirs.shape[:2]
    if rot is None:
        rot = torch.eye(3, device=device, dtype=dirs.dtype)
    dirs_scene = dirs @ rot.transpose(0, 1)

    A_inv = build_inv_covariance(scales, quats)  # [N,3,3]
    e = origin.view(1, 3) - means  # [N,3]

    with torch.no_grad():
        # Bin in the *sensor* frame, where beam rows are constant-elevation by
        # construction; binning on scene-frame directions breaks as soon as the
        # sensor is tilted relative to the scene frame.
        rel = (means - origin.view(1, 3)) @ rot  # scene -> sensor
        r = rel.norm(dim=-1).clamp(min=1e-3)
        az_g = torch.atan2(rel[:, 1], rel[:, 0])
        el_g = torch.asin((rel[:, 2] / r).clamp(-1 + 1e-6, 1 - 1e-6))
        # Angular 3-sigma footprint of the splat as seen from the sensor.
        ang = (3.0 * scales.max(dim=-1).values / r).clamp(max=0.5)

        d_az = (2 * math.pi) / n_az_tiles
        # One elevation tile per beam row.
        el_rows = torch.asin(dirs[:, 0, 2].clamp(-1 + 1e-6, 1 - 1e-6))
        el_lo, el_hi = el_rows.min(), el_rows.max()
        d_el = ((el_hi - el_lo) / max(1, B - 1)).clamp(min=1e-4)

        az_t = (az_g + math.pi) / d_az
        el_t = (el_g - el_lo) / d_el
        az_r = ang / d_az + 0.5
        el_r = ang / d_el + 0.5

        lo = torch.stack(
            [(az_t - az_r).floor(), (el_t - el_r).floor()], -1
        ).long()
        hi = torch.stack(
            [(az_t + az_r).ceil(), (el_t + el_r).ceil()], -1
        ).long()
        lo[:, 0].clamp_(0, n_az_tiles)
        hi[:, 0].clamp_(0, n_az_tiles)
        lo[:, 1].clamp_(0, B)
        hi[:, 1].clamp_(0, B)
        inr = (r > min_range) & (r < max_range) & (opacities > min_opacity)
        hi = torch.where(inr.unsqueeze(-1), hi, lo)
        idx_buf = tile_topk(lo, hi, r, n_az_tiles, B, topk)  # [B*n_az_tiles, K]

    az_per_tile = A // n_az_tiles
    C = feats.shape[-1] if feats is not None else 0
    rng = means.new_zeros(B, A)
    acc = means.new_zeros(B, A)
    out_f = means.new_zeros(B, A, C) if C else None

    dirs_t = dirs_scene.view(B, n_az_tiles, az_per_tile, 3)
    idx_buf = idx_buf.view(B, n_az_tiles, topk)

    for b in range(B):
        idx = idx_buf[b]  # [n_az_tiles, K]
        live = idx >= 0
        gi = idx.clamp(min=0).long()
        ai = A_inv[gi]  # [T,K,3,3]
        ei = e[gi]  # [T,K,3]
        op = opacities[gi]  # [T,K]

        d = dirs_t[b]  # [T,P,3]
        # d^T A d, d^T A e, e^T A e
        Ad = torch.einsum("tkij,tpj->tkpi", ai, d)  # [T,K,P,3]
        dAd = torch.einsum("tpi,tkpi->tkp", d, Ad)
        dAe = torch.einsum("tkpi,tki->tkp", Ad, ei)
        eAe = torch.einsum("tki,tkij,tkj->tk", ei, ai, ei).unsqueeze(-1)

        dAd = dAd.clamp(min=1e-8)
        t_star = -dAe / dAd
        resid = (eAe - dAe * dAe / dAd).clamp(min=0.0)
        alpha = (op.unsqueeze(-1) * torch.exp(-0.5 * resid)).clamp(max=0.995)
        alpha = alpha * live.unsqueeze(-1) * (t_star > min_range) * (t_star < max_range)
        alpha = torch.where(alpha > 1.0 / 255.0, alpha, torch.zeros_like(alpha))

        trans = torch.cumprod(1.0 - alpha, dim=1)
        trans_excl = torch.cat([torch.ones_like(trans[:, :1]), trans[:, :-1]], 1)
        w = alpha * trans_excl  # [T,K,P]

        rng[b] = (w * t_star).sum(1).reshape(-1)
        acc[b] = w.sum(1).reshape(-1)
        if C:
            out_f[b] = torch.einsum("tkp,tkc->tpc", w, feats[gi]).reshape(A, C)

    range_img = rng / acc.clamp(min=1e-6)
    range_img = range_img * (acc > 0.1)
    return BeamOut(range_img=range_img, alpha=acc, feat=out_f)
