"""Dual Gaussian decoder: point-anchored + voxel-anchored primitives.

Point-anchored Gaussians preserve the detail the student actually observed;
voxel-anchored Gaussians add primitives where support is sparse (occluded or
cross-camera blind regions).  Centres are an anchor plus a bounded residual
offset, so predicted geometry stays attached to the reconstructed surface.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianAttrs:
    """A Gaussian carries two independent opacities.

    ``opacity`` is what the camera sees.  ``lidar_alpha`` scales it for the beam
    renderer, because radiometric presence and LiDAR return are not the same
    thing: sky is fully visible to a camera and returns nothing to a LiDAR.
    Tying them forces the two supervision signals to fight -- the sky term asks
    for distant opaque sky, the beam occupancy term sees upper beams returning
    nothing and drives that same opacity to zero, and the sky ends up invisible
    to both.
    """

    __slots__ = ("means", "scales", "quats", "opacity", "color", "intensity",
                 "lidar_alpha", "n_point")

    def __init__(self, means, scales, quats, opacity, color, intensity,
                 lidar_alpha, n_point):
        self.means, self.scales, self.quats = means, scales, quats
        self.opacity, self.color, self.intensity = opacity, color, intensity
        self.lidar_alpha = lidar_alpha
        self.n_point = n_point

    def cat(self, other):
        return GaussianAttrs(
            torch.cat([self.means, other.means]),
            torch.cat([self.scales, other.scales]),
            torch.cat([self.quats, other.quats]),
            torch.cat([self.opacity, other.opacity]),
            torch.cat([self.color, other.color]),
            torch.cat([self.intensity, other.intensity]),
            torch.cat([self.lidar_alpha, other.lidar_alpha]),
            self.n_point,
        )


# Channel budget of the raw head output, in the order `_decode` consumes it.
#   offset 3 | scale 3 | quaternion 4 | opacity 1 | colour 3 | intensity 1 |
#   lidar_alpha 1  = 16
# This was 14 for a long time, which silently made `intensity` an empty slice:
# `feats.shape[-1]` then came out 0 and the beam renderer skipped the feature
# instead of failing, so the model never predicted intensity at all.
N_ATTR = 16


def _decode(raw, anchor, rgb, cfg, scale_ref):
    """Split a raw prediction into Gaussian attributes.

    ``scale_ref`` is the anchor's *metric* support footprint -- the world size of
    one pixel block at the predicted depth, or the voxel edge.  Scales and
    offsets are predicted as multiples of it, so a splat at 60 m is as large
    relative to its own sampling density as one at 5 m, and a single global
    scale range works across the whole depth range.
    """
    i = 0
    off = torch.tanh(raw[:, i : i + 3]) * cfg["offset_mult"] * scale_ref[:, None]
    i += 3
    mult = cfg["scale_min_mult"] + (
        cfg["scale_max_mult"] - cfg["scale_min_mult"]
    ) * torch.sigmoid(raw[:, i : i + 3])
    sc = mult * scale_ref[:, None]
    # Nyquist low-pass on the primitive, after SurfelSplat (NeurIPS 2025):
    # "the spatial frequency of pixel-aligned primitives exceeds Nyquist
    # sampling rates". A Gaussian narrower than the sampling interval at its
    # own depth cannot be estimated from the data and aliases instead. We
    # dilate in quadrature rather than clamping, so large primitives are
    # untouched and no gradient dead zone is created at the limit.
    nq = cfg.get("nyquist_mult", 0.0)
    if nq > 0:
        floor = nq * scale_ref[:, None]
        sc = torch.sqrt(sc * sc + floor * floor)
    sc = sc.clamp(cfg["abs_min_scale"], cfg["abs_max_scale"])
    i += 3
    q = F.normalize(raw[:, i : i + 4] + raw.new_tensor([1.0, 0, 0, 0]), dim=-1)
    i += 4
    op = torch.sigmoid(raw[:, i : i + 1] + cfg["opacity_bias"]).squeeze(-1)
    i += 1
    col = (rgb + torch.tanh(raw[:, i : i + 3]) * 0.5).clamp(0.0, 1.0)
    i += 3
    # Checkpoints predating the 16-channel budget have no intensity or
    # lidar_alpha columns; fall back to neutral constants so they still load.
    if raw.shape[1] > i:
        inten = torch.sigmoid(raw[:, i : i + 1]).squeeze(-1)
        i += 1
    else:
        inten = torch.full_like(op, 0.5)
    if raw.shape[1] > i:
        # Biased toward "returns to LiDAR": most surfaces do, and the beam
        # occupancy term can pull sky down on its own.
        lid = torch.sigmoid(raw[:, i : i + 1] + 2.0).squeeze(-1)
    else:
        lid = torch.ones_like(op)
    return GaussianAttrs(anchor + off, sc, q, op, col, inten, lid, 0)


class PointGaussianHead(nn.Module):
    """One (or a few) Gaussians per surviving pixel of the student's depth map."""

    def __init__(self, in_dim: int, n_per_point: int = 1, hidden: int = 128,
                 n_attr: int = N_ATTR):
        super().__init__()
        self.n = n_per_point
        self.n_attr = n_attr
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, n_attr * n_per_point, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat, points, rgb, keep, scale_ref, cfg):
        """feat [B*V,C,H,W]; points [B*V,H,W,3]; rgb [B*V,3,H,W]; keep [B*V,H,W]."""
        raw = self.net(feat)
        BV, _, H, W = raw.shape
        raw = raw.view(BV, self.n, self.n_attr, H, W).permute(0, 3, 4, 1, 2).reshape(-1, self.n_attr)
        anc = points.unsqueeze(3).expand(-1, -1, -1, self.n, -1).reshape(-1, 3)
        col = rgb.permute(0, 2, 3, 1).unsqueeze(3).expand(-1, -1, -1, self.n, -1).reshape(-1, 3)
        sr = scale_ref.unsqueeze(3).expand(-1, -1, -1, self.n).reshape(-1)
        m = keep.unsqueeze(3).expand(-1, -1, -1, self.n).reshape(-1)
        return _decode(raw[m], anc[m], col[m], cfg, sr[m])


class VoxelGaussianHead(nn.Module):
    """``g`` Gaussians per occupied scaffold voxel, for sparsely supported regions."""

    def __init__(self, in_dim: int, g: int = 4, hidden: int = 128,
                 n_attr: int = N_ATTR):
        super().__init__()
        self.g = g
        self.n_attr = n_attr
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, (n_attr + 3) * g),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats, centres, base_rgb, scale_ref, cfg, rgb_base=True):
        if centres.shape[0] == 0:
            z = centres.new_zeros(0, 3)
            return GaussianAttrs(z, z, centres.new_zeros(0, 4), z[:, 0], z,
                                 z[:, 0], z[:, 0], 0)
        raw = self.net(feats).view(-1, self.g, self.n_attr + 3)
        rgb_raw = raw[..., self.n_attr : self.n_attr + 3]
        if rgb_base:
            col = (base_rgb.unsqueeze(1)
                   + torch.tanh(rgb_raw) * 0.5).clamp(0, 1).reshape(-1, 3)
        else:
            # Lyra 2 argues that conditioning on a degraded appearance signal
            # makes a model reproduce its artefacts instead of synthesising
            # afresh. A voxel's mean RGB blends every observation scattered
            # into it, so where depth is wrong it blends unrelated surfaces.
            # This predicts colour from the fused features alone.
            col = torch.sigmoid(rgb_raw).reshape(-1, 3)
        anc = centres.unsqueeze(1).expand(-1, self.g, -1).reshape(-1, 3)
        sr = scale_ref.unsqueeze(1).expand(-1, self.g).reshape(-1)
        return _decode(raw[..., : self.n_attr].reshape(-1, self.n_attr), anc, col, cfg, sr)
