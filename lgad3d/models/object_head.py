"""Object-aware depth refinement.

The prior is the one the eye applies without effort: pixels on the same object
lie at similar depths, so a sparse return on part of an object informs the
whole of it.  We implement that in two pieces.  A head predicts, from image
features alone, an objectness map and a per-pixel instance embedding.  A
refinement module then pulls each pixel's depth toward the depth of the
neighbours it is grouped with, by an amount the objectness gates.

Both run at inference on images only.  3D boxes are used during training to
supervise the head and to bound the depth of pixels that fall on an object;
they are never an input.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ObjectHead(nn.Module):
    """Dense objectness + instance embedding from the student's features."""

    def __init__(self, in_ch: int, emb_dim: int = 8, feat: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, feat, 3, padding=1), nn.GELU(),
            nn.Conv2d(feat, feat, 3, padding=1), nn.GELU(),
        )
        self.obj = nn.Conv2d(feat, 1, 1)
        self.emb = nn.Conv2d(feat, emb_dim, 1)
        nn.init.constant_(self.obj.bias, -2.0)      # start mostly background

    def forward(self, x):
        h = self.net(x)
        return self.obj(h), F.normalize(self.emb(h), dim=1)


class ObjectDepthRefine(nn.Module):
    """Bilateral averaging of depth in embedding space, gated by objectness.

    For each pixel the neighbours within a window are weighted by embedding
    similarity and by their own depth confidence.  The pixel's depth is moved
    toward that weighted mean.  The step size is the product of a learned
    scalar and the predicted objectness, so background is left alone and the
    module can switch itself off if the prior does not pay.
    """

    def __init__(self, window: int = 9, tau: float = 0.12):
        super().__init__()
        self.w = window
        self.tau = tau
        self.gate = nn.Parameter(torch.tensor(-1.0))     # sigmoid(-1) ~ 0.27

    def forward(self, depth, conf, obj_logit, emb):
        """depth/conf [B,1,H,W], obj_logit [B,1,H,W], emb [B,E,H,W]."""
        B, _, H, W = depth.shape
        k, p = self.w, self.w // 2
        unf = lambda t: F.unfold(t, k, padding=p).view(B, t.shape[1], k * k, H * W)

        e_n = unf(emb)                                   # [B,E,K,HW]
        e_c = emb.view(B, emb.shape[1], 1, H * W)
        sim = (e_n * e_c).sum(1)                         # cosine, both normalised
        w = torch.exp((sim - 1.0) / self.tau)            # 1 at identical, decaying

        c_n = unf(conf).squeeze(1).clamp(min=1e-3)
        d_n = unf(depth).squeeze(1)
        valid = unf(torch.ones_like(depth)).squeeze(1)   # 0 in the zero padding
        w = w * c_n * valid

        d_group = (w * d_n).sum(1) / w.sum(1).clamp(min=1e-6)
        d_group = d_group.view(B, 1, H, W)

        step = torch.sigmoid(self.gate) * torch.sigmoid(obj_logit)
        return depth + step * (d_group - depth), d_group
