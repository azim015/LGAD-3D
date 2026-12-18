"""Dense prediction heads: DPT-style depth/confidence and appearance features."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def depth_init_bias(d0: float, dmin: float = 1.0, dmax: float = 80.0) -> float:
    """Logit that makes :func:`disp_to_depth` output ``d0`` at initialisation.

    Without this the sigmoid starts at 0.5 and every pixel is ~2 m away, which
    is a terrible prior for driving scenes and wastes the early epochs.
    """
    import math

    t = (1.0 / d0 - 1.0 / dmax) / (1.0 / dmin - 1.0 / dmax)
    t = min(max(t, 1e-4), 1 - 1e-4)
    return math.log(t / (1 - t))


def disp_to_depth(x: torch.Tensor, dmin: float = 1.0, dmax: float = 80.0) -> torch.Tensor:
    """Bounded metric depth through a disparity parameterisation.

    Predicting in disparity puts the network's resolution where driving scenes
    need it (near field) and keeps depth inside ``[dmin, dmax]`` by construction.
    """
    disp = torch.sigmoid(x) * (1.0 / dmin - 1.0 / dmax) + 1.0 / dmax
    return 1.0 / disp


class ResidualConv(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.b = nn.Sequential(
            nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + self.b(x)


class DPTHead(nn.Module):
    """Fuse ViT tokens from several depths into a dense map.

    Levels are reassembled at 4 resolutions (x4, x2, x1, /2 relative to the patch
    grid) and merged coarse-to-fine, as in DPT.
    """

    def __init__(self, in_dim: int, feat: int = 128, out_ch: int = 2, n_levels: int = 4,
                 final_scale: int = 7, init_depth: float | None = None):
        super().__init__()
        self.n_levels = n_levels
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, feat, 1) for _ in range(n_levels)])
        self.resize = nn.ModuleList([
            nn.ConvTranspose2d(feat, feat, 4, 4),
            nn.ConvTranspose2d(feat, feat, 2, 2),
            nn.Identity(),
            nn.Conv2d(feat, feat, 3, stride=2, padding=1),
        ])
        self.refine = nn.ModuleList([ResidualConv(feat) for _ in range(n_levels)])
        self.final_scale = final_scale
        self.out = nn.Sequential(
            nn.Conv2d(feat, feat // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(feat // 2, out_ch, 1),
        )
        if init_depth is not None:
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)
            with torch.no_grad():
                self.out[-1].bias[0] = depth_init_bias(init_depth)

    def forward(self, tokens, hp: int, wp: int, out_hw):
        maps = []
        for i, t in enumerate(tokens[: self.n_levels]):
            B, N, D = t.shape
            x = t.transpose(1, 2).reshape(B, D, hp, wp)
            maps.append(self.resize[i](self.proj[i](x)))
        x = self.refine[3](maps[3])
        for i in (2, 1, 0):
            x = F.interpolate(x, size=maps[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.refine[i](x + maps[i])
        x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return self.out(x)


class PatchGeoHead(nn.Module):
    """Provisional per-patch depth + confidence, used to place attention anchors."""

    def __init__(self, dim: int, hidden: int = 128, init_depth: float = 15.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 2)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[0] = depth_init_bias(init_depth)

    def forward(self, x, dmin=1.0, dmax=80.0):
        o = self.net(x)
        return disp_to_depth(o[..., 0], dmin, dmax), torch.sigmoid(o[..., 1])
