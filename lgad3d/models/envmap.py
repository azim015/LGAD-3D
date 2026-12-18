"""Feed-forward background (sky) model.

Outdoor sky has no finite LiDAR depth, so it must not be reconstructed as
Gaussian surface; every pixel the splats leave uncovered would otherwise render
black and cost PSNR for no geometric reason.  Instead the student's appearance
tokens predict a low-resolution equirectangular environment map in the reference
frame, which is composited behind the splats with weight ``1 - alpha``.

The map is predicted per sample from images alone -- it is not a per-scene
optimised parameter -- so it adds nothing to the deployment-time input set.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnvMapHead(nn.Module):
    def __init__(self, in_dim: int, h: int = 16, w: int = 64, hidden: int = 256):
        super().__init__()
        self.h, self.w = h, w
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, h * w * 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # Start at a neutral mid-grey rather than black.
        self.base = nn.Parameter(torch.zeros(3))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B,N,D] -> env map [B,3,h,w] in [0,1]."""
        B = tokens.shape[0]
        x = self.net(tokens.mean(1)).view(B, 3, self.h, self.w)
        return torch.sigmoid(x + self.base.view(1, 3, 1, 1))


def background_for_view(env: torch.Tensor, ref2cam: torch.Tensor, K: torch.Tensor,
                        H: int, W: int) -> torch.Tensor:
    """Sample the env map along each pixel's viewing ray.

    ``env`` is [3,h,w] equirectangular over (azimuth, elevation) of the *reference*
    frame; ``ref2cam`` maps reference -> camera.
    """
    dev = env.device
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev).float() + 0.5,
        torch.arange(W, device=dev).float() + 0.5,
        indexing="ij",
    )
    x = (xx - K[0, 2]) / K[0, 0]
    y = (yy - K[1, 2]) / K[1, 1]
    d_cam = torch.stack([x, y, torch.ones_like(x)], -1)
    d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True)
    # ref2cam rotates reference -> camera, so its transpose takes rays back.
    d_ref = d_cam @ ref2cam[:3, :3]

    az = torch.atan2(d_ref[..., 1], d_ref[..., 0])
    el = torch.asin(d_ref[..., 2].clamp(-1 + 1e-6, 1 - 1e-6))
    gu = (az / math.pi).unsqueeze(-1)
    gv = (el / (math.pi / 2)).unsqueeze(-1)
    grid = torch.cat([gu, gv], -1).unsqueeze(0)
    return F.grid_sample(
        env.unsqueeze(0), grid, align_corners=True, padding_mode="border"
    )[0]
