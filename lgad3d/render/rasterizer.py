"""Tile-based differentiable 3D Gaussian rasteriser, pure PyTorch.

This machine has no CUDA toolkit, so the usual compiled splatting kernels are
unavailable.  Instead we reproduce the 3DGS algorithm with batched tensor ops:
primitives are binned into screen tiles, the K front-most per tile are kept in
depth order, and alpha compositing runs densely over ``(tile, pixel, k)``.
Memory is bounded by chunking over tiles.

Outputs per view: RGB, expected depth, accumulated alpha, and a distortion-free
median depth that is more robust across depth discontinuities.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .binning import tile_topk
from .gaussian3d import build_covariance, cov2d_to_conic, project_ewa

TILE = 16


@dataclass
class RenderOut:
    rgb: torch.Tensor  # [3,H,W]
    depth: torch.Tensor  # [1,H,W] expected depth (alpha-normalised)
    alpha: torch.Tensor  # [1,H,W]
    median_depth: torch.Tensor  # [1,H,W]
    distortion: torch.Tensor | None = None  # [1,H,W], only when requested


def _pixel_grid(h: int, w: int, device) -> torch.Tensor:
    ty = torch.arange(0, h, TILE, device=device)
    tx = torch.arange(0, w, TILE, device=device)
    oy, ox = torch.meshgrid(
        torch.arange(TILE, device=device), torch.arange(TILE, device=device), indexing="ij"
    )
    oy = oy.reshape(1, 1, -1)  # [1,1,P]
    ox = ox.reshape(1, 1, -1)
    py = ty.view(-1, 1, 1) + oy  # [nty,1,P]
    px = tx.view(1, -1, 1) + ox  # [1,ntx,P]
    py = py.expand(len(ty), len(tx), TILE * TILE)
    px = px.expand(len(ty), len(tx), TILE * TILE)
    return torch.stack([px, py], -1).reshape(-1, TILE * TILE, 2).float() + 0.5


def rasterize(
    means: torch.Tensor,  # [N,3] scene frame
    scales: torch.Tensor,  # [N,3]
    quats: torch.Tensor,  # [N,4]
    opacities: torch.Tensor,  # [N]
    colors: torch.Tensor,  # [N,C]
    viewmat: torch.Tensor,  # [4,4] scene -> camera
    K: torch.Tensor,  # [3,3]
    H: int,
    W: int,
    topk: int = 192,
    bg: float | torch.Tensor = 0.0,
    chunk_elems: int = 1 << 23,
    near: float = 0.8,
    far: float = 200.0,
    max_radius_frac: float = 0.15,
    min_opacity: float = 0.02,
    want_distortion: bool = False,
) -> RenderOut:
    """``near`` must exclude primitives that sit almost on another rig camera's
    optical centre: such a splat projects to a screen-filling blob at ~0 depth
    and wins every alpha composite, destroying the rendered depth.  The radius
    clamp is the usual 3DGS guard against the same failure one step later.

    ``want_distortion`` additionally returns the ray-concentration (distortion)
    term of Mip-NeRF 360 / 2DGS: the self-weighted spread of the compositing
    weights along each ray.  It is zero when a single primitive absorbs the ray
    and grows when the same opacity is accumulated over many semi-transparent
    layers -- which is the "false transparency" regime measured in T11, where
    median primitive opacity fell to 0.19 while accumulated alpha stayed put.
    Default off: it costs two extra cumulative sums per tile and changes
    nothing when unused.

    ``min_opacity`` culls near-transparent primitives *before* binning.  Without
    it they still occupy per-tile ``topk`` slots while contributing nothing, so
    the front-most opaque surface gets truncated away and the composite never
    reaches full alpha -- which shows up as washed-out, tile-blocky renders."""
    device = means.device
    C = colors.shape[-1]
    nty = (H + TILE - 1) // TILE
    ntx = (W + TILE - 1) // TILE
    n_tiles = nty * ntx

    cov3d = build_covariance(scales, quats)
    mean2d, cov2d, depth, valid = project_ewa(means, cov3d, viewmat, K)
    conic, radius, ok = cov2d_to_conic(cov2d)
    valid = valid & ok & (depth < far) & (depth > near) & (opacities > min_opacity)

    with torch.no_grad():
        radius = radius.clamp(max=max_radius_frac * max(H, W))
        lo = ((mean2d - radius.unsqueeze(-1)) / TILE).floor().long()
        hi = ((mean2d + radius.unsqueeze(-1)) / TILE).ceil().long()
        lo[:, 0].clamp_(0, ntx)
        lo[:, 1].clamp_(0, nty)
        hi[:, 0].clamp_(0, ntx)
        hi[:, 1].clamp_(0, nty)
        hi = torch.where(valid.unsqueeze(-1), hi, lo)  # invalid -> empty box
        idx_buf = tile_topk(lo, hi, depth.detach(), ntx, nty, topk)

    grid = _pixel_grid(nty * TILE, ntx * TILE, device)  # [n_tiles, P, 2]
    P = grid.shape[1]

    rgb_t = means.new_zeros(n_tiles, P, C)
    acc_t = means.new_zeros(n_tiles, P)
    dep_t = means.new_zeros(n_tiles, P)
    med_t = means.new_zeros(n_tiles, P)
    dis_t = means.new_zeros(n_tiles, P) if want_distortion else None

    tiles_per_chunk = max(1, chunk_elems // max(1, P * topk))
    for s in range(0, n_tiles, tiles_per_chunk):
        e = min(n_tiles, s + tiles_per_chunk)
        idx = idx_buf[s:e]  # [T,K] int32
        live = idx >= 0
        if not bool(live.any()):
            continue
        gi = idx.clamp(min=0).long()

        m2 = mean2d[gi]  # [T,K,2]
        cn = conic[gi]  # [T,K,3]
        op = opacities[gi]  # [T,K]
        co = colors[gi]  # [T,K,C]
        dp = depth[gi]  # [T,K]

        d = grid[s:e].unsqueeze(2) - m2.unsqueeze(1)  # [T,P,K,2]
        dx, dy = d[..., 0], d[..., 1]
        power = -0.5 * (
            cn[:, None, :, 0] * dx * dx
            + 2.0 * cn[:, None, :, 1] * dx * dy
            + cn[:, None, :, 2] * dy * dy
        )
        alpha = (op.unsqueeze(1) * torch.exp(power.clamp(max=0.0))).clamp(max=0.995)
        alpha = alpha * live.unsqueeze(1)
        alpha = torch.where(alpha > 1.0 / 255.0, alpha, torch.zeros_like(alpha))

        one_m = 1.0 - alpha
        trans = torch.cumprod(one_m, dim=-1)
        trans_excl = torch.cat([torch.ones_like(trans[..., :1]), trans[..., :-1]], -1)
        w = alpha * trans_excl  # [T,P,K]

        rgb_t[s:e] = torch.einsum("tpk,tkc->tpc", w, co)
        acc_t[s:e] = w.sum(-1)
        dep_t[s:e] = (w * dp.unsqueeze(1)).sum(-1)

        if want_distortion:
            # Primitives are depth-sorted within a tile, so the O(K) form of
            # sum_ij w_i w_j |d_i - d_j| applies directly.
            d_n = dp.unsqueeze(1) / far
            cw_b = torch.cumsum(w, -1) - w            # weight strictly before i
            cwd_b = torch.cumsum(w * d_n, -1) - w * d_n
            dis_t[s:e] = 2.0 * (w * (d_n * cw_b - cwd_b)).sum(-1)

        with torch.no_grad():
            cw = torch.cumsum(w, -1)
            half = (cw >= 0.5 * cw[..., -1:].clamp(min=1e-8)).float()
            first = half.argmax(-1, keepdim=True)
        med_t[s:e] = torch.gather(dp.unsqueeze(1).expand(-1, P, -1), 2, first).squeeze(-1)

    def unfold(x: torch.Tensor, c: int) -> torch.Tensor:
        x = x.view(nty, ntx, TILE, TILE, c).permute(4, 0, 2, 1, 3)
        return x.reshape(c, nty * TILE, ntx * TILE)[:, :H, :W]

    rgb = unfold(rgb_t, C)
    acc = unfold(acc_t.unsqueeze(-1), 1)
    dep = unfold(dep_t.unsqueeze(-1), 1)
    med = unfold(med_t.unsqueeze(-1), 1)

    if isinstance(bg, torch.Tensor):
        rgb = rgb + (1.0 - acc) * bg.view(-1, 1, 1)
    elif bg != 0.0:
        rgb = rgb + (1.0 - acc) * bg

    depth_norm = dep / acc.clamp(min=1e-6)
    dis = unfold(dis_t.unsqueeze(-1), 1) if want_distortion else None
    return RenderOut(rgb=rgb, depth=depth_norm, alpha=acc, median_depth=med,
                     distortion=dis)
