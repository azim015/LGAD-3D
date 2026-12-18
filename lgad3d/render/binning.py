"""Bin primitives into screen/angular tiles and keep the nearest K per tile.

Shared by the pixel rasteriser and the LiDAR beam renderer: both need
"for every tile, the K front-most primitives overlapping it, in depth order".
Everything here is index bookkeeping, so it runs under ``no_grad``.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def tile_topk(
    t0: torch.Tensor,  # [N,2] inclusive lower tile bound (x, y)
    t1: torch.Tensor,  # [N,2] exclusive upper tile bound (x, y)
    depth: torch.Tensor,  # [N] sort key, ascending = front
    n_tiles_x: int,
    n_tiles_y: int,
    topk: int,
    max_pairs: int = 1 << 24,
) -> torch.Tensor:
    """Return an int32 ``[n_tiles, topk]`` index buffer (-1 = empty slot)."""
    device = depth.device
    n_tiles = n_tiles_x * n_tiles_y
    empty = torch.full((n_tiles, topk), -1, dtype=torch.int32, device=device)
    if depth.numel() == 0:
        return empty

    # Depth-sort first; a later stable sort by tile keeps pairs depth-ordered.
    order = torch.argsort(depth)
    t0, t1 = t0[order], t1[order]

    nx = (t1[:, 0] - t0[:, 0]).clamp(min=0)
    ny = (t1[:, 1] - t0[:, 1]).clamp(min=0)
    cnt = nx * ny
    total = int(cnt.sum().item())
    if total == 0:
        return empty
    if total > max_pairs:
        # Pathological splat sizes: drop the largest-footprint primitives.
        keep_order = torch.argsort(cnt)
        csum = torch.cumsum(cnt[keep_order], 0)
        n_keep = int((csum <= max_pairs).sum().item())
        keep = keep_order[:n_keep]
        keep, _ = torch.sort(keep)  # restore depth order
        t0, t1, nx, ny, cnt = t0[keep], t1[keep], nx[keep], ny[keep], cnt[keep]
        order = order[keep]
        total = int(cnt.sum().item())
        if total == 0:
            return empty

    nz = cnt > 0
    if not bool(nz.all()):
        t0, t1, nx, ny, cnt = t0[nz], t1[nz], nx[nz], ny[nz], cnt[nz]
        order = order[nz]

    n = cnt.numel()
    gid = torch.repeat_interleave(torch.arange(n, device=device), cnt)
    cum = torch.cumsum(cnt, 0) - cnt
    local = torch.arange(total, device=device) - cum[gid]
    lx = local % nx[gid]
    ly = torch.div(local, nx[gid], rounding_mode="floor")
    tx = t0[gid, 0] + lx
    ty = t0[gid, 1] + ly
    tile = ty * n_tiles_x + tx

    # Stable sort by tile id preserves the depth ordering inside each tile.
    perm = torch.argsort(tile, stable=True)
    tile_s = tile[perm]
    gid_s = gid[perm]

    counts = torch.bincount(tile_s, minlength=n_tiles)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(total, device=device) - starts[tile_s]
    keep = rank < topk

    flat = empty.view(-1)
    flat[tile_s[keep] * topk + rank[keep]] = order[gid_s[keep]].to(torch.int32)
    return empty.view(n_tiles, topk)
