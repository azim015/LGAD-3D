"""Sparse 3D latent scaffold built from *image-predicted* geometry (Sec. 4.5).

The LiDAR cloud never seeds this path, not even during training, so the input
dependencies at deployment are identical to those at training time.

spconv is unavailable on this machine, so sparse fusion is implemented with hash
voxelisation plus scatter-based message passing over the 6-neighbourhood, which
gives the same local-spatial-attention behaviour without a compiled backend.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def voxelize(points, feats, weights, bounds, voxel_size, max_voxels=120_000):
    """Confidence-weighted scatter of points into a sparse voxel grid.

    points [N,3], feats [N,C], weights [N] -> (centres [M,3], feats [M,C],
    counts [M], weight sums [M]).
    """
    lo = points.new_tensor(bounds[:3])
    hi = points.new_tensor(bounds[3:])
    vs = points.new_tensor(voxel_size)
    dims = ((hi - lo) / vs).long() + 1

    ijk = ((points - lo) / vs).floor().long()
    ok = ((ijk >= 0) & (ijk < dims)).all(-1)
    if not bool(ok.any()):
        z = points.new_zeros(0, 3)
        return z, feats.new_zeros(0, feats.shape[-1]), z[:, 0], z[:, 0]
    ijk, pts, ft, w = ijk[ok], points[ok], feats[ok], weights[ok]

    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    uniq, inv = torch.unique(key, return_inverse=True)
    M = uniq.numel()
    if M > max_voxels:
        # Keep the voxels with the most confident support.
        wsum_all = torch.zeros(M, device=w.device, dtype=w.dtype).index_add_(0, inv, w)
        keep = torch.topk(wsum_all, max_voxels).indices
        sel = torch.zeros(M, dtype=torch.bool, device=w.device)
        sel[keep] = True
        m = sel[inv]
        ijk, pts, ft, w, key = ijk[m], pts[m], ft[m], w[m], key[m]
        uniq, inv = torch.unique(key, return_inverse=True)
        M = uniq.numel()

    C = ft.shape[-1]
    wsum = torch.zeros(M, device=w.device, dtype=w.dtype).index_add_(0, inv, w)
    cnt = torch.zeros(M, device=w.device, dtype=w.dtype).index_add_(0, inv, torch.ones_like(w))
    wf = torch.zeros(M, C, device=ft.device, dtype=ft.dtype).index_add_(0, inv, ft * w[:, None])
    wp = torch.zeros(M, 3, device=pts.device, dtype=pts.dtype).index_add_(0, inv, pts * w[:, None])
    denom = wsum.clamp(min=1e-6)[:, None]
    return wp / denom, wf / denom, cnt, wsum, uniq, dims


class ScaffoldFusion(nn.Module):
    """Local spatial attention that merges compatible observations in a voxel.

    Message passing over the 6-neighbourhood, with attention weights computed
    from feature compatibility and occupancy support.
    """

    def __init__(self, dim: int, n_rounds: int = 2):
        super().__init__()
        self.rounds = n_rounds
        self.pos = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.msg = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(),
                          nn.Linear(dim, dim + 1))
            for _ in range(n_rounds)
        ])
        self.upd = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                          nn.Linear(dim, dim))
            for _ in range(n_rounds)
        ])

    @staticmethod
    @torch.no_grad()
    def _neighbours(keys, dims):
        """Index pairs (i, j) for the 6-neighbourhood of every occupied voxel."""
        d1, d2 = dims[1], dims[2]
        k = keys
        i = torch.div(k, d1 * d2, rounding_mode="floor")
        j = torch.div(k % (d1 * d2), d2, rounding_mode="floor")
        l = k % d2
        offs = torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            device=k.device,
        )
        src, dst = [], []
        idx = torch.arange(k.numel(), device=k.device)
        for o in offs:
            ni, nj, nl = i + o[0], j + o[1], l + o[2]
            valid = (ni >= 0) & (ni < dims[0]) & (nj >= 0) & (nj < d1) & (nl >= 0) & (nl < d2)
            nk = (ni * d1 + nj) * d2 + nl
            pos = torch.searchsorted(k, nk.clamp(min=0))
            pos = pos.clamp(max=k.numel() - 1)
            hit = valid & (k[pos] == nk)
            src.append(pos[hit])
            dst.append(idx[hit])
        return torch.cat(src), torch.cat(dst)

    def forward(self, centres, feats, support, keys, dims):
        if centres.shape[0] == 0:
            return feats
        src, dst = self._neighbours(keys, dims)
        x = feats + self.pos(torch.cat([centres / 50.0, support[:, None].log1p()], -1))
        for r in range(self.rounds):
            if src.numel() == 0:
                x = x + self.upd[r](x)
                continue
            m = self.msg[r](torch.cat([x[dst], x[src]], -1))
            logit, val = m[:, :1], m[:, 1:]
            w = torch.exp(logit - logit.max())
            num = torch.zeros_like(x).index_add_(0, dst, val * w)
            den = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype).index_add_(0, dst, w)
            x = x + num / den.clamp(min=1e-6)
            x = x + self.upd[r](x)
        return x
