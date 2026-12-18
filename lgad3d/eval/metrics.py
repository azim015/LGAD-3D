"""Evaluation metrics.

Image quality follows UniSplat / Omni-Scene (PSNR, SSIM, LPIPS); depth follows
DrivingRecon (D-RMSE) plus the standard monocular-depth set; LiDAR synthesis is
scored in both range space and point space (Chamfer); occupancy follows the
OccSora / ODG convention of IoU over a voxelised scene.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    mse = (pred.clamp(0, 1) - gt).square().flatten(1).mean(1)
    return (-10.0 * torch.log10(mse.clamp(min=1e-10)))


def _gauss(win: int, sigma: float, device):
    x = torch.arange(win, device=device).float() - win // 2
    g = torch.exp(-x.square() / (2 * sigma**2))
    return (g / g.sum())


def ssim(pred: torch.Tensor, gt: torch.Tensor, win: int = 11, sigma: float = 1.5):
    """Gaussian-window SSIM, matching the reference implementation."""
    C = pred.shape[1]
    g = _gauss(win, sigma, pred.device)
    k2 = (g[:, None] @ g[None, :]).expand(C, 1, win, win).contiguous()
    p = win // 2
    pred = pred.clamp(0, 1)

    def flt(x):
        return F.conv2d(x, k2, padding=p, groups=C)

    mx, my = flt(pred), flt(gt)
    mxx, myy, mxy = mx * mx, my * my, mx * my
    sx = flt(pred * pred) - mxx
    sy = flt(gt * gt) - myy
    sxy = flt(pred * gt) - mxy
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mxy + c1) * (2 * sxy + c2)) / ((mxx + myy + c1) * (sx + sy + c2))
    return s.flatten(1).mean(1)


def depth_metrics(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor,
                  max_depth: float = 80.0):
    """Abs Rel, Sq Rel, RMSE, RMSE-log, delta thresholds, on valid pixels only."""
    m = valid & (gt > 1e-3) & (gt < max_depth)
    if m.sum() == 0:
        return {}
    p = pred[m].clamp(1e-3, max_depth)
    g = gt[m]
    r = (p - g)
    ratio = torch.maximum(p / g, g / p)
    return {
        "abs_rel": (r.abs() / g).mean().item(),
        "sq_rel": (r.square() / g).mean().item(),
        "rmse": r.square().mean().sqrt().item(),
        "medae": r.abs().median().item(),
        "rmse_log": (p.log() - g.log()).square().mean().sqrt().item(),
        "d1": (ratio < 1.25).float().mean().item(),
        "d2": (ratio < 1.25**2).float().mean().item(),
        "d3": (ratio < 1.25**3).float().mean().item(),
        "n": int(m.sum()),
    }


def depth_pcc(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor,
              max_depth: float = 80.0) -> float:
    """Pearson correlation between predicted and measured depth.

    DrivingRecon reports this on nuScenes as a *scale-invariant* depth metric,
    alongside PSNR/SSIM/LPIPS, so computing it makes our depth directly
    comparable to the numbers in that table.
    """
    m = valid & (gt > 1e-3) & (gt < max_depth)
    if m.sum() < 2:
        return float("nan")
    p = pred[m].double()
    g = gt[m].double()
    p = p - p.mean()
    g = g - g.mean()
    den = (p.square().sum().sqrt() * g.square().sum().sqrt()).clamp(min=1e-12)
    return float((p * g).sum() / den)


@torch.no_grad()
def chamfer(a: torch.Tensor, b: torch.Tensor, max_pts: int = 30_000, chunk: int = 4096):
    """Symmetric Chamfer distance (metres) between two point clouds."""
    if a.numel() == 0 or b.numel() == 0:
        return float("nan"), float("nan"), float("nan")
    if a.shape[0] > max_pts:
        a = a[torch.randperm(a.shape[0], device=a.device)[:max_pts]]
    if b.shape[0] > max_pts:
        b = b[torch.randperm(b.shape[0], device=b.device)[:max_pts]]

    def nn_dist(x, y):
        out = []
        for i in range(0, x.shape[0], chunk):
            d = torch.cdist(x[i : i + chunk], y)
            out.append(d.min(1).values)
        return torch.cat(out)

    ab = nn_dist(a, b)
    ba = nn_dist(b, a)
    return (ab.mean() + ba.mean()).item() / 2, ab.mean().item(), ba.mean().item()


@torch.no_grad()
def range_image_metrics(pred_range, gt_range, max_range: float = 80.0):
    """MAE / RMSE over beams where both the sensor and the model returned a hit,
    plus the hit-rate agreement that says whether the model invents or drops
    returns.

    These are **conditioned on recall**: a model that answers half the beams is
    graded on the subset it answered, so they must be read alongside
    ``hit_recall``, never instead of it.  Chamfer is the recall-aware summary.

    (A "recall-matched" variant that scored each model's most confident returns
    down to a common recall was tried and removed: accumulated alpha saturates
    near 1 for most returning beams, so ranking by it is close to arbitrary, and
    the metric reported a model as worse than its own unmatched score.)
    """
    gt_hit = (gt_range > 0.5) & (gt_range < max_range)
    pr_hit = pred_range > 0.5
    both = gt_hit & pr_hit
    out = {
        "hit_recall": (both.sum() / gt_hit.sum().clamp(min=1)).item(),
        "hit_precision": (both.sum() / pr_hit.sum().clamp(min=1)).item(),
    }
    if both.sum() > 0:
        e = pred_range[both] - gt_range[both]
        out["range_mae"] = e.abs().mean().item()
        out["range_rmse"] = e.square().mean().sqrt().item()
        out["range_absrel"] = (e.abs() / gt_range[both]).mean().item()
        out["range_d1"] = (
            torch.maximum(pred_range[both] / gt_range[both],
                          gt_range[both] / pred_range[both]) < 1.25
        ).float().mean().item()
    return out


@torch.no_grad()
def points_to_range_image(points, origin, rot, elev_deg, n_az: int,
                          max_range: float = 80.0, extra=None):
    """Rasterise a measured point cloud onto the beam grid, keeping the nearest
    return per (beam, azimuth) cell -- the reference for range-space metrics.

    ``extra`` (e.g. per-point intensity) is scattered with the same ordering, so
    the attribute belongs to the same return as the range.
    """
    import math

    rel = (points - origin.view(1, 3)) @ rot  # scene -> sensor
    r = rel.norm(dim=-1)
    az = torch.atan2(rel[:, 1], rel[:, 0])
    el = torch.asin((rel[:, 2] / r.clamp(min=1e-6)).clamp(-1 + 1e-6, 1 - 1e-6))

    el_t = torch.tensor([math.radians(e) for e in elev_deg], device=points.device)
    bi = (el.unsqueeze(1) - el_t.unsqueeze(0)).abs().argmin(1)
    ai = (((az + math.pi) / (2 * math.pi)) * n_az).long().clamp(0, n_az - 1)

    B = len(elev_deg)
    img = torch.zeros(B * n_az, device=points.device)
    ok = (r > 0.5) & (r < max_range)
    flat = bi[ok] * n_az + ai[ok]
    rr = r[ok]
    order = torch.argsort(-rr)  # far first so the nearest return wins
    img[flat[order]] = rr[order]
    if extra is None:
        return img.view(B, n_az)
    ex = torch.zeros(B * n_az, device=points.device, dtype=extra.dtype)
    ex[flat[order]] = extra[ok][order]
    return img.view(B, n_az), ex.view(B, n_az)


@torch.no_grad()
def occupancy_iou(pred_pts, gt_pts, bounds, voxel: float = 0.4):
    """IoU / precision / recall of occupied voxels, as in the occupancy
    literature (OccSora, ODG) but derived directly from point clouds."""
    lo = pred_pts.new_tensor(bounds[:3])
    hi = pred_pts.new_tensor(bounds[3:])
    dims = ((hi - lo) / voxel).long() + 1

    def keys(p):
        ijk = ((p - lo) / voxel).floor().long()
        m = ((ijk >= 0) & (ijk < dims)).all(-1)
        ijk = ijk[m]
        return torch.unique((ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2])

    a, b = keys(pred_pts), keys(gt_pts)
    if a.numel() == 0 or b.numel() == 0:
        return {"occ_iou": 0.0, "occ_prec": 0.0, "occ_rec": 0.0}
    inter = torch.isin(a, b).sum().item()
    union = a.numel() + b.numel() - inter
    return {
        "occ_iou": inter / max(union, 1),
        "occ_prec": inter / max(a.numel(), 1),
        "occ_rec": inter / max(b.numel(), 1),
    }


@torch.no_grad()
def _img_metrics(pred2d, gt2d, mask=None, lpips_fn=None):
    """PSNR / SSIM / LPIPS treating a [B,A] sweep image as a single-channel image.

    Values must already be in [0,1].  Cells outside ``mask`` are zeroed in both
    images, so the comparison is over the same support.
    """
    p = pred2d.clamp(0, 1).clone()
    g = gt2d.clamp(0, 1).clone()
    if mask is not None:
        p = p * mask
        g = g * mask
    out = {
        "psnr": psnr(p[None, None], g[None, None]).mean().item(),
        "ssim": ssim(p[None, None], g[None, None]).mean().item(),
    }
    if lpips_fn is not None:
        a = p[None, None].repeat(1, 3, 1, 1) * 2 - 1
        b = g[None, None].repeat(1, 3, 1, 1) * 2 - 1
        out["lpips"] = float(lpips_fn(a, b).mean())
    return out


@torch.no_grad()
def extended_sweep_metrics(pred_range, pred_int, gt_range, gt_int,
                           max_range: float = 80.0, lpips_fn=None):
    """F-score plus range and intensity errors on the synthesised sweep.

    ``pred_int`` and ``gt_int`` are intensities in [0,1].  Scalar errors are
    taken over cells where both sweeps returned, which is the only support on
    which a difference is defined.  The image-style metrics additionally treat
    the whole 32 x 1024 grid as an image, with non-returns zeroed in both.
    """
    hp, hg = pred_range > 0.5, gt_range > 0.5
    both = hp & hg
    out = {}
    tp = int(both.sum())
    rec = tp / max(int(hg.sum()), 1)
    prec = tp / max(int(hp.sum()), 1)
    out["hit_recall"] = rec
    out["hit_precision"] = prec
    out["f_score"] = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    if tp == 0:
        return out

    e = pred_range[both] - gt_range[both]
    out["range_rmse"] = e.square().mean().sqrt().item()
    out["range_medae"] = e.abs().median().item()
    out["range_mae"] = e.abs().mean().item()

    ei = pred_int[both] - gt_int[both]
    out["int_rmse"] = ei.square().mean().sqrt().item()
    out["int_medae"] = ei.abs().median().item()
    out["int_mae"] = ei.abs().mean().item()

    # image-space view of the two sweeps, normalised to [0,1]
    valid = (hp | hg).float()
    for tag, pr, gt in (("rangeimg", pred_range / max_range, gt_range / max_range),
                        ("intimg", pred_int, gt_int)):
        for k, v in _img_metrics(pr, gt, valid, lpips_fn).items():
            out[f"{tag}_{k}"] = v
    return out
