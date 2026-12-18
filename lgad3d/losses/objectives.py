"""Training objectives (Sec. 4.6, Eq. 10-11).

    L = l_L L_L + l_A L_A + l_D L_D + l_R L_R + l_C L_C + l_G L_G

Unobserved image regions are never treated as empty space or zero depth: every
geometric term is masked by an explicit validity mask.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def robust(x: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Huber, so a few badly-associated returns cannot dominate."""
    a = x.abs()
    return torch.where(a < delta, 0.5 * x * x / delta, a - 0.5 * delta)


def measured_depth_loss(pred_dense, rendered, sparse_d, valid, beta: float = 0.5,
                        w_log: float = 8.0):
    """Eq. 11: compare both the dense head and the rendered depth with the
    measured LiDAR depth, at exactly the projected pixel locations.

    Two terms, deliberately. A metric-space Huber preserves absolute scale,
    which the D-RMSE and LiDAR-range metrics depend on, but on its own it is
    dominated by far returns: a 5 m error at 50 m costs 40x more than a 0.5 m
    error at 5 m, although the second is the larger *relative* error and the
    one that actually moves a splat across the image under a novel viewpoint
    (parallax goes as baseline * delta_d / d^2). The log term restores that
    balance. ``w_log`` is set so the two contribute comparably at the error
    levels this model reaches.
    """
    if valid.sum() == 0:
        return pred_dense.sum() * 0.0

    def term(p, g):
        return (
            robust(p - g, 1.0).mean()
            + w_log * robust(torch.log(p.clamp(min=1e-3)) - torch.log(g), 0.1).mean()
        )

    gt = sparse_d[valid]
    l = term(pred_dense[valid], gt)
    if rendered is not None:
        r = rendered[valid]
        ok = r > 1e-3  # pixels the splats actually covered
        if ok.any():
            l = l + beta * term(r[ok], gt[ok])
    return l


def dense_guidance_loss(student_d, teacher_d, teacher_conf, thresh: float = 0.3):
    """L_D: follow the teacher only where the teacher is confident.

    Targets are *estimated*, not measured, and stay distinguishable from L_L.
    """
    w = (teacher_conf.detach() > thresh).float() * teacher_conf.detach()
    if w.sum() < 1:
        return student_d.sum() * 0.0
    sd = torch.log(student_d.clamp(min=1e-3))
    td = torch.log(teacher_d.detach().clamp(min=1e-3))
    return (w * robust(sd - td, 0.2)).sum() / w.sum()


def sky_depth_loss(depth, sky_mask, far: float = 70.0):
    """Push depth toward the far field where the geometry says "empty sky".

    Nothing else constrains those pixels -- LiDAR never returns there -- so the
    model settles them around 10 m, and over a 0.5 s baseline that produces the
    large streaked parallax that dominates the novel-view failure cases.  The
    target sits below the far bound at which the scene builder drops a point, so
    sky stays a (nearly static) Gaussian rather than becoming a hole: deleting
    it and letting the coarse environment map show through measured worse.
    """
    if sky_mask.sum() == 0:
        return depth.sum() * 0.0
    d = depth[sky_mask].clamp(min=1e-3)
    return robust(torch.log(d) - math.log(far), 0.2).mean()


def confidence_loss(conf, pred_d, gt_d, valid):
    """Keep confidence calibrated against the actual depth error, so uncertainty
    cannot be used to silence difficult samples."""
    if valid.sum() == 0:
        return conf.sum() * 0.0
    err = (pred_d[valid] - gt_d[valid]).abs().detach()
    target = torch.exp(-err / 2.0)
    return F.binary_cross_entropy(conf[valid].clamp(1e-4, 1 - 1e-4), target)


def ssim(x, y, win: int = 11, c1: float = 0.01**2, c2: float = 0.03**2):
    pad = win // 2
    mu_x = F.avg_pool2d(x, win, 1, pad)
    mu_y = F.avg_pool2d(y, win, 1, pad)
    sx = F.avg_pool2d(x * x, win, 1, pad) - mu_x * mu_x
    sy = F.avg_pool2d(y * y, win, 1, pad) - mu_y * mu_y
    sxy = F.avg_pool2d(x * y, win, 1, pad) - mu_x * mu_y
    n = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    d = (mu_x**2 + mu_y**2 + c1) * (sx + sy + c2)
    return (n / d).clamp(0, 1)


class RenderLoss(nn.Module):
    """L_R: L1 + (1 - SSIM) + a perceptual term on real target views."""

    def __init__(self, w_l1=1.0, w_ssim=0.2, w_lpips=0.05, lpips_net="vgg"):
        super().__init__()
        self.w_l1, self.w_ssim, self.w_lpips = w_l1, w_ssim, w_lpips
        self.lpips = None
        if w_lpips > 0:
            import lpips as _l

            self.lpips = _l.LPIPS(net=lpips_net)
            for p in self.lpips.parameters():
                p.requires_grad_(False)

    def forward(self, pred, gt):
        l1 = (pred - gt).abs().mean()
        s = 1.0 - ssim(pred, gt).mean()
        out = self.w_l1 * l1 + self.w_ssim * s
        parts = {"l1": l1.detach(), "ssim": s.detach()}
        if self.lpips is not None:
            p = self.lpips(pred.clamp(0, 1) * 2 - 1, gt * 2 - 1).mean()
            out = out + self.w_lpips * p
            parts["lpips"] = p.detach()
        return out, parts


def coverage_loss(alpha, valid):
    """Penalise missing opaque surface where LiDAR measured a return, so the
    model cannot dodge the depth constraints by emitting negligible opacity."""
    if valid.sum() == 0:
        return alpha.sum() * 0.0
    return (1.0 - alpha[valid].clamp(0, 1)).mean()


def cross_view_consistency(points, conf, ref2cam, K, depth, H, W, max_pairs=4):
    """L_C: a point predicted by one camera must not float in front of the
    surface another camera sees at the same pixel."""
    V = points.shape[0]
    if V < 2:
        return points.sum() * 0.0
    total, n = points.sum() * 0.0, 0
    for i in range(V):
        j = (i + 1) % V
        p = points[i].reshape(-1, 3)
        w = conf[i].reshape(-1)
        sel = torch.randperm(p.shape[0], device=p.device)[:4096]
        p, w = p[sel], w[sel]
        pc = p @ ref2cam[j][:3, :3].T + ref2cam[j][:3, 3]
        z = pc[:, 2]
        m = z > 1.0
        if m.sum() < 16:
            continue
        u = K[j][0, 0] * pc[m, 0] / z[m] + K[j][0, 2]
        v = K[j][1, 1] * pc[m, 1] / z[m] + K[j][1, 2]
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if inside.sum() < 16:
            continue
        gu = (u[inside] / (W - 1) * 2 - 1).view(1, 1, -1, 1)
        gv = (v[inside] / (H - 1) * 2 - 1).view(1, 1, -1, 1)
        dj = F.grid_sample(
            depth[j : j + 1], torch.cat([gu, gv], -1).permute(0, 1, 2, 3),
            align_corners=True, padding_mode="border",
        ).view(-1)
        zi = z[m][inside]
        # Only penalise geometry that floats in front of the other view.
        viol = (dj - zi).clamp(min=0.0)
        total = total + (w[m][inside] * robust(viol, 1.0)).mean()
        n += 1
        if n >= max_pairs:
            break
    return total / max(n, 1)


def lidar_synthesis_loss(pred_range, pred_alpha, gt_range, max_range: float = 80.0,
                         w_hit: float = 0.2, split: bool = False):
    """Supervise the synthesised sweep directly in range space.

    Range error is only defined where the sensor actually returned, so the
    range term is masked by the measured hits; a separate occupancy term
    teaches the model where a beam should and should not return at all, which
    is what stops it inventing surfaces in empty sky.
    """
    gt_hit = (gt_range > 0.5) & (gt_range < max_range)
    occ = F.binary_cross_entropy(
        pred_alpha.clamp(1e-4, 1 - 1e-4), gt_hit.float()
    )
    if gt_hit.sum() == 0:
        rng = pred_range.sum() * 0.0
    else:
        # Compare in log-range: a 1 m error at 5 m matters far more than at 60 m.
        pr = pred_range[gt_hit].clamp(min=0.5)
        gt = gt_range[gt_hit]
        rng = robust(torch.log(pr) - torch.log(gt), 0.2).mean()
    if split:
        # Returned separately so the two can be weighted independently: the
        # occupancy term supervises the same alpha the rasteriser consumes,
        # while the range term does not, and T5 shows the group as a whole
        # costs 2.8 dB without identifying which member is responsible.
        return rng, occ
    return rng + w_hit * occ, occ.detach()


def lidar_intensity_loss(pred_feat, gt_intensity, gt_range, max_range: float = 80.0):
    """Supervise the synthesised sweep's intensity channel where the sensor
    actually returned.  Without this the intensity head is unconstrained and the
    synthesised sweep carries a meaningless fourth channel."""
    hit = (gt_range > 0.5) & (gt_range < max_range)
    if hit.sum() == 0 or pred_feat is None:
        return gt_range.sum() * 0.0
    return (pred_feat[..., 0][hit] - gt_intensity[hit]).abs().mean()


def encoder_distill_loss(student_feat, teacher_feat, support, conf):
    """Distil the teacher's LiDAR-fused encoder features into the student's encoder.

    Our `L_A` (Eq. 7) matches the two branches' *attention maps*, and T9 shows
    it succeeds at that (KL 5.25 -> 1.64) while leaving student depth unchanged
    (0.320 vs 0.322): the signal is absorbed before it reaches the dense head.
    Fin3R reports the same division of labour from the other side -- decoder
    matches views, encoder carries geometry -- and distils into the encoder
    alone.  This is that target, applied where the teacher first becomes
    LiDAR-informed.

    Weighted by LiDAR support and teacher confidence, both detached, so the
    student cannot escape supervision by lowering either.
    """
    if student_feat is None or teacher_feat is None:
        return None
    t = teacher_feat.detach()
    w = (support * conf.detach()).unsqueeze(-1)
    if w.sum() < 1e-6:
        return student_feat.sum() * 0.0
    # Cosine rather than L2: the two encoders are separately parameterised, so
    # matching direction is meaningful while matching magnitude is not.
    cos = F.cosine_similarity(student_feat, t, dim=-1).unsqueeze(-1)
    return ((1.0 - cos) * w).sum() / w.sum().clamp(min=1e-6)


def transparency_loss(distortion, alpha, min_alpha: float = 0.3):
    """Penalise opacity accumulated over many semi-transparent layers.

    3DGS optimises alpha-composited colour against a photometric loss with no
    explicit constraint on *surface* opacity, so it can satisfy the image while
    assigning partial transparency to what should be an opaque surface.  T11
    measured exactly that here: median primitive opacity 0.19 against 0.80,
    with accumulated alpha essentially unchanged.  The ray-concentration term
    is zero when one primitive absorbs the ray and grows with the spread, so
    penalising it asks for the same colour from a sharper surface.

    Restricted to rays that actually hit something: empty sky has no surface to
    concentrate and should not be pushed to invent one.
    """
    if distortion is None:
        return None
    m = alpha > min_alpha
    if m.sum() == 0:
        return distortion.sum() * 0.0
    return distortion[m].mean()


def gaussian_regularization(g, w_scale=1.0, w_offset=1.0, w_opacity=0.01):
    """L_G: keep offsets short, splats small, and opacity from collapsing."""
    s = g.scales
    big = (s.max(-1).values - 0.6).clamp(min=0).mean()
    aniso = (s.max(-1).values / s.min(-1).values.clamp(min=1e-6) - 6.0).clamp(min=0).mean()
    op = g.opacity
    sparse = (op * (1 - op)).mean()
    return w_scale * (big + 0.1 * aniso) + w_opacity * sparse


def objectness_loss(logit, obj_id):
    """BCE of predicted objectness against the projected 3D box footprint."""
    tgt = (obj_id >= 0).float()
    if tgt.numel() == 0:
        return logit.sum() * 0.0
    # boxes cover ~4% of pixels; reweight so the positive class is not drowned
    pos = tgt.mean().clamp(1e-4, 1 - 1e-4)
    w = torch.where(tgt > 0, (1 - pos) / pos, torch.ones_like(tgt))
    return F.binary_cross_entropy_with_logits(logit, tgt, weight=w)


def instance_embedding_loss(emb, obj_id, dv: float = 0.3, dd: float = 1.2,
                            max_inst: int = 24):
    """Discriminative loss: pull an instance together, push instances apart."""
    B = emb.shape[0]
    E = emb.shape[1]
    pull = push = 0.0
    n = 0
    for b in range(B):
        ids = obj_id[b].reshape(-1)
        e = emb[b].reshape(E, -1)
        uniq = torch.unique(ids[ids >= 0])
        if uniq.numel() == 0:
            continue
        uniq = uniq[:max_inst]
        means = []
        for i in uniq:
            m = ids == i
            if int(m.sum()) < 8:
                continue
            mu = e[:, m].mean(1)
            means.append(mu)
            # pull: anything beyond dv from its own mean
            d = (e[:, m] - mu[:, None]).norm(dim=0)
            pull = pull + F.relu(d - dv).pow(2).mean()
            n += 1
        if len(means) > 1:
            M = torch.stack(means)                       # [I,E]
            D = torch.cdist(M, M) + torch.eye(len(M), device=M.device) * 1e3
            push = push + F.relu(2 * dd - D).pow(2).mean()
    if n == 0:
        return emb.sum() * 0.0
    return pull / n + push / max(B, 1)


def object_depth_loss(depth, obj_dmin, obj_dmax, obj_id, trunc: float = 3.0,
                      margin: float = 0.25):
    """Keep a pixel's depth inside the depth interval of the object it lies on.

    A 3D bounding box projects to a region that also contains background: only
    about 63% of measured returns inside a projected hull actually fall within
    the box's depth range.  A plain hinge would therefore drag genuine
    background forward onto the object.  We truncate it instead, so a pixel
    whose depth is far outside the interval is treated as not belonging to the
    object and contributes nothing.
    """
    m = obj_id >= 0
    if not bool(m.any()):
        return depth.sum() * 0.0
    d = depth[m]
    lo = obj_dmin[m] - margin
    hi = obj_dmax[m] + margin
    pen = F.relu(lo - d) + F.relu(d - hi)
    keep = pen < trunc
    if not bool(keep.any()):
        return depth.sum() * 0.0
    return pen[keep].mean()


# ---------------------------------------------------------------------------
# Frequency-matched supervision (SIG, ICLR 2026).
#
# SIG observes that supervising Gaussians initialised from sparse points with
# full-frequency images "induces uncontrolled densification and redundant
# primitives".  A feed-forward model cannot densify, but the same mismatch
# still does harm: a high-frequency gradient in a region the representation
# cannot resolve has to go somewhere, and it goes into moving Gaussians that
# were already in roughly the right place.  That is the far-field smearing we
# measure, and our scaffold statistics say why -- the median voxel is formed
# from a single observation while the near field is seen fifty times.
#
# We therefore low-pass *both* the render and its target by an amount set by
# how well-supported that pixel is.  Blurring only the target would ask the
# model to produce a blurry image; blurring both simply withholds a gradient
# the representation could not have satisfied.
# ---------------------------------------------------------------------------

def _blur3(x):
    """One level of 5-tap separable Gaussian blur, channels independent."""
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x.device, dtype=x.dtype)
    k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect"),
                 k.view(1, 1, 1, 5).expand(C, 1, 1, 5), groups=C)
    x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="reflect"),
                 k.view(1, 1, 5, 1).expand(C, 1, 5, 1), groups=C)
    return x


def frequency_matched(pred, tgt, support, levels: int = 3, strength: float = 1.0):
    """Low-pass a render/target pair per pixel according to local support.

    ``support`` is in [0,1]: 1 where the representation is dense and the full
    image frequency is fair supervision, 0 where it is sparse.  Returns the
    matched pair, blended across a blur pyramid so the cutoff varies smoothly.
    """
    lp, lt = [pred], [tgt]
    for _ in range(levels - 1):
        lp.append(_blur3(lp[-1]))
        lt.append(_blur3(lt[-1]))
    lvl = ((1.0 - support).clamp(0, 1) * strength * (levels - 1))
    lo = lvl.floor().clamp(0, levels - 1)
    w = (lvl - lo).unsqueeze(1)
    lo = lo.long()
    P = torch.stack(lp, 0)
    T = torch.stack(lt, 0)
    idx = lo.unsqueeze(0).unsqueeze(2)                       # [1,B,1,H,W]
    g = lambda S, i: torch.gather(
        S, 0, i.expand(1, -1, S.shape[2], -1, -1)).squeeze(0)
    hi = (lo + 1).clamp(max=levels - 1).unsqueeze(0).unsqueeze(2)
    p = g(P, idx) * (1 - w) + g(P, hi) * w
    t = g(T, idx) * (1 - w) + g(T, hi) * w
    return p, t


def depth_support(depth, near: float = 8.0, far: float = 60.0):
    """Crude but measured proxy: observation count falls off with range.

    Our scaffold statistics show the near field is formed from many views and
    the far field from one, so depth stands in for support without needing the
    voxel counts at render time.
    """
    d = depth.squeeze(1) if depth.dim() == 4 else depth
    return (1.0 - (d - near) / (far - near)).clamp(0.0, 1.0)
