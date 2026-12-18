"""Geometry helpers for 3D Gaussians: covariance assembly and EWA projection."""

from __future__ import annotations

import torch


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """[N,4] (w,x,y,z), not necessarily normalised -> [N,3,3]."""
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def build_covariance(scales: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """[N,3],[N,4] -> [N,3,3] covariance ``R S S^T R^T``."""
    R = quat_to_rotmat(quats)
    RS = R * scales.unsqueeze(-2)  # scale the columns of R
    return RS @ RS.transpose(-1, -2)


def build_inv_covariance(scales: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """Inverse covariance, assembled in closed form (no matrix inverse)."""
    R = quat_to_rotmat(quats)
    inv_s = 1.0 / scales.clamp(min=1e-6)
    RSi = R * inv_s.unsqueeze(-2)
    return RSi @ RSi.transpose(-1, -2)


def project_ewa(
    means: torch.Tensor,  # [N,3] in the scene frame
    cov3d: torch.Tensor,  # [N,3,3]
    viewmat: torch.Tensor,  # [4,4] scene -> camera
    K: torch.Tensor,  # [3,3]
    blur: float = 0.3,
):
    """EWA splat projection.

    Returns ``(mean2d [N,2], cov2d [N,2,2], depth [N], valid [N])``.
    """
    R = viewmat[:3, :3]
    t = viewmat[:3, 3]
    p_cam = means @ R.transpose(0, 1) + t
    x, y, z = p_cam.unbind(-1)
    valid = z > 0.05
    # Substitute a harmless depth behind/at the camera.  Those primitives are
    # excluded from binning anyway, but letting 1/z explode would put inf into
    # the graph, and inf * (zero incoming gradient) is NaN in the backward pass.
    zc = torch.where(valid, z, torch.ones_like(z)).clamp(min=0.05)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * x / zc + cx
    v = fy * y / zc + cy
    mean2d = torch.stack([u, v], -1)

    # d(u,v)/d(x,y,z) of the pinhole projection.
    zero = torch.zeros_like(zc)
    J = torch.stack(
        [
            torch.stack([fx / zc, zero, -fx * x / (zc * zc)], -1),
            torch.stack([zero, fy / zc, -fy * y / (zc * zc)], -1),
        ],
        dim=-2,
    )  # [N,2,3]
    M = J @ R.unsqueeze(0)  # [N,2,3]
    cov2d = M @ cov3d @ M.transpose(-1, -2)
    eye = torch.eye(2, device=means.device, dtype=cov2d.dtype)
    cov2d = cov2d + blur * eye
    return mean2d, cov2d, z, valid


def cov2d_to_conic(cov2d: torch.Tensor):
    """Invert ``[N,2,2]`` -> ``(conic [N,3] = (a,b,c), radius [N], ok [N])``."""
    a = cov2d[:, 0, 0]
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1]
    det = a * c - b * b
    ok = det > 1e-8
    inv_det = 1.0 / det.clamp(min=1e-8)
    conic = torch.stack([c * inv_det, -b * inv_det, a * inv_det], -1)

    # 3-sigma radius from the larger eigenvalue of cov2d.  Detached on purpose:
    # it only sizes the tile footprint, and for a circular splat the discriminant
    # is exactly zero, where sqrt' is infinite -- an incoming zero gradient would
    # then become 0 * inf = NaN and poison the whole backward pass.
    with torch.no_grad():
        ad, bd, cd = a.detach(), b.detach(), c.detach()
        detd = (ad * cd - bd * bd).clamp(min=1e-8)
        mid = 0.5 * (ad + cd)
        disc = (mid * mid - detd).clamp(min=0.0).sqrt()
        radius = 3.0 * (mid + disc).clamp(min=1e-8).sqrt()
    return conic, radius, ok
