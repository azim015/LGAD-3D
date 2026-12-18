"""Sensor synchronisation and the point -> pixel -> patch -> beam association.

Implements Sec. 4.1-4.2 of the method: LiDAR returns are motion-compensated into
each camera's exposure frame (Eq. 1), projected with the calibrated pinhole model
(Eq. 2), assigned to a ViT patch (Eq. 3), and tagged with the physical beam
(ring) they came from, so every image patch carries the set of LiDAR beams that
cross it.
"""

from __future__ import annotations

import numpy as np

# Velodyne HDL-32E beam elevations in degrees, **indexed by the ring id that
# nuScenes stores in the 5th field of LIDAR_TOP**.
#
# Measured from the data (median elevation of each ring id over several scenes),
# not taken from the datasheet.  The datasheet lists the beams from +10.67 deg
# downwards, but nuScenes' ring 0 is the *bottom* beam -- the ordering is
# reversed.  Assuming the datasheet order silently flips every beam index and
# makes any pixel-to-beam comparison meaningless while leaving range metrics
# looking fine, because those use the same table on both sides.
HDL32E_ELEV_DEG = np.array([
     -30.62,  -29.32,  -28.00,  -26.66,
     -25.33,  -24.03,  -22.83,  -21.61,
     -20.09,  -18.75,  -17.39,  -16.03,
     -14.71,  -13.38,  -12.05,  -10.71,
      -9.36,   -8.02,   -6.68,   -5.34,
      -4.01,   -2.68,   -1.34,   -0.01,
       1.32,    2.66,    3.99,    5.33,
       6.67,    8.00,    9.33,   10.66,
], dtype=np.float32)


def load_lidar(path: str) -> np.ndarray:
    """nuScenes LIDAR_TOP binary -> [N,5] = x, y, z, intensity, ring index."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)


def lidar_to_cam(
    pts: np.ndarray,  # [N,3] in the LiDAR sensor frame
    lidar_sensor2ego: np.ndarray,
    lidar_ego2global: np.ndarray,
    cam_ego2global: np.ndarray,
    cam2ego: np.ndarray,
) -> np.ndarray:
    """Eq. 1: ``T_{C<-E} T_{E(tI)<-W} T_{W<-E(tL)} T_{E<-L} p``.

    The two distinct ego poses are what compensates ego motion between the LiDAR
    sweep time and the camera exposure time.
    """
    T = (
        np.linalg.inv(cam2ego)
        @ np.linalg.inv(cam_ego2global)
        @ lidar_ego2global
        @ lidar_sensor2ego
    )
    h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)], 1)
    return (h @ T.T)[:, :3]


def project(
    p_cam: np.ndarray,  # [N,3]
    K: np.ndarray,  # [3,3] for the *processed* image
    width: int,
    height: int,
    min_depth: float = 0.8,
    max_depth: float = 90.0,
):
    """Eq. 2 plus the in-front / in-image validity test."""
    z = p_cam[:, 2]
    ok = (z > min_depth) & (z < max_depth)
    zc = np.where(ok, z, 1.0)
    u = K[0, 0] * p_cam[:, 0] / zc + K[0, 2]
    v = K[1, 1] * p_cam[:, 1] / zc + K[1, 2]
    ok &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return u, v, z, ok


def adjust_intrinsics(K: np.ndarray, scale: float, crop_top: float, crop_left: float):
    """Fold the resize + crop of the input pipeline into the intrinsics."""
    K = K.copy()
    K[0, 0] *= scale
    K[1, 1] *= scale
    K[0, 2] = K[0, 2] * scale - crop_left
    K[1, 2] = K[1, 2] * scale - crop_top
    return K


def zbuffer_depth_map(u, v, z, h: int, w: int, extra=None):
    """Sparse depth map keeping the nearest return at each pixel.

    ``extra`` (e.g. the ring index) is scattered with the same ordering, so the
    per-pixel attribute belongs to the same return as the per-pixel depth.
    """
    depth = np.zeros((h, w), dtype=np.float32)
    ui = np.clip(u.astype(np.int32), 0, w - 1)
    vi = np.clip(v.astype(np.int32), 0, h - 1)
    flat = vi * w + ui
    order = np.argsort(-z)  # far first, so nearest wins the final write
    np.put(depth, flat[order], z[order])
    if extra is None:
        return depth, depth > 0
    ex = np.zeros((h, w), dtype=extra.dtype)
    np.put(ex, flat[order], extra[order])
    return depth, depth > 0, ex


def build_patch_records(
    u, v, z, intensity, ring, patch: int, w: int, nc: int, max_per_patch: int
):
    """Eq. 3 + the padded per-patch point sets ``S(v, k)`` of Eq. 4.

    Returns
    -------
    feats : [n_patches, M, 6] = (du, dv, depth, intensity, elevation, timing conf)
    rings : [n_patches, M] int16 beam id
    mask  : [n_patches, M] bool
    """
    c = np.floor(u / patch).astype(np.int64)
    r = np.floor(v / patch).astype(np.int64)
    k = r * nc + c  # flattened patch index

    # Keep the nearest `max_per_patch` returns of each patch: sort by (patch, depth)
    # and take the first M of every run.
    order = np.lexsort((z, k))
    k_s = k[order]
    starts = np.searchsorted(k_s, k_s, side="left")
    rank = np.arange(k_s.size) - starts
    keep = rank < max_per_patch
    sel = order[keep]
    k_sel, rank_sel = k_s[keep], rank[keep]

    n_patches = int(nc * (np.max(r) + 1)) if k.size else 0
    return sel, k_sel, rank_sel
