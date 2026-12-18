"""3D box -> per-pixel object supervision.

The prior we want is the one a human applies without thinking: pixels that
belong to the same object lie at similar depths.  Stated precisely, a pixel on
an object must lie between the near and far faces of that object along its own
ray.  We therefore emit, per pixel, the entry and exit depth of the ray through
the object's 3D box, plus an instance id.  A hinge on that interval cannot
flatten an object the way a single per-object depth target would, because it
says nothing at all about where inside the interval the surface sits.
"""
from __future__ import annotations

import numpy as np

CORNERS = np.array([[1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1],
                    [1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1]], np.float32)


def quat2mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], np.float32)


def boxes_to_ref(b, ref_w2e):
    """Global box records -> (centres, rotations, half-extents) in the ref frame."""
    n = len(b["name"])
    c = (np.concatenate([b["centre"], np.ones((n, 1), np.float32)], 1) @ ref_w2e.T)[:, :3]
    R = np.stack([ref_w2e[:3, :3] @ quat2mat(q) for q in b["quat"]])
    # nuScenes size is (width, length, height); the box's local x is length.
    half = np.stack([b["size"][:, 1], b["size"][:, 0], b["size"][:, 2]], 1) * 0.5
    return c.astype(np.float32), R.astype(np.float32), half.astype(np.float32)


def ray_box_interval(centres, rots, halves, K, ref2cam, H, W, max_depth=80.0):
    """Per-pixel (entry depth, exit depth, instance index) over all boxes.

    Slab test in each box's own frame.  Where boxes overlap on a ray the nearer
    entry wins, which matches what the camera sees.
    """
    dmin = np.zeros((H, W), np.float32)
    dmax = np.zeros((H, W), np.float32)
    iid = np.full((H, W), -1, np.int32)
    if len(centres) == 0:
        return dmin, dmax, iid

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Rc, tc = ref2cam[:3, :3], ref2cam[:3, 3]
    for i in range(len(centres)):
        c_cam = Rc @ centres[i] + tc            # box centre in camera frame
        R_cam = Rc @ rots[i]                    # box axes in camera frame
        h = halves[i]
        # project the corners to bound the pixels worth testing
        cor = (CORNERS * h) @ R_cam.T + c_cam
        if (cor[:, 2] <= 0.3).any():
            continue
        u = fx * cor[:, 0] / cor[:, 2] + cx
        v = fy * cor[:, 1] / cor[:, 2] + cy
        u0, u1 = int(max(np.floor(u.min()), 0)), int(min(np.ceil(u.max()) + 1, W))
        v0, v1 = int(max(np.floor(v.min()), 0)), int(min(np.ceil(v.max()) + 1, H))
        if u1 <= u0 or v1 <= v0:
            continue

        yy, xx = np.mgrid[v0:v1, u0:u1]
        d = np.stack([(xx + 0.5 - cx) / fx, (yy + 0.5 - cy) / fy,
                      np.ones_like(xx, np.float32)], -1).astype(np.float32)
        # into the box frame: origin is the camera centre
        o_b = -(c_cam @ R_cam)                  # camera origin in box coords
        d_b = d @ R_cam                         # ray directions in box coords

        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-h - o_b) / d_b
            t2 = (h - o_b) / d_b
        tnear = np.maximum(np.minimum(t1, t2), 0.0).max(-1)
        tfar = np.maximum(t1, t2).min(-1)
        hit = (tfar > tnear) & (tnear > 0.3) & (tnear < max_depth)
        if not hit.any():
            continue
        # scale from unit-z parameterisation to camera-axis depth
        zscale = d[..., 2] / np.linalg.norm(d, axis=-1)
        ent = tnear * np.linalg.norm(d, axis=-1) * zscale
        ext = tfar * np.linalg.norm(d, axis=-1) * zscale

        sub_min = dmin[v0:v1, u0:u1]
        closer = hit & ((sub_min == 0) | (ent < sub_min))
        if not closer.any():
            continue
        sub_min[closer] = ent[closer]
        dmax[v0:v1, u0:u1][closer] = ext[closer]
        iid[v0:v1, u0:u1][closer] = i
    return dmin, dmax, iid
