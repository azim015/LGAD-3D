"""Synthesise a tiny Waymo-format fixture so Version 2 can be tested without data.

Writes exactly what `waymo_extract.py` writes -- JPEG images, LiDAR npz, and a
pickle index -- for a small analytic scene, with the real Waymo rig properties
that the nuScenes path never exercises:

  * 5 cameras and no rear coverage
  * mixed aspect ratios (front 1920x1280, side 1920x886)
  * 64 beams with an explicit inclination table
  * LiDAR points already in the vehicle frame

The scene is a ground plane plus a few walls, and the images are a depth shading
of that same geometry, so projection, patch association and beam assignment are
all self-consistent and can be checked numerically.  It is a plumbing test, not
a photometric one.
"""
from __future__ import annotations

import argparse
import os
import pickle

import cv2
import numpy as np

CAMS = ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"]
# (yaw about vehicle z, size, horizontal fov) roughly matching the Waymo rig
RIG = {
    "FRONT":       (0.0,    (1920, 1280), 50.0),
    "FRONT_LEFT":  (45.0,   (1920, 1280), 50.0),
    "FRONT_RIGHT": (-45.0,  (1920, 1280), 50.0),
    "SIDE_LEFT":   (90.0,   (1920, 886),  50.0),
    "SIDE_RIGHT":  (-90.0,  (1920, 886),  50.0),
}
WAYMO_CAM_TO_OPENCV = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


def rot_z(deg):
    t = np.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
    return m


def scene_depth(origin, dirs):
    """Range to the first hit of {ground plane z=-1.6, four walls} per ray."""
    t = np.full(len(dirs), np.inf)
    # ground plane
    dz = dirs[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = (-1.6 - origin[2]) / dz
    hit = (dz < -1e-6) & (tg > 0)
    t[hit] = np.minimum(t[hit], tg[hit])
    # axis-aligned walls at +-18 m in x and y
    for axis, val in ((0, 18.0), (0, -18.0), (1, 12.0), (1, -12.0)):
        d = dirs[:, axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            tw = (val - origin[axis]) / d
        ok = (np.abs(d) > 1e-6) & (tw > 0)
        p = origin[None, :] + tw[:, None] * dirs
        ok &= (p[:, 2] > -1.6) & (p[:, 2] < 4.0)
        t[ok] = np.minimum(t[ok], tw[ok])
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/waymo_fixture")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--sequences", type=int, default=2)
    ap.add_argument("--beams", type=int, default=64)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    inclinations = np.radians(np.linspace(-17.6, 2.4, args.beams))  # Waymo-like
    records, by_scene, splits = [], {}, {}

    for sq in range(args.sequences):
        seq = f"segment-fixture{sq:03d}_with_camera_labels"
        splits[seq] = "val" if sq else "train"
        os.makedirs(f"{args.out}/images/{seq}", exist_ok=True)
        os.makedirs(f"{args.out}/lidar/{seq}", exist_ok=True)

        for fi in range(args.frames):
            # the vehicle drives forward at 5 m/s, 10 Hz
            veh2glob = np.eye(4)
            veh2glob[0, 3] = 0.5 * fi + 20.0 * sq
            entry = {"token": f"{seq}:{fi}", "scene": seq,
                     "timestamp": 1_000_000 + fi * 100_000, "cams": {}}

            # ---- LiDAR in the vehicle frame
            az = np.linspace(-np.pi, np.pi, 1024, endpoint=False)
            A, I = np.meshgrid(az, inclinations, indexing="ij")
            d = np.stack([np.cos(I) * np.cos(A), np.cos(I) * np.sin(A), np.sin(I)], -1)
            d = d.reshape(-1, 3)
            lidar_origin = np.array([1.4, 0.0, 2.1])
            rng = scene_depth(lidar_origin, d)
            keep = np.isfinite(rng) & (rng < 75.0)
            xyz = (lidar_origin[None, :] + rng[keep, None] * d[keep]).astype(np.float32)
            ring = np.tile(np.arange(args.beams), 1024)[keep].astype(np.float32)
            inten = (0.4 + 0.3 * np.sin(xyz[:, 0] * 0.3)).astype(np.float32)
            lrel = f"lidar/{seq}/{fi:06d}.npz"
            np.savez_compressed(f"{args.out}/{lrel}", xyz=xyz, intensity=inten, ring=ring)
            entry["lidar"] = {"path": f"{args.out}/{lrel}",
                              "timestamp": entry["timestamp"],
                              "sensor2ego": np.eye(4), "ego2global": veh2glob}
            entry["lidar_sweeps"] = []

            # ---- cameras: depth-shaded renders of the same geometry
            for name in CAMS:
                yaw, (W, H), fov = RIG[name]
                f = 0.5 * W / np.tan(np.radians(fov / 2))
                K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])
                cam2veh = rot_z(yaw).copy()
                cam2veh[:3, 3] = [1.5, 0.0, 2.0]
                cam2veh = cam2veh @ WAYMO_CAM_TO_OPENCV

                ys, xs = np.meshgrid(np.arange(0, H, 4), np.arange(0, W, 4), indexing="ij")
                ray = np.stack([(xs - K[0, 2]) / f, (ys - K[1, 2]) / f,
                                np.ones_like(xs, dtype=float)], -1).reshape(-1, 3)
                ray /= np.linalg.norm(ray, axis=1, keepdims=True)
                ray_v = ray @ cam2veh[:3, :3].T
                dep = scene_depth(cam2veh[:3, 3], ray_v).reshape(ys.shape)
                shade = np.clip(1.0 - np.nan_to_num(dep, posinf=80.0) / 60.0, 0, 1)
                img = cv2.resize((shade * 255).astype(np.uint8), (W, H),
                                 interpolation=cv2.INTER_LINEAR)
                img = cv2.applyColorMap(img, cv2.COLORMAP_BONE)
                rel = f"images/{seq}/{fi:06d}_{name}.jpg"
                cv2.imwrite(f"{args.out}/{rel}", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                entry["cams"][name] = {
                    "path": f"{args.out}/{rel}", "timestamp": entry["timestamp"],
                    "K": K, "distortion": np.zeros(5), "cam2ego": cam2veh,
                    "ego2global": veh2glob, "width": W, "height": H,
                    "sweeps": {"prev": [], "next": []},
                }
            records.append(entry)

    # neighbouring frames act as the sweep tier
    for sc in {r["scene"] for r in records}:
        ids = [i for i, r in enumerate(records) if r["scene"] == sc]
        by_scene[sc] = ids
        for pos, i in enumerate(ids):
            for name in CAMS:
                for direction, k in (("prev", pos - 1), ("next", pos + 1)):
                    if 0 <= k < len(ids):
                        o = records[ids[k]]["cams"][name]
                        records[i]["cams"][name]["sweeps"][direction] = [{
                            "path": o["path"], "timestamp": o["timestamp"],
                            "ego2global": o["ego2global"]}]

    index = {"version": "waymo_fixture", "dataroot": args.out, "cams": CAMS,
             "records": records, "by_scene": by_scene, "splits": splits,
             "beam_inclinations_deg": np.degrees(inclinations).tolist(),
             "rear_gap_deg": 110.0}
    out = f"{args.out}/index_waymo.pkl"
    with open(out, "wb") as fh:
        pickle.dump(index, fh, protocol=4)
    print(f"{len(records)} frames, {len(by_scene)} sequences, {args.beams} beams")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
