"""Build a compact, devkit-free index of the locally available nuScenes keyframes.

The nuScenes devkit needs ~2.5 GB of JSON and a minute to load; the training loop
should not pay that.  This script runs it once and writes a pickle holding, per
keyframe sample, everything the dataloader needs:

  * absolute paths for the 6 surround cameras and LIDAR_TOP
  * camera intrinsics, camera->ego extrinsics, ego->global poses (per sensor,
    at that sensor's own timestamp, so we can motion-compensate)
  * sensor timestamps
  * scene membership and temporal neighbours (prev/next keyframe)

Only samples whose files all exist on disk are kept, because the machine holds a
subset of the trainval blobs.
"""

from __future__ import annotations

import argparse
import os
import pickle
from collections import defaultdict

import numpy as np

CAMS = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]
LIDAR = "LIDAR_TOP"


def quat_to_rot(q) -> np.ndarray:
    """nuScenes stores rotations as [w, x, y, z]."""
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ]
    )


def rt_to_mat(rot_q, trans) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_rot(rot_q)
    m[:3, 3] = np.asarray(trans, dtype=np.float64)
    return m


def build(dataroot: str, version: str, out: str, n_sweeps: int = 5,
          n_cam_sweeps: int = 2) -> None:
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=True)

    scene_of_sample = {}
    for scene in nusc.scene:
        tok = scene["first_sample_token"]
        while tok:
            scene_of_sample[tok] = scene["name"]
            tok = nusc.get("sample", tok)["next"]

    records = []
    skipped = 0
    for sample in nusc.sample:
        entry = {
            "token": sample["token"],
            "scene": scene_of_sample.get(sample["token"], "unknown"),
            "timestamp": sample["timestamp"],
            "prev": sample["prev"],
            "next": sample["next"],
            "cams": {},
        }
        ok = True

        for cam in CAMS:
            sd = nusc.get("sample_data", sample["data"][cam])
            path = os.path.join(dataroot, sd["filename"])
            if not os.path.isfile(path):
                ok = False
                break
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            # Neighbouring *camera sweeps* (~12 Hz).  The published nuScenes
            # protocol bins at ~10 Hz, i.e. at sweep rate, not at the 2 Hz
            # keyframe rate -- its novel views are ~0.1 s from the input rather
            # than 0.5 s, which is a very different amount of ego motion.
            # Intrinsics and cam->ego are shared with the keyframe; only the
            # ego pose and the file differ.
            cam_sweeps = {}
            for direction in ("prev", "next"):
                lst, cur = [], sd
                for _ in range(n_cam_sweeps):
                    tok = cur[direction]
                    if not tok:
                        break
                    cur = nusc.get("sample_data", tok)
                    pth = os.path.join(dataroot, cur["filename"])
                    if not os.path.isfile(pth):
                        break
                    ep_s = nusc.get("ego_pose", cur["ego_pose_token"])
                    lst.append({
                        "path": pth,
                        "timestamp": cur["timestamp"],
                        "ego2global": rt_to_mat(ep_s["rotation"], ep_s["translation"]),
                    })
                cam_sweeps[direction] = lst
            entry["cams"][cam] = {
                "sweeps": cam_sweeps,
                "path": path,
                "timestamp": sd["timestamp"],
                "K": np.asarray(cs["camera_intrinsic"], dtype=np.float64),
                "cam2ego": rt_to_mat(cs["rotation"], cs["translation"]),
                "ego2global": rt_to_mat(ep["rotation"], ep["translation"]),
                "width": sd["width"],
                "height": sd["height"],
            }
        if not ok:
            skipped += 1
            continue

        sd = nusc.get("sample_data", sample["data"][LIDAR])
        lpath = os.path.join(dataroot, sd["filename"])
        if not os.path.isfile(lpath):
            skipped += 1
            continue
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        entry["lidar"] = {
            "path": lpath,
            "timestamp": sd["timestamp"],
            "sensor2ego": rt_to_mat(cs["rotation"], cs["translation"]),
            "ego2global": rt_to_mat(ep["rotation"], ep["translation"]),
        }

        # Non-keyframe LiDAR sweeps around the keyframe densify supervision.
        sweeps = []
        cur = sd
        for _ in range(n_sweeps):
            if not cur["prev"]:
                break
            cur = nusc.get("sample_data", cur["prev"])
            p = os.path.join(dataroot, cur["filename"])
            if not os.path.isfile(p):
                break
            cs_s = nusc.get("calibrated_sensor", cur["calibrated_sensor_token"])
            ep_s = nusc.get("ego_pose", cur["ego_pose_token"])
            sweeps.append(
                {
                    "path": p,
                    "timestamp": cur["timestamp"],
                    "sensor2ego": rt_to_mat(cs_s["rotation"], cs_s["translation"]),
                    "ego2global": rt_to_mat(ep_s["rotation"], ep_s["translation"]),
                }
            )
        entry["lidar_sweeps"] = sweeps
        records.append(entry)

    by_scene = defaultdict(list)
    for i, r in enumerate(records):
        by_scene[r["scene"]].append(i)
    for idxs in by_scene.values():
        idxs.sort(key=lambda i: records[i]["timestamp"])

    index = {
        "version": version,
        "dataroot": dataroot,
        "cams": CAMS,
        "records": records,
        "by_scene": {k: v for k, v in by_scene.items()},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(index, f, protocol=4)

    print(f"kept {len(records)} samples over {len(by_scene)} scenes (skipped {skipped})")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sweeps", type=int, default=5)
    ap.add_argument("--n-cam-sweeps", type=int, default=2)
    args = ap.parse_args()
    build(args.dataroot, args.version, args.out, args.n_sweeps, args.n_cam_sweeps)
