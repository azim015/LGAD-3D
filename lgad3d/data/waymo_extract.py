"""Version 2 — Waymo Open Dataset extraction.

Runs in the **isolated** `.venv-waymo` (TensorFlow + waymo-open-dataset), never
in the training environment: letting pip resolve TensorFlow next to torch is how
the cuDNN shadowing incident in `docs/findings.md` happened.  Output is plain
JPEG + npz + a pickle index with the same schema the nuScenes pipeline uses, so
training needs neither TensorFlow nor the Waymo toolkit.

    .venv-waymo/bin/python -m lgad3d.data.waymo_extract \
        --tfrecords /path/to/*.tfrecord --out /path/to/waymo_extracted

Three Waymo-specific conversions are handled here rather than downstream:

1. **Camera convention.**  Waymo's camera frame is x-forward, y-left, z-up (the
   vehicle convention), whereas the projection in `data/geometry.py` assumes the
   OpenCV convention of z-forward, x-right, y-down.  The extrinsic is converted
   once, here, so nothing downstream has to know.
2. **Beam inclinations are per-frame data, not a datasheet constant.**  The
   64-beam top LiDAR ships its own inclination table in every frame; nuScenes'
   HDL-32E table is fixed and had to be measured.  We store it per sequence.
3. **Intrinsics carry distortion** (k1, k2, p1, p2, k3).  Waymo images are
   already rectified for the pinhole term we use, but the coefficients are
   recorded so a later undistortion pass can use them.

Known limitations, recorded rather than hidden:

* Waymo has **5 cameras and no rear coverage**, so a synthesised 360 deg sweep
  cannot be supported by image evidence behind the vehicle.  `rear_gap_deg`
  in the index states the uncovered azimuth sector.
* Rolling shutter is ignored (Waymo provides per-pixel timing; nuScenes does
  not, and the nuScenes path ignores it too).
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle

import numpy as np

# Waymo camera names, in the order the index stores them.
CAMS = ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"]

# Waymo camera axes (x forward, y left, z up) -> OpenCV (x right, y down, z fwd)
WAYMO_CAM_TO_OPENCV = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


def _lazy_imports():
    import tensorflow as tf
    from waymo_open_dataset import dataset_pb2
    from waymo_open_dataset.utils import frame_utils

    tf.config.set_visible_devices([], "GPU")  # extraction is CPU-only
    return tf, dataset_pb2, frame_utils


def extract_sequence(path, out_root, tf, dataset_pb2, frame_utils,
                     every=1, max_frames=None, jpeg_quality=92):
    """Convert one .tfrecord sequence into images + LiDAR + per-frame records."""
    ds = tf.data.TFRecordDataset(path, compression_type="")
    seq_name = os.path.splitext(os.path.basename(path))[0]
    img_dir = os.path.join(out_root, "images", seq_name)
    lid_dir = os.path.join(out_root, "lidar", seq_name)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lid_dir, exist_ok=True)

    records, inclinations, kept = [], None, 0
    for i, data in enumerate(ds):
        if i % every:
            continue
        if max_frames and kept >= max_frames:
            break
        frame = dataset_pb2.Frame()
        frame.ParseFromString(bytearray(data.numpy()))

        calib = {c.name: c for c in frame.context.camera_calibrations}
        by_name = {im.name: im for im in frame.images}
        veh2glob = np.array(frame.pose.transform, dtype=np.float64).reshape(4, 4)

        entry = {"token": f"{seq_name}:{i}", "scene": seq_name,
                 "timestamp": int(frame.timestamp_micros), "cams": {}}
        ok = True
        for ci, name in enumerate(CAMS, start=1):
            if ci not in by_name or ci not in calib:
                ok = False
                break
            im, cal = by_name[ci], calib[ci]
            rel = os.path.join("images", seq_name, f"{i:06d}_{name}.jpg")
            with open(os.path.join(out_root, rel), "wb") as fh:
                fh.write(im.image)  # already JPEG-encoded in the proto

            fu, fv, cu, cv = cal.intrinsic[0:4]
            K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])
            cam2veh = np.array(cal.extrinsic.transform,
                               dtype=np.float64).reshape(4, 4) @ WAYMO_CAM_TO_OPENCV
            entry["cams"][name] = {
                "path": os.path.join(out_root, rel),
                "timestamp": int(frame.timestamp_micros),
                "K": K,
                "distortion": np.array(cal.intrinsic[4:9], dtype=np.float64),
                "cam2ego": cam2veh,
                "ego2global": veh2glob,
                "width": int(cal.width),
                "height": int(cal.height),
                "sweeps": {"prev": [], "next": []},  # filled in after the loop
            }
        if not ok:
            continue

        # ---- LiDAR: convert range images to a point cloud in the vehicle frame
        rng, cam_proj, seg, top_pose = frame_utils.parse_range_image_and_camera_projection(frame)
        pts, pts_cp = frame_utils.convert_range_image_to_point_cloud(
            frame, rng, cam_proj, top_pose, ri_index=0, keep_polar_features=True)
        # keep_polar_features -> columns are [range, intensity, elongation, x, y, z]
        allp = np.concatenate([p for p in pts], axis=0)
        xyz = allp[:, 3:6].astype(np.float32)
        inten = allp[:, 1].astype(np.float32)
        # Waymo gives no per-return ring id; recover it from the top LiDAR's own
        # inclination table so the beam machinery has the same input as nuScenes.
        top = frame.context.laser_calibrations
        inc = None
        for lc in top:
            if lc.name == 1 and len(lc.beam_inclinations):  # name 1 == TOP
                inc = np.array(lc.beam_inclinations, dtype=np.float64)
        if inc is not None:
            inclinations = inc
            r = np.linalg.norm(xyz, axis=1)
            el = np.arcsin(np.clip(xyz[:, 2] / np.maximum(r, 1e-6), -1, 1))
            ring = np.abs(el[:, None] - inc[None, :]).argmin(1).astype(np.float32)
        else:
            ring = np.zeros(len(xyz), dtype=np.float32)

        lrel = os.path.join("lidar", seq_name, f"{i:06d}.npz")
        np.savez_compressed(os.path.join(out_root, lrel),
                            xyz=xyz, intensity=inten, ring=ring)
        entry["lidar"] = {
            "path": os.path.join(out_root, lrel),
            "timestamp": int(frame.timestamp_micros),
            # Points are already in the vehicle frame, so sensor->ego is identity.
            "sensor2ego": np.eye(4),
            "ego2global": veh2glob,
        }
        entry["lidar_sweeps"] = []
        records.append(entry)
        kept += 1

    # Camera "sweeps" for sweep-rate targets: Waymo runs at 10 Hz with no
    # separate sweep tier, so the neighbouring *frames* play that role.
    for j, e in enumerate(records):
        for name in CAMS:
            for direction, k in (("prev", j - 1), ("next", j + 1)):
                if 0 <= k < len(records):
                    o = records[k]["cams"][name]
                    e["cams"][name]["sweeps"][direction] = [{
                        "path": o["path"], "timestamp": o["timestamp"],
                        "ego2global": o["ego2global"],
                    }]
    return records, inclinations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfrecords", nargs="+", required=True,
                    help="tfrecord files or globs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1,
                    help="keep every Nth frame (Waymo is 10 Hz)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--index-name", default="index_waymo.pkl")
    args = ap.parse_args()

    files = []
    for pat in args.tfrecords:
        files.extend(sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat])
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        raise SystemExit("no tfrecord files matched")

    tf, dataset_pb2, frame_utils = _lazy_imports()
    os.makedirs(args.out, exist_ok=True)

    all_records, incl = [], None
    for n, f in enumerate(files, 1):
        recs, inc = extract_sequence(f, args.out, tf, dataset_pb2, frame_utils,
                                     args.every, args.max_frames)
        all_records.extend(recs)
        incl = inc if inc is not None else incl
        print(f"[{n}/{len(files)}] {os.path.basename(f)}: {len(recs)} frames", flush=True)

    by_scene = {}
    for i, r in enumerate(all_records):
        by_scene.setdefault(r["scene"], []).append(i)
    for v in by_scene.values():
        v.sort(key=lambda i: all_records[i]["timestamp"])

    index = {
        "version": "waymo_open",
        "dataroot": args.out,
        "cams": CAMS,
        "records": all_records,
        "by_scene": by_scene,
        # Per-dataset sensor description the model needs for beam rendering.
        "beam_inclinations_deg": (np.degrees(incl).tolist() if incl is not None else None),
        "rear_gap_deg": 110.0,  # approximate azimuth with no camera coverage
    }
    out = os.path.join(args.out, args.index_name)
    with open(out, "wb") as fh:
        pickle.dump(index, fh, protocol=4)
    print(f"kept {len(all_records)} frames over {len(by_scene)} sequences")
    print(f"beams: {0 if incl is None else len(incl)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
