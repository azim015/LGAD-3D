"""Cache nuScenes 3D boxes for the keyframes in our index.

Only the samples we actually train on are kept, and only categories with a
meaningful depth extent.  Output is a dict  sample_token -> arrays.
"""
from __future__ import annotations
import json, pickle, sys
import numpy as np

ROOT = "/home/arezaei/datasets/nuscenes_trainval/v1.0-trainval"
# Classes worth grouping depth over. Cones and barriers are small enough that
# per-pixel depth is already fine, and they dominate by count.
KEEP = ("vehicle.car", "vehicle.truck", "vehicle.bus", "vehicle.trailer",
        "vehicle.construction", "vehicle.emergency", "vehicle.motorcycle",
        "vehicle.bicycle", "human.pedestrian")
MIN_LIDAR_PTS = 10


def main(index="cache/index_full_sw.pkl", out="cache/boxes.pkl"):
    idx = pickle.load(open(index, "rb"))
    want = {r["token"] for r in idx["records"]}
    print(f"{len(want)} keyframes in the index")

    cat = {c["token"]: c["name"] for c in json.load(open(f"{ROOT}/category.json"))}
    inst = {i["token"]: cat[i["category_token"]]
            for i in json.load(open(f"{ROOT}/instance.json"))}
    print("loading sample_annotation.json (556 MB)...", flush=True)
    ann = json.load(open(f"{ROOT}/sample_annotation.json"))

    by_sample: dict[str, list] = {}
    kept = skipped_cls = skipped_pts = 0
    for a in ann:
        st = a["sample_token"]
        if st not in want:
            continue
        name = inst[a["instance_token"]]
        if not name.startswith(KEEP):
            skipped_cls += 1
            continue
        if a["num_lidar_pts"] < MIN_LIDAR_PTS:
            skipped_pts += 1
            continue
        by_sample.setdefault(st, []).append(
            (a["translation"], a["size"], a["rotation"],
             a["instance_token"], name, a["num_lidar_pts"]))
        kept += 1

    packed = {}
    for st, rows in by_sample.items():
        packed[st] = {
            "centre": np.asarray([r[0] for r in rows], np.float32),      # global xyz
            "size": np.asarray([r[1] for r in rows], np.float32),        # w,l,h
            "quat": np.asarray([r[2] for r in rows], np.float32),        # wxyz
            "instance": [r[3] for r in rows],
            "name": [r[4] for r in rows],
            "n_pts": np.asarray([r[5] for r in rows], np.int32),
        }
    pickle.dump(packed, open(out, "wb"))
    n = sum(len(v["name"]) for v in packed.values())
    print(f"kept {kept} boxes over {len(packed)} samples "
          f"(mean {n/max(len(packed),1):.1f}/sample)")
    print(f"skipped: {skipped_cls} by class, {skipped_pts} by point count")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
