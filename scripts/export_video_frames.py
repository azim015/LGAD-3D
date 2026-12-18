"""Export consecutive frames as four aligned image sequences, for video.

  rgb_gt/      the real front-camera image
  rgb_pred/    the same view rendered from the predicted Gaussian scene
  lidar_gt/    the measured LiDAR sweep, projected into that same camera
  lidar_pred/  the synthesised sweep, projected identically

All four share one viewpoint and one resolution, so they can be stacked or
tiled without further alignment.  Everything is taken at the centre keyframe,
so the four streams are simultaneous; the RGB pair is therefore a
reconstruction rather than a novel view.  Pass --nvs to render the t+1 view
instead, at the cost of the LiDAR pair sitting one frame earlier.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, os, sys
import cv2
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("qp", "scripts/make_qualitative_panel.py")
qp = importlib.util.module_from_spec(spec); sys.modules["qp"] = qp
spec.loader.exec_module(qp)
from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate

CAM_FRONT = 0
FOLDERS = ("rgb_gt", "rgb_pred", "lidar_gt", "lidar_pred")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp/lgad_v6_nocrutch/last.pth")
    ap.add_argument("--out", default="exports/video")
    ap.add_argument("--frames", type=int, default=304)
    ap.add_argument("--start-scene", type=int, default=0)
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="explicit scene names, in order; overrides --start-scene")
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--scale", type=int, default=2, help="upscale factor for video")
    ap.add_argument("--lidar-view", choices=("camera", "bev"), default="camera")
    ap.add_argument("--bev-range", type=float, default=40.0)
    ap.add_argument("--nvs", action="store_true",
                    help="render the t+1 view instead of the input view")
    args = ap.parse_args()

    dev = "cuda"
    model, cfg = qp.load_model(args.ckpt, dev)
    cfg["data"]["boxes_path"] = "cache/boxes.pkl"
    ds = NuScenesBins(DataCfg(**cfg["data"], split="val"))

    # whole scenes in order, so motion is continuous inside each clip
    order, seen = [], []
    for i, (ci, _) in enumerate(ds.items):
        s = ds.records[ci]["scene"]
        if s not in seen:
            seen.append(s)
        order.append((i, s))
    if args.scenes:
        missing = [x for x in args.scenes if x not in seen]
        if missing:
            raise SystemExit(f"not in the val split: {missing}")
        rank = {s: k for k, s in enumerate(args.scenes)}
        pick = sorted([(i, s) for i, s in order if s in rank],
                      key=lambda t: (rank[t[1]], t[0]))[: args.frames]
    else:
        scenes = seen[args.start_scene:]
        pick = [(i, s) for i, s in order if s in scenes][: args.frames]
    print(f"{len(pick)} frames over {len(set(s for _, s in pick))} scenes")

    for f in FOLDERS:
        os.makedirs(f"{args.out}/{f}", exist_ok=True)
    H, W = cfg["data"]["height"], cfg["data"]["width"]
    S = args.scale
    rows = []
    V = 6

    for n, (idx, scene) in enumerate(pick):
        b = collate([ds[idx]])
        for k, v in b.items():
            if isinstance(v, torch.Tensor):
                b[k] = v.to(dev)
        lidar = b["lidar_ref"][0].to(dev)
        with torch.no_grad():
            o = model(b, want_teacher=False, render=True, topk=args.topk)
            g = o["scenes"][0]
            lidT = b.get("lidar_T_calib", b["lidar_T"])[0]
            bo, dirs_s, origin, R = model.render_lidar(g, lidT, n_az=1024)

        tgt = V + CAM_FRONT if args.nvs else CAM_FRONT
        gt_rgb = qp.to_bgr(b["tgt_image"][0, tgt])
        pr_rgb = qp.to_bgr(o["render_rgb"][0, tgt].clamp(0, 1))

        hit = bo.range_img > 0.5
        pred_pts = (origin.view(1, 3) + bo.range_img[hit].unsqueeze(-1)
                    * (dirs_s[hit] @ R.transpose(0, 1))).cpu().numpy()
        meas_pts = lidar[:, :3].cpu().numpy()

        if args.lidar_view == "camera":
            K = b["K"][0, CAM_FRONT].cpu().numpy()
            c2r = b["cam2ref"][0, CAM_FRONT].cpu().numpy()
            gt_l = qp.project_to_cam(meas_pts, K, c2r, H, W, dot=2)
            pr_l = qp.project_to_cam(pred_pts, K, c2r, H, W, dot=2)
        else:
            r = args.bev_range
            bnd = (-r, -r, -5.0, r, r, 11.0)
            gt_l = qp.bev_rect(meas_pts, bnd, W, H, dot=2)
            pr_l = qp.bev_rect(pred_pts, bnd, W, H, dot=2)

        for name, img in (("rgb_gt", gt_rgb), ("rgb_pred", pr_rgb),
                          ("lidar_gt", gt_l), ("lidar_pred", pr_l)):
            if S != 1:
                img = cv2.resize(img, (W * S, H * S),
                                 interpolation=cv2.INTER_CUBIC if "rgb" in name
                                 else cv2.INTER_NEAREST)
            cv2.imwrite(f"{args.out}/{name}/{n:05d}.png", img)
        rows.append([n, scene, idx, b["token"][0]])
        if (n + 1) % 25 == 0:
            print(f"  {n+1}/{len(pick)}  {scene}", flush=True)

    with open(f"{args.out}/manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame", "scene", "bin", "token"]); w.writerows(rows)
    cuts = [r[0] for i, r in enumerate(rows) if i and r[1] != rows[i - 1][1]]
    json.dump({"frames": len(rows), "scenes": sorted(set(r[1] for r in rows)),
               "scene_cuts": cuts, "size": [W * S, H * S],
               "lidar_view": args.lidar_view, "nvs": args.nvs,
               "ckpt": args.ckpt}, open(f"{args.out}/info.json", "w"), indent=1)
    print(f"wrote {len(rows)} frames x 4 folders to {args.out}/")
    print(f"scene cuts at frames: {cuts}")


if __name__ == "__main__":
    main()
