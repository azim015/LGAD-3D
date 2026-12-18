"""Qualitative figures: novel-view renders, predicted depth, and -- the point of
the method -- the LiDAR sweep synthesised from images alone, next to the real one.
"""
from __future__ import annotations

import argparse
import math
import os

import cv2
import numpy as np
import torch

from lgad3d.config import load_config
from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.eval.metrics import points_to_range_image, psnr, range_image_metrics
from lgad3d.models.lgad import LGAD3D, ModelCfg
from lgad3d.render.beam_render import HDL32E_ELEV_DEG


def colorize(x, lo, hi, cmap=cv2.COLORMAP_TURBO, invalid=None):
    v = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cmap)
    if invalid is not None:
        img[invalid] = 0
    return img


def strip(imgs, labels=None, scale=1.0):
    if scale != 1.0:
        imgs = [cv2.resize(i, None, fx=scale, fy=scale) for i in imgs]
    out = np.concatenate(imgs, 1)
    if labels:
        for k, lab in enumerate(labels):
            x = k * imgs[0].shape[1] + 6
            cv2.putText(out, lab, (x, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, lab, (x, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 1, cv2.LINE_AA)
    return out


def bev(points, bounds, px=600, color=None):
    """Top-down scatter, for comparing synthesised and measured sweeps."""
    img = np.zeros((px, px, 3), np.uint8)
    lo = np.array(bounds[:2])
    hi = np.array(bounds[3:5])
    xy = points[:, :2]
    m = ((xy > lo) & (xy < hi)).all(1)
    xy = xy[m]
    if len(xy) == 0:
        return img
    u = ((xy[:, 0] - lo[0]) / (hi[0] - lo[0]) * (px - 1)).astype(int)
    v = ((xy[:, 1] - lo[1]) / (hi[1] - lo[1]) * (px - 1)).astype(int)
    if color is None:
        z = np.clip(points[m, 2], -3, 5)
        c = cv2.applyColorMap(((z + 3) / 8 * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, 0]
    else:
        c = np.tile(np.array(color, np.uint8), (len(xy), 1))
    img[px - 1 - v, u] = c
    cv2.circle(img, (px // 2, px // 2), 4, (255, 255, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="exp/figures")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--stride", type=int, default=97)
    args = ap.parse_args()

    dev = "cuda"
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    mcfg = ModelCfg(**cfg["model"])
    mcfg.use_teacher = False
    model = LGAD3D(mcfg).to(dev).eval()
    model.load_state_dict(
        {k: v for k, v in sd["model"].items() if not k.startswith("teacher.")}, strict=False
    )
    ds = NuScenesBins(DataCfg(**cfg["data"], split=args.split))
    os.makedirs(args.out, exist_ok=True)

    for n in range(args.n):
        i = (n * args.stride) % len(ds)
        batch = collate([ds[i]])
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(dev)
        lidar = batch["lidar_ref"][0].to(dev)
        with torch.no_grad():
            out = model(batch, want_teacher=False, render=True)
            g = out["scenes"][0]
            bo, dirs_s, origin, R = model.render_lidar(g, batch.get("lidar_T_calib", batch["lidar_T"])[0], n_az=1024)
            gt_rng = points_to_range_image(lidar[:, :3], origin, R, HDL32E_ELEV_DEG, 1024)

        pred = out["render_rgb"][0].clamp(0, 1)
        gt = batch["tgt_image"][0]
        p = psnr(pred, gt)
        V = batch["image"].shape[1]

        def rgb(t):
            return cv2.cvtColor(
                (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
            )

        # --- novel view: ground truth / render / predicted depth, 3 cameras
        rows = []
        cams = [0, 1, 3]
        rows.append(strip([rgb(gt[V + c]) for c in cams], ["GT t+1 CAM_FRONT", "FRONT_RIGHT", "BACK"]))
        rows.append(strip([rgb(pred[V + c]) for c in cams],
                          [f"ours NVS {p[V + c]:.1f} dB" for c in cams]))
        d = out["student"]["depth"][0, :, 0].cpu().numpy()
        rows.append(strip([colorize(d[c], 2, 60) for c in cams],
                          ["predicted metric depth", "", ""]))
        cv2.imwrite(os.path.join(args.out, f"nvs_{n:02d}.jpg"),
                    np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])

        # --- the LiDAR claim: synthesised sweep vs the real one
        pr = bo.range_img.cpu().numpy()
        gr = gt_rng.cpu().numpy()
        rng_rows = [
            strip([colorize(gr, 2, 60, invalid=gr <= 0.5)], ["measured LiDAR range image"]),
            strip([colorize(pr, 2, 60, invalid=pr <= 0.5)], ["synthesised from images only"]),
            strip([colorize(np.abs(pr - gr) * ((pr > 0.5) & (gr > 0.5)), 0, 5,
                            cv2.COLORMAP_INFERNO)], ["|error| (0-5 m)"]),
        ]
        rng = np.concatenate([cv2.resize(r, (1024, 128), interpolation=cv2.INTER_NEAREST)
                              for r in rng_rows], 0)

        hit = bo.range_img > 0.5
        pts = (origin.view(1, 3) + bo.range_img[hit].unsqueeze(-1)
               * (dirs_s[hit] @ R.transpose(0, 1))).cpu().numpy()
        b = model.cfg.bounds
        bevs = strip([bev(lidar[:, :3].cpu().numpy(), b), bev(pts, b)],
                     ["measured sweep (BEV)", "synthesised sweep (BEV)"])
        m = range_image_metrics(bo.range_img, gt_rng)
        cv2.putText(bevs, f"range RMSE {m.get('range_rmse', float('nan')):.2f} m   "
                          f"hit recall {m.get('hit_recall', 0):.2f}",
                    (6, bevs.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        pad = np.zeros((rng.shape[0], bevs.shape[1] - rng.shape[1], 3), np.uint8)
        fig = np.concatenate([np.concatenate([rng, pad], 1), bevs], 0)
        cv2.imwrite(os.path.join(args.out, f"lidar_{n:02d}.jpg"), fig,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"sample {i}: nvs {p[V:].mean():.2f} dB  recon {p[:V].mean():.2f} dB  "
              f"range RMSE {m.get('range_rmse', float('nan')):.2f} m")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
