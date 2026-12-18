"""Four-row qualitative panel: input RGB / NVS / measured LiDAR / synthesised LiDAR.

One column per validation scene, each sampled at a fixed time offset into the
scene so the columns are temporally comparable rather than clustered at scene
starts.  Rows 3 and 4 are bird's-eye views, which read far better at column
width than a 32x1024 range image.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import cv2
import numpy as np
import torch

from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.models.lgad import LGAD3D, ModelCfg
from lgad3d.render.beam_render import HDL32E_ELEV_DEG

CAM_FRONT = 0


def load_model(ckpt, dev):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    mc = ModelCfg(**cfg["model"])
    w = sd["model"].get("point_head.net.4.bias")
    if w is not None:
        mc.n_attr = int(w.shape[0])
    mc.use_teacher = False
    m = LGAD3D(mc).to(dev).eval()
    m.load_state_dict({k: v for k, v in sd["model"].items()
                       if not k.startswith("teacher.")}, strict=False)
    return m, cfg


def pick_scenes(ds, n, t_offset_s, seed=None, exclude=()):
    """One bin per scene, closest to `t_offset_s` after that scene's start.

    seed=None keeps the deterministic even spread over all scenes; an integer
    seed draws `n` scenes at random from those not in `exclude`.
    """
    first = {}
    for i, (ci, _) in enumerate(ds.items):
        r = ds.records[ci]
        first.setdefault(r["scene"], float(r["timestamp"]))
    best = {}
    for i, (ci, _) in enumerate(ds.items):
        r = ds.records[ci]
        dt = (float(r["timestamp"]) - first[r["scene"]]) / 1e6
        err = abs(dt - t_offset_s)
        if r["scene"] not in best or err < best[r["scene"]][1]:
            best[r["scene"]] = (i, err, dt)
    scenes = [s for s in sorted(best) if s not in set(exclude)]
    if not scenes:
        raise SystemExit("every scene has already been used")
    if n >= len(scenes):
        sel = scenes                      # everything, in order
    elif seed is None:
        sel = [scenes[round(k * (len(scenes) - 1) / max(n - 1, 1))] for k in range(n)]
    else:
        rng = random.Random(seed)
        sel = sorted(rng.sample(scenes, min(n, len(scenes))))
    return [(s, *best[s]) for s in sel]


def bev_rect(points, bounds, w, h, dot=1):
    """Bird's-eye view into a w x h canvas; x forward (up), y left."""
    img = np.full((h, w, 3), 16, np.uint8)
    lo, hi = np.array(bounds[:2]), np.array(bounds[3:5])
    m = ((points[:, :2] > lo) & (points[:, :2] < hi)).all(1)
    p = points[m]
    if len(p):
        u = ((p[:, 1] - lo[1]) / (hi[1] - lo[1]) * (w - 1)).astype(int)
        v = ((p[:, 0] - lo[0]) / (hi[0] - lo[0]) * (h - 1)).astype(int)
        c = cv2.applyColorMap(
            ((np.clip(p[:, 2], -3, 5) + 3) / 8 * 255).astype(np.uint8),
            cv2.COLORMAP_VIRIDIS)[:, 0]
        if dot <= 1:
            img[h - 1 - v, u] = c
        else:
            for uu, vv, cc in zip(u, v, c):
                cv2.circle(img, (uu, h - 1 - vv), dot, tuple(int(q) for q in cc), -1)
    cx, cy = w // 2, h // 2
    sx = w / (hi[1] - lo[1])
    for r_m in (20, 40):
        cv2.circle(img, (cx, cy), int(r_m * sx), (62, 62, 62), 1)
    cv2.circle(img, (cx, cy), 3, (255, 255, 255), -1)
    return img


def project_to_cam(pts_ref, K, cam2ref, H, W, lo=2.0, hi=60.0, dot=2):
    """Scene-frame points -> sparse range image in one camera's view.

    Identical projection for the measured and the synthesised sweep, so rows 3
    and 4 differ only in which cloud went in.
    """
    img = np.full((H, W, 3), 16, np.uint8)
    if len(pts_ref) == 0:
        return img
    R = cam2ref[:3, :3]
    t = cam2ref[:3, 3]
    pc = (pts_ref - t) @ R                      # ref -> camera
    z = pc[:, 2]
    keep = z > 0.5
    pc, z = pc[keep], z[keep]
    if len(pc) == 0:
        return img
    u = (K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
    v = (K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[m], v[m], z[m]
    if len(u) == 0:
        return img
    order = np.argsort(-z)                      # near points drawn last
    u, v, z = u[order], v[order], z[order]
    c = cv2.applyColorMap(
        (np.clip((z - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO)[:, 0]
    for uu, vv, cc in zip(u, v, c):
        cv2.circle(img, (int(uu), int(vv)), dot, tuple(int(q) for q in cc), -1)
    return img


def to_bgr(t):
    return cv2.cvtColor((t.permute(1, 2, 0).cpu().numpy() * 255)
                        .clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp/lgad_final/last.pth")
    ap.add_argument("--out", default="results/figures/F30_qualitative_panel")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--t-offset", type=float, default=5.0,
                    help="seconds into each scene to sample")
    ap.add_argument("--cw", type=int, default=300, help="column width in px")
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--bev-range", type=float, default=32.0,
                    help="half-extent of the BEV crop in metres")
    ap.add_argument("--dot", type=int, default=2)
    ap.add_argument("--mode", choices=("camera", "bev"), default="camera",
                    help="camera: project both sweeps into the shown RGB view")
    ap.add_argument("--seed", type=int, default=None,
                    help="random scene draw instead of the even spread")
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="explicit scene list, in column order")
    ap.add_argument("--groups", nargs="*", default=None,
                    help="per-column group label; a change inserts a divider")
    ap.add_argument("--used", default=None,
                    help="JSON file of already-used scenes; read and appended to")
    args = ap.parse_args()

    dev = "cuda"
    model, cfg = load_model(args.ckpt, dev)
    ds = NuScenesBins(DataCfg(**cfg["data"], split="val"))
    used = []
    if args.used and os.path.exists(args.used):
        used = json.load(open(args.used))
    if args.scenes:
        allp = {p[0]: p for p in pick_scenes(ds, 10**6, args.t_offset)}
        missing = [s_ for s_ in args.scenes if s_ not in allp]
        if missing:
            raise SystemExit(f"not in the val split: {missing}")
        picks = [allp[s_] for s_ in args.scenes]
    else:
        picks = pick_scenes(ds, args.n, args.t_offset, seed=args.seed, exclude=used)
    if args.used:
        json.dump(used + [p[0] for p in picks], open(args.used, "w"), indent=1)
    print(f"{len(picks)} scenes at ~{args.t_offset:.0f}s:")
    for s, i, err, dt in picks:
        print(f"  {s}  bin {i}  t+{dt:.1f}s")

    W = args.cw
    HR = int(round(W * cfg["data"]["height"] / cfg["data"]["width"]))
    cols = {"rgb": [], "nvs": [], "gt": [], "pred": [], "hdr": []}
    V = 6

    for s, i, _, dt in picks:
        batch = collate([ds[i]])
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(dev)
        lidar = batch["lidar_ref"][0].to(dev)
        with torch.no_grad():
            out = model(batch, want_teacher=False, render=True, topk=args.topk)
            g = out["scenes"][0]
            lidT = batch.get("lidar_T_calib", batch["lidar_T"])[0]
            bo, dirs_s, origin, R = model.render_lidar(g, lidT, n_az=1024)

        rgb = to_bgr(batch["image"][0, CAM_FRONT])
        nvs = to_bgr(out["render_rgb"][0, V + CAM_FRONT].clamp(0, 1))
        hit = bo.range_img > 0.5
        pts = (origin.view(1, 3) + bo.range_img[hit].unsqueeze(-1)
               * (dirs_s[hit] @ R.transpose(0, 1))).cpu().numpy()
        # Crop the BEV so structure is legible at column width; the model's
        # own bounds are +/-54 m, which renders as a sparse speckle in 300 px.
        r_m = args.bev_range
        bnd = (-r_m, -r_m, -5.0, r_m, r_m, 11.0)

        gt_p = out["render_rgb"][0, V + CAM_FRONT].clamp(0, 1)
        from lgad3d.eval.metrics import psnr as _psnr
        pv = _psnr(gt_p.unsqueeze(0), batch["tgt_image"][0, V + CAM_FRONT].unsqueeze(0))
        cols["rgb"].append(cv2.resize(rgb, (W, HR)))
        cols["nvs"].append(cv2.resize(nvs, (W, HR)))

        meas = lidar[:, :3].cpu().numpy()
        if args.mode == "camera":
            Kf = batch["K"][0, CAM_FRONT].cpu().numpy()
            c2r = batch["cam2ref"][0, CAM_FRONT].cpu().numpy()
            Hc, Wc = cfg["data"]["height"], cfg["data"]["width"]
            gi = project_to_cam(meas, Kf, c2r, Hc, Wc, dot=args.dot)
            pi = project_to_cam(pts, Kf, c2r, Hc, Wc, dot=args.dot)
            cols["gt"].append(cv2.resize(gi, (W, HR), interpolation=cv2.INTER_AREA))
            cols["pred"].append(cv2.resize(pi, (W, HR), interpolation=cv2.INTER_AREA))
        else:
            cols["gt"].append(bev_rect(meas, bnd, W, W, dot=args.dot))
            cols["pred"].append(bev_rect(pts, bnd, W, W, dot=args.dot))
        gcol = np.full((20, W, 3), 30, np.uint8)
        if args.groups:
            gl = args.groups[len(cols["hdr"])]
            cv2.putText(gcol, gl, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 220, 150), 1, cv2.LINE_AA)
        cols.setdefault("grp", []).append(gcol)
        hdr = np.full((22, W, 3), 22, np.uint8)
        cv2.putText(hdr, f"{s}  t+{dt:.1f}s   front NVS {float(pv.mean()):.1f} dB", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 235, 235), 1, cv2.LINE_AA)
        cols["hdr"].append(hdr)
        print(f"  rendered {s}", flush=True)

    PAD, LAB = 3, 232
    def row(key):
        cells = cols[key]
        h = cells[0].shape[0]
        strip = np.full((h, LAB + len(cells) * (W + PAD) - PAD, 3), 16, np.uint8)
        for j, c in enumerate(cells):
            strip[:, LAB + j * (W + PAD): LAB + j * (W + PAD) + W] = c
        return strip

    names = {"grp": "", "hdr": "", "rgb": "input RGB (CAM_FRONT, t)",
             "nvs": "novel view (t+1, camera-only)",
             "gt": "measured LiDAR sweep (BEV)",
             "pred": "synthesised LiDAR (BEV, camera-only)"}
    if args.mode == "camera":
        names["gt"] = "measured LiDAR, projected into CAM_FRONT"
        names["pred"] = "synthesised LiDAR, same view (camera-only)"
    else:
        names["gt"] += f"  +/-{int(args.bev_range)} m"
        names["pred"] += f"  +/-{int(args.bev_range)} m"
    def wrap(txt, n=30):
        out, cur = [], ""
        for w_ in txt.split():
            if len(cur) + len(w_) + 1 > n:
                out.append(cur); cur = w_
            else:
                cur = (cur + " " + w_).strip()
        out.append(cur)
        return out

    rows = []
    keys = (("grp",) if args.groups else ()) + ("hdr", "rgb", "nvs", "gt", "pred")
    for key in keys:
        r = row(key)
        if names[key]:
            lines = wrap(names[key])
            y0 = r.shape[0] // 2 - 6 * (len(lines) - 1)
            for li, ln in enumerate(lines):
                cv2.putText(r, ln, (6, y0 + li * 13), cv2.FONT_HERSHEY_SIMPLEX,
                            0.34, (240, 240, 240), 1, cv2.LINE_AA)
        rows.append(r)

    # range colour bar, in the gutter beneath the last LiDAR row
    if args.mode == "camera":
        bar = np.full((34, rows[-1].shape[1], 3), 16, np.uint8)
        bw, bx, by = 150, 60, 10
        ramp = cv2.applyColorMap(
            np.tile(np.linspace(0, 255, bw).astype(np.uint8), (11, 1)),
            cv2.COLORMAP_TURBO)
        bar[by:by + 11, bx:bx + bw] = ramp
        cv2.putText(bar, "2 m", (bx - 28, by + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.33, (225, 225, 225), 1, cv2.LINE_AA)
        cv2.putText(bar, "60 m", (bx + bw + 5, by + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.33, (225, 225, 225), 1, cv2.LINE_AA)
        cv2.putText(bar, "range, rows 3-4", (6, by + 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, (170, 170, 170), 1, cv2.LINE_AA)
        rows.append(bar)
    if args.groups:
        breaks = [j for j in range(1, len(args.groups))
                  if args.groups[j] != args.groups[j - 1]]
        for r in rows:
            for j in breaks:
                x = LAB + j * (W + PAD) - PAD // 2 - 1
                r[:, max(x - 1, 0):x + 2] = (90, 150, 220)
    H = sum(r.shape[0] for r in rows) + PAD * (len(rows) - 1)
    Wt = rows[0].shape[1]
    canvas = np.full((H, Wt, 3), 16, np.uint8)
    y = 0
    for r in rows:
        canvas[y:y + r.shape[0]] = r
        y += r.shape[0] + PAD

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out + ".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
    cv2.imwrite(args.out + ".png", canvas)
    print(f"wrote {args.out}.{{jpg,png}}  {canvas.shape[1]}x{canvas.shape[0]}")


if __name__ == "__main__":
    main()
