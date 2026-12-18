"""Qualitative figure set for LGAD-3D.

Produces, per sampled scene:

  surround_NN.jpg  all six cameras: ground truth / our novel view / predicted
                   metric depth, with per-camera PSNR
  depth_NN.jpg     image, predicted depth, measured LiDAR depth, and the signed
                   error between them -- the geometry the renders rest on
  lidar_NN.jpg     measured vs synthesised range image, the error band, and both
                   sweeps in bird's-eye view
  compare_NN.jpg   our novel view against a baseline variant on the same frame

plus two summary sheets:

  gallery.jpg      a contact sheet of novel views across the sampled scenes
  best_worst.jpg   the strongest and weakest novel views found, labelled as such

Samples are spread evenly over the validation split rather than cherry-picked,
and the best/worst sheet is included so the weak cases are visible too.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import torch

from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.eval.metrics import points_to_range_image, psnr, range_image_metrics, ssim
from lgad3d.models.lgad import LGAD3D, ModelCfg
from lgad3d.render.beam_render import HDL32E_ELEV_DEG

CAM_NAMES = ["FRONT", "FRONT_RIGHT", "FRONT_LEFT", "BACK", "BACK_LEFT", "BACK_RIGHT"]
# Left-to-right layout that reads like the view out of the car.
ORDER = [2, 0, 1, 4, 3, 5]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, y=20, x=8, scale=0.52, colour=(255, 255, 255)):
    cv2.putText(img, text, (x, y), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)
    return img


def rgb_to_bgr(t):
    return cv2.cvtColor((t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)


def colorize(x, lo, hi, cmap=cv2.COLORMAP_TURBO, invalid=None):
    v = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cmap)
    if invalid is not None:
        img[invalid] = 0
    return img


def signed_error(err, valid, lim=5.0):
    """Blue = too near, red = too far, black = unmeasured."""
    v = np.clip(err / lim, -1, 1)
    img = np.zeros((*err.shape, 3), np.uint8)
    img[..., 2] = (np.clip(v, 0, 1) * 255).astype(np.uint8)   # too far -> red
    img[..., 0] = (np.clip(-v, 0, 1) * 255).astype(np.uint8)  # too near -> blue
    img[~valid] = 0
    return img


def grid(rows, pad=3, bg=20):
    """Stack rows of equal-width images with a thin separator."""
    w = max(r.shape[1] for r in rows)
    out = []
    for r in rows:
        if r.shape[1] < w:
            r = np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)))
        out.append(r)
        out.append(np.full((pad, w, 3), bg, np.uint8))
    return np.concatenate(out[:-1], 0)


def hstrip(imgs, pad=3, bg=20):
    h = max(i.shape[0] for i in imgs)
    out = []
    for i in imgs:
        if i.shape[0] < h:
            i = np.pad(i, ((0, h - i.shape[0]), (0, 0), (0, 0)))
        out.append(i)
        out.append(np.full((h, pad, 3), bg, np.uint8))
    return np.concatenate(out[:-1], 1)


def bev(points, bounds, px=560, dot=1, cmap=cv2.COLORMAP_VIRIDIS):
    img = np.zeros((px, px, 3), np.uint8)
    lo, hi = np.array(bounds[:2]), np.array(bounds[3:5])
    m = ((points[:, :2] > lo) & (points[:, :2] < hi)).all(1)
    p = points[m]
    if len(p) == 0:
        return img
    u = ((p[:, 0] - lo[0]) / (hi[0] - lo[0]) * (px - 1)).astype(int)
    v = ((p[:, 1] - lo[1]) / (hi[1] - lo[1]) * (px - 1)).astype(int)
    z = np.clip(p[:, 2], -3, 5)
    c = cv2.applyColorMap(((z + 3) / 8 * 255).astype(np.uint8), cmap)[:, 0]
    if dot <= 1:
        img[px - 1 - v, u] = c
    else:
        for uu, vv, cc in zip(u, v, c):
            cv2.circle(img, (uu, px - 1 - vv), dot, tuple(int(q) for q in cc), -1)
    # ego marker and 20 m range rings
    cx = cy = px // 2
    for r_m in (20, 40):
        cv2.circle(img, (cx, cy), int(r_m / (hi[0] - lo[0]) * px), (60, 60, 60), 1)
    cv2.circle(img, (cx, cy), 4, (255, 255, 255), -1)
    return img


def _infer_n_attr(state, default):
    """Read the attribute-channel count off the checkpoint's own head."""
    w = state.get("point_head.net.4.bias")
    return int(w.shape[0]) if w is not None else default


def load_model(ckpt, dev):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    mc = ModelCfg(**cfg["model"])
    mc.n_attr = _infer_n_attr(sd["model"], mc.n_attr)
    mc.use_teacher = False
    m = LGAD3D(mc).to(dev).eval()
    m.load_state_dict({k: v for k, v in sd["model"].items()
                       if not k.startswith("teacher.")}, strict=False)
    return m, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp/lgad_v3/last.pth")
    ap.add_argument("--compare", nargs="*", default=[],
                    help="extra rows as ckpt:label, drawn above the headline model")
    ap.add_argument("--compare-note", default="",
                    help="caption stating what is and is not held equal")
    ap.add_argument("--out", default="exp/figures")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--topk", type=int, default=512)
    args = ap.parse_args()

    dev = "cuda"
    model, cfg = load_model(args.ckpt, dev)
    others = []
    for spec in args.compare:
        ck, _, lab = spec.partition(":")
        if os.path.exists(ck):
            others.append((load_model(ck, dev)[0], lab or os.path.basename(os.path.dirname(ck))))

    ds = NuScenesBins(DataCfg(**cfg["data"], split="val"))
    os.makedirs(args.out, exist_ok=True)
    idxs = [int(round(k * (len(ds) - 1) / max(args.n - 1, 1))) for k in range(args.n)]
    V = 6
    gallery, scored = [], []

    for n, i in enumerate(idxs):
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
            gt_rng = points_to_range_image(lidar[:, :3], origin, R, HDL32E_ELEV_DEG, 1024)

        pred, gt = out["render_rgb"][0].clamp(0, 1), batch["tgt_image"][0]
        p = psnr(pred, gt)
        s = ssim(pred, gt)
        scene = batch["scene"][0]

        # ---------------- surround: GT / ours / depth, all six cameras
        depth = out["student"]["depth"][0, :, 0].cpu().numpy()
        r_gt = hstrip([label(rgb_to_bgr(gt[V + c]), CAM_NAMES[c]) for c in ORDER])
        r_ours = hstrip([label(rgb_to_bgr(pred[V + c]), f"{p[V+c]:.1f} dB") for c in ORDER])
        r_dep = hstrip([colorize(depth[c], 2, 60) for c in ORDER])
        label(r_gt, "ground truth, t+1 (novel view)", y=r_gt.shape[0] - 8, x=8)
        label(r_ours, "LGAD-3D, camera-only", y=r_ours.shape[0] - 8, x=8)
        label(r_dep, "predicted metric depth  (2 m blue -> 60 m red)",
              y=r_dep.shape[0] - 8, x=8)
        head = np.full((26, r_gt.shape[1], 3), 20, np.uint8)
        label(head, f"{scene}   novel-view PSNR {p[V:].mean():.2f} dB / SSIM "
                    f"{s[V:].mean():.3f}   |   reconstruction {p[:V].mean():.2f} dB",
              y=18)
        cv2.imwrite(f"{args.out}/surround_{n:02d}.jpg", grid([head, r_gt, r_ours, r_dep]),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

        # ---------------- depth vs measured LiDAR, front + back
        sd_, sv_ = batch["sparse_depth"][0, :, 0].cpu().numpy(), batch["sparse_valid"][0, :, 0].cpu().numpy()
        rows = []
        for c in (0, 3):
            err = depth[c] - sd_[c]
            cells = [
                label(rgb_to_bgr(batch["image"][0, c]), f"CAM_{CAM_NAMES[c]} input"),
                label(colorize(depth[c], 2, 60), "ours (dense, camera-only)"),
                label(colorize(sd_[c], 2, 60, invalid=~sv_[c]), "measured LiDAR"),
                label(signed_error(err, sv_[c]), "error  blue=near  red=far  (+/-5 m)"),
            ]
            rows.append(hstrip(cells))
        cv2.imwrite(f"{args.out}/depth_{n:02d}.jpg", grid(rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

        # ---------------- LiDAR synthesis
        pr, gr = bo.range_img.cpu().numpy(), gt_rng.cpu().numpy()
        W = 1120
        band = lambda im, t: label(cv2.resize(im, (W, 150), interpolation=cv2.INTER_NEAREST), t)
        rng = grid([
            band(colorize(gr, 2, 60, invalid=gr <= 0.5), "measured LiDAR range image (32 beams x 1024)"),
            band(colorize(pr, 2, 60, invalid=pr <= 0.5), "synthesised from images only"),
            band(colorize(np.abs(pr - gr) * ((pr > 0.5) & (gr > 0.5)), 0, 5,
                          cv2.COLORMAP_INFERNO), "|range error|  0-5 m"),
        ])
        hit = bo.range_img > 0.5
        pts = (origin.view(1, 3) + bo.range_img[hit].unsqueeze(-1)
               * (dirs_s[hit] @ R.transpose(0, 1))).cpu().numpy()
        bnd = model.cfg.bounds
        bevs = hstrip([label(bev(lidar[:, :3].cpu().numpy(), bnd), "measured sweep (BEV, rings at 20/40 m)"),
                       label(bev(pts, bnd), "synthesised sweep (BEV) - camera-only")])
        mm = range_image_metrics(bo.range_img, gt_rng)
        foot = np.full((28, max(rng.shape[1], bevs.shape[1]), 3), 20, np.uint8)
        label(foot, f"hit recall {mm.get('hit_recall', 0):.2f}   precision "
                    f"{mm.get('hit_precision', 0):.2f}   range MAE "
                    f"{mm.get('range_mae', float('nan')):.2f} m", y=19)
        cv2.imwrite(f"{args.out}/lidar_{n:02d}.jpg", grid([rng, bevs, foot]),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

        # ---------------- against other variants
        if others:
            cams = (0, 1, 3)
            rows = [hstrip([label(rgb_to_bgr(gt[V + c]), CAM_NAMES[c]) for c in cams])]
            label(rows[0], "ground truth (novel view, t+1)", y=rows[0].shape[0] - 8)
            for om, olab in others:
                with torch.no_grad():
                    oo = om(batch, want_teacher=False, render=True, topk=args.topk)
                op = psnr(oo["render_rgb"][0].clamp(0, 1), gt)
                r = hstrip([label(rgb_to_bgr(oo["render_rgb"][0][V + c].clamp(0, 1)),
                                  f"{op[V+c]:.1f} dB") for c in cams])
                rows.append(label(r, olab, y=r.shape[0] - 8))
            r = hstrip([label(rgb_to_bgr(pred[V + c]), f"{p[V+c]:.1f} dB") for c in cams])
            rows.append(label(r, "LGAD-3D (headline, 12k-step schedule)", y=r.shape[0] - 8))
            if args.compare_note:
                # Wrap to the figure width instead of running off the edge.
                W = rows[0].shape[1]
                per = max(20, int(W / 10.4))
                words, lines, cur = args.compare_note.split(), [], ""
                for w in words:
                    if len(cur) + len(w) + 1 > per:
                        lines.append(cur); cur = w
                    else:
                        cur = f"{cur} {w}".strip()
                if cur:
                    lines.append(cur)
                foot = np.full((20 * len(lines) + 12, W, 3), 20, np.uint8)
                for li, ln in enumerate(lines):
                    label(foot, ln, y=18 + 20 * li, scale=0.46)
                rows.append(foot)
            cv2.imwrite(f"{args.out}/compare_{n:02d}.jpg", grid(rows),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])

        thumb = hstrip([cv2.resize(rgb_to_bgr(gt[V]), (280, 155)),
                        cv2.resize(rgb_to_bgr(pred[V]), (280, 155))])
        gallery.append(label(thumb, f"{scene}  {p[V:].mean():.1f} dB", y=148, scale=0.45))
        scored.append((p[V:].mean().item(), scene,
                       rgb_to_bgr(gt[V]), rgb_to_bgr(pred[V]), colorize(depth[0], 2, 60)))
        print(f"[{n+1}/{len(idxs)}] {scene:<12} nvs {p[V:].mean():.2f} dB  "
              f"recon {p[:V].mean():.2f} dB  lidar recall {mm.get('hit_recall', 0):.2f}",
              flush=True)

    # ---------------- contact sheet
    per_row = 3
    rows = [hstrip(gallery[k:k + per_row]) for k in range(0, len(gallery), per_row)]
    head = np.full((28, max(r.shape[1] for r in rows), 3), 20, np.uint8)
    label(head, "novel view at t+1 (+0.5 s ego motion): ground truth | LGAD-3D, camera-only", y=19)
    cv2.imwrite(f"{args.out}/gallery.jpg", grid([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # ---------------- best and worst, shown deliberately
    scored.sort(key=lambda t: t[0])
    rows = []
    for tag, (sc, scene, a, b, d) in (("weakest", scored[0]), ("strongest", scored[-1])):
        rows.append(label(hstrip([label(a, "ground truth"), label(b, f"ours {sc:.1f} dB"),
                                  label(d, "predicted depth")]),
                          f"{tag} of {len(scored)} sampled scenes  ({scene})",
                          y=a.shape[0] - 8))
    cv2.imwrite(f"{args.out}/best_worst.jpg", grid(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nwrote {args.out}: surround / depth / lidar / compare x{len(idxs)}, "
          f"gallery.jpg, best_worst.jpg")


if __name__ == "__main__":
    main()
