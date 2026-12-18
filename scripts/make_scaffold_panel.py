"""Scaffold panel: the sparse voxel grid the Gaussian decoder is built from.

Four rows per scene: the camera input, the voxel scaffold projected into that
same camera, the scaffold in bird's-eye view, and the voxel observation count,
which shows where the surround cameras actually agree.
"""
from __future__ import annotations
import argparse, importlib.util, json, os, sys
import cv2
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("qp", "scripts/make_qualitative_panel.py")
qp = importlib.util.module_from_spec(spec); sys.modules["qp"] = qp
spec.loader.exec_module(qp)
from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate

CAM_FRONT = 0


def bev_cells(pts, val, bounds, w, h, cmap, lo, hi, cell=2):
    """Bird's-eye view of voxel centres, drawn as filled cells."""
    img = np.full((h, w, 3), 16, np.uint8)
    lob, hib = np.array(bounds[:2]), np.array(bounds[3:5])
    m = ((pts[:, :2] > lob) & (pts[:, :2] < hib)).all(1)
    p, v = pts[m], val[m]
    if not len(p):
        return img
    u = ((p[:, 1] - lob[1]) / (hib[1] - lob[1]) * (w - 1)).astype(int)
    y = ((p[:, 0] - lob[0]) / (hib[0] - lob[0]) * (h - 1)).astype(int)
    c = cv2.applyColorMap(
        (np.clip((v - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), cmap)[:, 0]
    order = np.argsort(v)                      # high values drawn last
    for uu, vv, cc in zip(u[order], y[order], c[order]):
        cv2.rectangle(img, (uu - cell, h - 1 - vv - cell),
                      (uu + cell, h - 1 - vv + cell),
                      tuple(int(q) for q in cc), -1)
    cx, cy = w // 2, h // 2
    sx = w / (hib[1] - lob[1])
    for r in (20, 40):
        cv2.circle(img, (cx, cy), int(r * sx), (70, 70, 70), 1)
    cv2.circle(img, (cx, cy), 3, (255, 255, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp/lgad_final/last.pth")
    ap.add_argument("--out", default="results/figures/F33_scaffold")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--t-offset", type=float, default=5.0)
    ap.add_argument("--cw", type=int, default=300)
    ap.add_argument("--bev-range", type=float, default=40.0)
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--export", default=None, help="directory for .npz dumps")
    args = ap.parse_args()

    dev = "cuda"
    model, cfg = qp.load_model(args.ckpt, dev)
    ds = NuScenesBins(DataCfg(**cfg["data"], split="val"))
    if args.scenes:
        allp = {p[0]: p for p in qp.pick_scenes(ds, 10**6, args.t_offset)}
        picks = [allp[s] for s in args.scenes]
    else:
        picks = qp.pick_scenes(ds, args.n, args.t_offset)

    W = args.cw
    HR = int(round(W * cfg["data"]["height"] / cfg["data"]["width"]))
    cols = {k: [] for k in ("hdr", "rgb", "cam", "bev", "cnt")}
    stats = []

    for s, i, _, dt in picks:
        b = collate([ds[i]])
        for k, v in b.items():
            if isinstance(v, torch.Tensor):
                b[k] = v.to(dev)
        with torch.no_grad():
            o = model(b, want_teacher=False, render=True, topk=args.topk,
                      keep_scaffold=True)
        sc = o["scaffold"][0]
        vc = sc["centres"].cpu().numpy()
        cnt = sc["count"].float().cpu().numpy()
        ng = o["scenes"][0].means.shape[0]
        stats.append(dict(scene=s, voxels=int(vc.shape[0]), gaussians=int(ng),
                          cnt_mean=float(cnt.mean()), cnt_max=float(cnt.max())))

        Kf = b["K"][0, CAM_FRONT].cpu().numpy()
        c2r = b["cam2ref"][0, CAM_FRONT].cpu().numpy()
        Hc, Wc = cfg["data"]["height"], cfg["data"]["width"]
        cam = qp.project_to_cam(vc, Kf, c2r, Hc, Wc, dot=2)

        r = args.bev_range
        bnd = (-r, -r, -5.0, r, r, 11.0)
        cols["rgb"].append(cv2.resize(qp.to_bgr(b["image"][0, CAM_FRONT]), (W, HR)))
        cols["cam"].append(cv2.resize(cam, (W, HR), interpolation=cv2.INTER_AREA))
        cols["bev"].append(bev_cells(vc, vc[:, 2], bnd, W, W,
                                     cv2.COLORMAP_VIRIDIS, -0.5, 9.5))
        cols["cnt"].append(bev_cells(vc, np.log1p(cnt), bnd, W, W,
                                     cv2.COLORMAP_MAGMA, 0.0, np.log1p(40)))
        hdr = np.full((22, W, 3), 22, np.uint8)
        cv2.putText(hdr, f"{s}  {vc.shape[0]:,} voxels  ->  {ng/1000:.0f}k Gaussians",
                    (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (235, 235, 235), 1, cv2.LINE_AA)
        cols["hdr"].append(hdr)
        if args.export:
            os.makedirs(args.export, exist_ok=True)
            np.savez_compressed(f"{args.export}/{s}_scaffold.npz",
                                centres=vc, count=cnt,
                                weight=sc["weight"].cpu().numpy(),
                                rgb=sc["rgb"].cpu().numpy())
        print(f"  {s}: {vc.shape[0]:,} voxels, {ng:,} Gaussians", flush=True)

    PAD, LAB = 3, 232
    names = {"hdr": "", "rgb": "input RGB (CAM_FRONT, t)",
             "cam": "voxel scaffold, same view, colour = range",
             "bev": f"scaffold BEV, colour = height, +/-{int(args.bev_range)} m",
             "cnt": "observations per voxel (log)"}
    rows = []
    for key in ("hdr", "rgb", "cam", "bev", "cnt"):
        cells = cols[key]
        h = cells[0].shape[0]
        strip = np.full((h, LAB + len(cells) * (W + PAD) - PAD, 3), 16, np.uint8)
        for j, c in enumerate(cells):
            strip[:, LAB + j * (W + PAD): LAB + j * (W + PAD) + W] = c
        if names[key]:
            for li, ln in enumerate(qp_wrap(names[key])):
                cv2.putText(strip, ln, (6, h // 2 - 6 * (len(qp_wrap(names[key])) - 1)
                                        + li * 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (240, 240, 240), 1,
                            cv2.LINE_AA)
        rows.append(strip)
    H = sum(r.shape[0] for r in rows) + PAD * (len(rows) - 1)
    canvas = np.full((H, rows[0].shape[1], 3), 16, np.uint8)
    y = 0
    for r in rows:
        canvas[y:y + r.shape[0]] = r
        y += r.shape[0] + PAD
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out + ".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
    json.dump(stats, open(args.out + "_stats.json", "w"), indent=1)
    print(f"wrote {args.out}.jpg  {canvas.shape[1]}x{canvas.shape[0]}")


def qp_wrap(txt, n=28):
    out, cur = [], ""
    for w_ in txt.split():
        if len(cur) + len(w_) + 1 > n:
            out.append(cur); cur = w_
        else:
            cur = (cur + " " + w_).strip()
    out.append(cur)
    return out


if __name__ == "__main__":
    main()
