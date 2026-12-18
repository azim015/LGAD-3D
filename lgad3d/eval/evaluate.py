"""Camera-only evaluation of a trained LGAD-3D checkpoint.

The teacher branch and every LiDAR input are dropped here: the model sees RGB
and calibration only.  LiDAR appears solely as ground truth, for the depth,
LiDAR-synthesis and occupancy metrics.

Reported
    novel view synthesis : PSNR / SSIM / LPIPS on the bin's offset frames
    reconstruction       : the same on the input frames
    protocol             : both pooled, as in the Omni-Scene / UniSplat
                           nuScenes protocol
    depth                : Abs Rel, RMSE (= DrivingRecon's D-RMSE), delta_1
    lidar                : range MAE/RMSE, hit recall/precision, Chamfer
    occupancy            : IoU / precision / recall over 0.4 m voxels
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import torch

from ..config import load_config
from ..data.factory import build_dataset
from ..data.nuscenes_dataset import collate
from ..models.beam_map import beam_assignment_accuracy
from ..models.branches import unproject_dense
from ..models.lgad import LGAD3D, ModelCfg
from ..render.beam_render import HDL32E_ELEV_DEG
from .metrics import (
    chamfer,
    depth_metrics,
    depth_pcc,
    occupancy_iou,
    points_to_range_image,
    psnr,
    range_image_metrics,
    extended_sweep_metrics,
    ssim,
)


def infer_n_attr(state, default: int) -> int:
    """Read the Gaussian attribute-channel count off the checkpoint itself.

    The head grew from 14 to 16 channels when intensity and `lidar_alpha` were
    fixed; without this, every earlier checkpoint fails to load with a size
    mismatch.
    """
    w = state.get("point_head.net.4.bias")
    return int(w.shape[0]) if w is not None else default


class Accum:
    def __init__(self):
        self.s = defaultdict(float)
        self.n = defaultdict(int)

    def add(self, d, w=1):
        for k, v in d.items():
            if v is None or (isinstance(v, float) and v != v):
                continue
            self.s[k] += float(v) * w
            self.n[k] += w

    def mean(self):
        return {k: self.s[k] / max(self.n[k], 1) for k in self.s}


@torch.no_grad()
def evaluate(model, ds, dev, max_samples=None, do_lidar=True, n_az=1024,
             topk=192, lpips_fn=None, dump_dir=None, log_every=25):
    model.eval()
    img_acc_nvs, img_acc_rec, dep_acc, lid_acc, occ_acc, beam_acc, ext_acc = (
        Accum() for _ in range(7)
    )
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    # Spread the subsample evenly over the split.  Taking a prefix scores only
    # the first few scenes -- the validation set is ordered by scene, so
    # `range(n)` covers ~8 of 135 scenes and is not representative of it.
    idxs = (
        list(range(n)) if n == len(ds)
        else [round(k * (len(ds) - 1) / max(n - 1, 1)) for k in range(n)]
    )
    t0 = time.time()

    for pos, i in enumerate(idxs):
        batch = collate([ds[i]])
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(dev)
        lidar = batch["lidar_ref"][0].to(dev)

        # Camera-only: no teacher, no LiDAR input.
        out = model(batch, want_teacher=False, render=True, topk=topk)
        pred = out["render_rgb"][0].clamp(0, 1)
        gt = batch["tgt_image"][0]
        is_in = batch["tgt_is_input"][0].bool()

        p = psnr(pred, gt)
        s = ssim(pred, gt)
        l = (
            lpips_fn(pred * 2 - 1, gt * 2 - 1).flatten()
            if lpips_fn is not None
            else torch.zeros_like(p)
        )
        for mask, acc in ((is_in, img_acc_rec), (~is_in, img_acc_nvs)):
            if mask.any():
                acc.add({"psnr": p[mask].mean().item(), "ssim": s[mask].mean().item(),
                         "lpips": l[mask].mean().item()}, int(mask.sum()))

        # depth, against the projected LiDAR of the input frame
        sd, sv = batch["sparse_depth"], batch["sparse_valid"]
        dep_acc.add(depth_metrics(out["student"]["depth"], sd, sv))
        dep_acc.add({"pcc": depth_pcc(out["student"]["depth"], sd, sv)})
        rd = out["render_depth"][:, : sv.shape[1]]
        dm = depth_metrics(rd, sd, sv & (rd > 1e-3))
        dep_acc.add({f"rend_{k}": v for k, v in dm.items() if k != "n"})

        # Does a predicted pixel land on the beam that actually measured it?
        pts = unproject_dense(out["student"]["depth"], batch["K"], batch["cam2ref"])
        beam_acc.add(
            beam_assignment_accuracy(
                pts[0], batch.get("lidar_T_calib", batch["lidar_T"])[0],
                batch["sparse_ring"][0, :, 0],
                batch["sparse_valid"][0, :, 0],
                elev_deg=model.cfg.beam_elev_deg,
            )
        )

        if do_lidar:
            g = out["scenes"][0]
            # Calibration-only sensor pose: no LiDAR timestamp is available to a
            # camera-only vehicle.  The measured sweep is rasterised onto the
            # same virtual beam grid, so the comparison stays consistent.
            lidT = batch.get("lidar_T_calib", batch["lidar_T"])[0]
            bo, dirs_s, origin, R = model.render_lidar(g, lidT, n_az=n_az)
            elev = model.cfg.beam_elev_deg or HDL32E_ELEV_DEG
            gt_range, gt_int = points_to_range_image(
                lidar[:, :3], origin, R, elev, n_az,
                extra=lidar[:, 4] / 255.0,       # nuScenes intensity is 0-255
            )
            lid_acc.add(range_image_metrics(bo.range_img, gt_range))
            # F-score, MedAE and the intensity channel, including the sweep
            # treated as a single-channel image.
            pred_int = (bo.feat[..., 0] if bo.feat is not None
                        else torch.zeros_like(bo.range_img))
            ext_acc.add(extended_sweep_metrics(
                bo.range_img, pred_int, gt_range, gt_int, lpips_fn=lpips_fn))

            hit = bo.range_img > 0.5
            if hit.any():
                pred_pts = origin.view(1, 3) + (
                    bo.range_img[hit].unsqueeze(-1)
                    * (dirs_s.to(dev)[hit] @ R.transpose(0, 1))
                )
                gt_hit = (gt_range > 0.5)
                gt_pts = lidar[:, :3]
                cd, a2b, b2a = chamfer(pred_pts, gt_pts)
                lid_acc.add({"chamfer": cd, "cd_pred2gt": a2b, "cd_gt2pred": b2a})
                occ_acc.add(occupancy_iou(pred_pts, gt_pts, model.cfg.bounds))

        if dump_dir and pos < 8:
            _dump(dump_dir, pos, pred, gt, is_in, out, batch)
        if (pos + 1) % log_every == 0:
            print(f"  {pos+1}/{n}  {(time.time()-t0)/(pos+1):.2f}s/sample", flush=True)

    return {
        "nvs": img_acc_nvs.mean(),
        "recon": img_acc_rec.mean(),
        "n_nvs": img_acc_nvs.n.get("psnr", 0),
        "n_recon": img_acc_rec.n.get("psnr", 0),
        "depth": dep_acc.mean(),
        "lidar": lid_acc.mean(),
        "occupancy": occ_acc.mean(),
        "beam_map": beam_acc.mean(),
        "sweep_ext": ext_acc.mean(),
        "n_samples": n,
    }


def _dump(d, i, pred, gt, is_in, out, batch):
    import cv2
    import numpy as np

    os.makedirs(d, exist_ok=True)
    j = int((~is_in).nonzero()[0]) if (~is_in).any() else 0
    rows = []
    for idx, tag in ((0, "recon"), (j, "nvs")):
        a = (pred[idx].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        b = (gt[idx].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        rows.append(np.concatenate([b, a], 1))
    dep = out["student"]["depth"][0, 0, 0].cpu().numpy()
    dv = cv2.applyColorMap(
        (np.clip(dep, 0, 60) / 60 * 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    dv = np.concatenate([dv, dv], 1)
    grid = np.concatenate(rows + [cv2.cvtColor(dv, cv2.COLOR_BGR2RGB)], 0)
    cv2.imwrite(os.path.join(d, f"sample_{i:03d}.jpg"),
                cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--n-az", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=192)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--target-mode", default=None, choices=["keyframe", "sweep"],
                    help="novel-view targets at keyframe rate (2 Hz, ~1.2 m of "
                         "ego motion) or camera-sweep rate (~12 Hz, ~0.12 m), "
                         "the latter matching the published nuScenes protocol")
    ap.add_argument("--sweep-offset", type=int, default=None)
    ap.add_argument("--dataset", default=None, choices=["nuscenes", "waymo"],
                    help="which version to evaluate; defaults to the checkpoint's")
    ap.add_argument("--index", default=None,
                    help="override the dataset index, so models trained on "
                         "different subsets can be scored on one common val set")
    args = ap.parse_args()

    dev = "cuda"
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = load_config(args.config) if args.config else sd["cfg"]

    mcfg = ModelCfg(**cfg["model"])
    mcfg.n_attr = infer_n_attr(sd["model"], mcfg.n_attr)
    mcfg.use_teacher = False  # deployment configuration

    which = args.dataset or cfg.get("dataset", "nuscenes")
    dcfg = dict(cfg["data"])
    if args.index:
        dcfg["index"] = args.index
    if args.target_mode:
        dcfg["target_mode"] = args.target_mode
    if args.sweep_offset is not None:
        dcfg["sweep_offset"] = args.sweep_offset
    dcfg.setdefault("target_mode", "keyframe")
    dcfg.setdefault("sweep_offset", 1)
    ds, sensor = build_dataset(dcfg, args.split, which)
    if sensor["beam_elev_deg"] is not None:
        mcfg.beam_elev_deg = sensor["beam_elev_deg"]
    mcfg.n_rings = sensor["n_rings"]
    print(f"{which} {args.split}: {len(ds)} bins, {sensor['n_rings']} beams")

    model = LGAD3D(mcfg).to(dev)
    state = {k: v for k, v in sd["model"].items() if not k.startswith("teacher.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {args.ckpt} (missing {len(missing)}, unexpected {len(unexpected)})")

    import lpips as _l

    lp = _l.LPIPS(net="vgg").to(dev)

    res = evaluate(model, ds, dev, args.max_samples, not args.no_lidar,
                   args.n_az, args.topk, lp, args.dump)
    res["ckpt"] = args.ckpt
    res["split"] = args.split
    res["tag"] = args.tag
    print(json.dumps(res, indent=2))
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"eval_{args.split}{args.tag}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
