"""Per-scene metrics for every validation scene, tagged with nuScenes conditions.

One bin per scene at a fixed time offset, so the conditional splits compare
like with like. Feeds both the aggregate condition tables and the scene
selection for the qualitative comparison panels.
"""
from __future__ import annotations
import argparse, json, re, importlib.util, sys
import torch

spec = importlib.util.spec_from_file_location("qp", "scripts/make_qualitative_panel.py")
qp = importlib.util.module_from_spec(spec); sys.modules["qp"] = qp
spec.loader.exec_module(qp)

from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.eval.metrics import (psnr, ssim, points_to_range_image,
                                 extended_sweep_metrics, depth_metrics)
from lgad3d.render.beam_render import HDL32E_ELEV_DEG

ROOT = "/home/arezaei/datasets/nuscenes_trainval/v1.0-trainval"


def scene_tags():
    sc = json.load(open(f"{ROOT}/scene.json"))
    logs = {l["token"]: l["location"]
            for l in json.load(open(f"{ROOT}/log.json"))}
    out = {}
    for s in sc:
        d = s["description"].lower()
        out[s["name"]] = {
            "description": s["description"],
            "rain": "rain" in d,
            "night": "night" in d,
            "intersection": "intersection" in d,
            "construction": "construction" in d or "cones" in d,
            "location": logs[s["log_token"]],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp/lgad_final/last.pth")
    ap.add_argument("--out", default="results/data/per_scene_conditions.json")
    ap.add_argument("--t-offset", type=float, default=5.0)
    ap.add_argument("--topk", type=int, default=512)
    args = ap.parse_args()

    dev = "cuda"
    model, cfg = qp.load_model(args.ckpt, dev)
    ds = NuScenesBins(DataCfg(**cfg["data"], split="val"))
    picks = qp.pick_scenes(ds, 10**6, args.t_offset)        # every scene
    tags = scene_tags()
    V = 6
    rows = []
    for k, (s, i, _, dt) in enumerate(picks):
        b = collate([ds[i]])
        for kk, v in b.items():
            if isinstance(v, torch.Tensor):
                b[kk] = v.to(dev)
        lidar = b["lidar_ref"][0].to(dev)
        with torch.no_grad():
            o = model(b, want_teacher=False, render=True, topk=args.topk)
            g = o["scenes"][0]
            lidT = b.get("lidar_T_calib", b["lidar_T"])[0]
            bo, dirs_s, origin, R = model.render_lidar(g, lidT, n_az=1024)
            elev = model.cfg.beam_elev_deg or HDL32E_ELEV_DEG
            gt_r, gt_i = points_to_range_image(lidar[:, :3], origin, R, elev, 1024,
                                               extra=lidar[:, 4] / 255.0)
            pi = bo.feat[..., 0] if bo.feat is not None else torch.zeros_like(bo.range_img)
            ext = extended_sweep_metrics(bo.range_img, pi, gt_r, gt_i)

        pred, gt = o["render_rgb"][0].clamp(0, 1), b["tgt_image"][0]
        p, ss = psnr(pred, gt), ssim(pred, gt)
        dm = depth_metrics(o["student"]["depth"][0, :, 0],
                           b["sparse_depth"][0, :, 0], b["sparse_valid"][0, :, 0].bool())
        rows.append(dict(
            scene=s, bin=i, t=dt,
            psnr_pooled=float(p.mean()), psnr_nvs=float(p[V:].mean()),
            psnr_recon=float(p[:V].mean()),
            psnr_front_nvs=float(p[V + 0]), ssim_pooled=float(ss.mean()),
            abs_rel=dm.get("abs_rel"), depth_rmse=dm.get("rmse"),
            depth_medae=dm.get("medae"),
            f_score=ext.get("f_score"), hit_recall=ext.get("hit_recall"),
            range_rmse=ext.get("range_rmse"), range_medae=ext.get("range_medae"),
            n_returns=int(lidar.shape[0]),
            **{kk: vv for kk, vv in tags.get(s, {}).items()}))
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(picks)}", flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}  ({len(rows)} scenes)")


if __name__ == "__main__":
    main()
