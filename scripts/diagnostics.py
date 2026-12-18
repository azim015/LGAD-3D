"""Reproduce the quantitative diagnostics behind the discussion, saving data.

Several findings in this project were established with one-off console
measurements.  This script re-runs them and writes JSON, so every claim in the
results write-up is backed by a file that can be re-plotted or re-checked:

  per_scene      per-scene PSNR distribution for several models -- distinguishes
                 a uniform quality shift from a tail of broken frames
  topk_sweep     accumulated alpha and PSNR against the per-tile compositing
                 budget and the opacity-cull threshold
  lidar_pr       the accuracy/recall trade-off of the synthesised sweep, swept
                 over the beam acceptance threshold
  region         PSNR split into sky and non-sky, which is where several
                 regressions turned out to live
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.eval.metrics import points_to_range_image, psnr, ssim
from lgad3d.models.envmap import background_for_view
from lgad3d.models.lgad import LGAD3D, ModelCfg
from lgad3d.render.beam_render import HDL32E_ELEV_DEG
from lgad3d.render.rasterizer import rasterize

DEV = "cuda"


def infer_n_attr(state, default):
    w = state.get("point_head.net.4.bias")
    return int(w.shape[0]) if w is not None else default


def load(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    mc = ModelCfg(**cfg["model"])
    mc.n_attr = infer_n_attr(sd["model"], mc.n_attr)
    mc.use_teacher = False
    m = LGAD3D(mc).to(DEV).eval()
    m.load_state_dict({k: v for k, v in sd["model"].items()
                       if not k.startswith("teacher.")}, strict=False)
    return m, cfg


def spread(n, total):
    return [round(k * (total - 1) / max(n - 1, 1)) for k in range(n)]


@torch.no_grad()
def per_scene(models, ds, n):
    out = {}
    idxs = spread(n, len(ds))
    for tag, ck in models.items():
        m, cfg = load(ck)
        rows = []
        for i in idxs:
            b = collate([ds[i]])
            for k, v in b.items():
                if isinstance(v, torch.Tensor):
                    b[k] = v.to(DEV)
            o = m(b, want_teacher=False, render=True, topk=cfg["render_topk"])
            p = psnr(o["render_rgb"][0].clamp(0, 1), b["tgt_image"][0])
            s = ssim(o["render_rgb"][0].clamp(0, 1), b["tgt_image"][0])
            V = b["image"].shape[1]
            rows.append({
                "scene": b["scene"][0], "idx": i,
                "recon_psnr": p[:V].mean().item(), "nvs_psnr": p[V:].mean().item(),
                "recon_ssim": s[:V].mean().item(), "nvs_ssim": s[V:].mean().item(),
            })
        out[tag] = rows
        print(f"  per_scene {tag}: {len(rows)} scenes", flush=True)
        del m
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def region_split(models, ds, n):
    """PSNR inside and outside the geometric sky mask, plus opacity statistics."""
    out = {}
    idxs = spread(n, len(ds))
    for tag, ck in models.items():
        m, cfg = load(ck)
        acc = {k: [] for k in ("sky", "nonsky", "alpha", "alpha_sky",
                               "opacity_med", "frac_transparent", "scale_mean", "n_gauss")}
        for i in idxs:
            b = collate([ds[i]])
            for k, v in b.items():
                if isinstance(v, torch.Tensor):
                    b[k] = v.to(DEV)
            o = m(b, want_teacher=False, render=True, topk=cfg["render_topk"])
            g = o["scenes"][0]
            sm = b["sky_mask"][0, :, 0]
            V = b["image"].shape[1]
            e = (o["render_rgb"][0, :V].clamp(0, 1) - b["tgt_image"][0, :V]).square().mean(1)
            acc["sky"].append(float(-10 * torch.log10(e[sm].mean().clamp(min=1e-10))))
            acc["nonsky"].append(float(-10 * torch.log10(e[~sm].mean().clamp(min=1e-10))))
            acc["alpha"].append(float(o["render_alpha"].mean()))
            acc["alpha_sky"].append(float(o["render_alpha"][0, :V, 0][sm].mean()))
            acc["opacity_med"].append(float(g.opacity.median()))
            acc["frac_transparent"].append(float((g.opacity < 0.02).float().mean()))
            acc["scale_mean"].append(float(g.scales.mean()))
            acc["n_gauss"].append(g.means.shape[0])
        out[tag] = {k: sum(v) / len(v) for k, v in acc.items()}
        print(f"  region {tag}: sky {out[tag]['sky']:.2f} non-sky {out[tag]['nonsky']:.2f}", flush=True)
        del m
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def topk_sweep(ckpt, ds, n, topks=(128, 192, 256, 384, 512, 768, 1024), culls=(0.0, 0.02)):
    """Compositing budget vs quality: the per-tile `topk` truncates the
    front-most opaque surface when transparent primitives occupy its slots."""
    m, cfg = load(ckpt)
    idxs = spread(n, len(ds))
    rows = []
    for cull in culls:
        m.cfg.min_opacity = cull
        for tk in topks:
            P, A, K = [], [], []
            for i in idxs:
                b = collate([ds[i]])
                for k, v in b.items():
                    if isinstance(v, torch.Tensor):
                        b[k] = v.to(DEV)
                o = m(b, want_teacher=False, render=False)
                g = m.build_scene(o["student"], b, 0)
                env = m.envmap(o["student"]["app_tokens"])[0] if m.envmap else None
                V = b["image"].shape[1]
                pr, al = [], []
                for j in range(V):
                    r = rasterize(g.means, g.scales, g.quats, g.opacity, g.color,
                                  b["tgt_ref2cam"][0, j], b["tgt_K"][0, j], 224, 406,
                                  topk=tk, min_opacity=cull)
                    img = r.rgb
                    if env is not None:
                        img = img + (1 - r.alpha) * background_for_view(
                            env, b["tgt_ref2cam"][0, j], b["tgt_K"][0, j], 224, 406)
                    pr.append(img.clamp(0, 1))
                    al.append(float(r.alpha.mean()))
                P.append(psnr(torch.stack(pr), b["tgt_image"][0, :V]).mean().item())
                A.append(sum(al) / len(al))
                K.append(g.means.shape[0])
            rows.append({"topk": tk, "min_opacity": cull,
                         "psnr": sum(P) / len(P), "alpha": sum(A) / len(A),
                         "n_gauss": int(sum(K) / len(K))})
            print(f"  topk={tk} cull={cull}: PSNR {rows[-1]['psnr']:.2f} "
                  f"alpha {rows[-1]['alpha']:.3f}", flush=True)
    del m
    torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def lidar_pr(models, ds, n, thresholds=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)):
    """Accuracy against recall for the synthesised sweep.  Range error is
    conditioned on the beams a model answers, so the two must be read together."""
    out = {}
    idxs = spread(n, len(ds))
    for tag, ck in models.items():
        m, cfg = load(ck)
        rows = []
        for th in thresholds:
            rec, mae, rmse = [], [], []
            for i in idxs:
                b = collate([ds[i]])
                for k, v in b.items():
                    if isinstance(v, torch.Tensor):
                        b[k] = v.to(DEV)
                lid = b["lidar_ref"][0].to(DEV)
                o = m(b, want_teacher=False, render=False)
                g = m.build_scene(o["student"], b, 0)
                lidT = b.get("lidar_T_calib", b["lidar_T"])[0]
                bo, dirs_s, origin, R = m.render_lidar(g, lidT, n_az=1024)
                gt = points_to_range_image(lid[:, :3], origin, R, HDL32E_ELEV_DEG, 1024)
                gt_hit = (gt > 0.5) & (gt < 80.0)
                pr_hit = bo.alpha > th
                both = gt_hit & pr_hit & (bo.range_img > 0.5)
                rec.append((both.sum() / gt_hit.sum().clamp(min=1)).item())
                if both.sum() > 0:
                    e = bo.range_img[both] - gt[both]
                    mae.append(e.abs().mean().item())
                    rmse.append(e.square().mean().sqrt().item())
            rows.append({"alpha_threshold": th,
                         "hit_recall": sum(rec) / len(rec),
                         "range_mae": sum(mae) / max(len(mae), 1),
                         "range_rmse": sum(rmse) / max(len(rmse), 1)})
            print(f"  {tag} th={th}: recall {rows[-1]['hit_recall']:.3f} "
                  f"MAE {rows[-1]['range_mae']:.2f}", flush=True)
        out[tag] = rows
        del m
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/data")
    ap.add_argument("--n-scenes", type=int, default=60)
    ap.add_argument("--n-small", type=int, default=10)
    ap.add_argument("--index", default="cache/index_full_sw.pkl")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None,
                    help="restrict to these model keys (default: all available)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    models = {
        "stage1_vits_170sc": "exp/lgad_v3/last.pth",
        "stage2_vitb_765sc": "exp/lgad_stage2/last.pth",
        "stage4_vitb_nosky": "exp/lgad_stage4/last.pth",
        "stage5_vits_765sc": "exp/lgad_stage5/last.pth",
        "lidar_off_4k": "exp/abl_lidar_off/last.pth",
        "lidar_on_4k": "exp/abl_lidar_on/last.pth",
        "best_nvs_10k": "exp/C_transparency/last.pth",
        "best_geom_24k": "exp/lgad_final/last.pth",
    }
    models = {k: v for k, v in models.items() if os.path.exists(v)}
    if args.models:
        models = {k: v for k, v in models.items() if k in args.models}
    ds = NuScenesBins(DataCfg(index=args.index, split="val", target_mode="sweep"))
    print(f"val bins {len(ds)}; models {list(models)}", flush=True)

    want = args.only or ["per_scene", "region", "topk_sweep", "lidar_pr"]
    if "per_scene" in want:
        f = f"{args.out}/per_scene.json"
        prev = json.load(open(f)) if os.path.exists(f) else {}
        prev.update(per_scene(models, ds, args.n_scenes))   # merge, never clobber
        json.dump(prev, open(f, "w"), indent=1)
    if "region" in want:
        json.dump(region_split(models, ds, args.n_scenes // 2),
                  open(f"{args.out}/region_split.json", "w"), indent=1)
    if "topk_sweep" in want:
        best = models.get("lidar_off_4k") or next(iter(models.values()))
        json.dump({"ckpt": best, "rows": topk_sweep(best, ds, args.n_small)},
                  open(f"{args.out}/topk_sweep.json", "w"), indent=1)
    if "lidar_pr" in want:
        sel = {k: v for k, v in models.items()
               if k in ("stage1_vits_170sc", "stage4_vitb_nosky", "lidar_on_4k", "lidar_off_4k")}
        json.dump(lidar_pr(sel, ds, args.n_small),
                  open(f"{args.out}/lidar_pr.json", "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
