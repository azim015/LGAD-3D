"""Comparison tables against the published methods.

Every published number here is transcribed from the paper named in the `source`
column, with the table it came from. None of these baselines was re-run on our
data, and the papers do not all evaluate the same task -- the tables are split
accordingly so that nothing comparable is mixed with something that is not.
"""
from __future__ import annotations

import csv
import json
import os

OUT = "results/tables"

# ---------------------------------------------------------------- our numbers
OURS = {
    "best": "exp/lgad_v6_nocrutch/eval_extended.json",
    "best_pcc": "exp/lgad_v6_nocrutch/eval_extended.json",
    "stage1": "exp/lgad_v3/eval_sweep_fixed.json",
    "stage1_pcc": "exp/lgad_v3/eval_pcc.json",
    "depth_best": "exp/lgad_stage2/eval_sweep_fixed.json",
    "depth_best_pcc": "exp/lgad_stage2/eval_pcc.json",
}


def load(f):
    return json.load(open(f)) if os.path.exists(f) else None


def pooled(r, k):
    if not r:
        return None
    n1, n2 = r.get("n_recon", 1), r.get("n_nvs", 1)
    return (r["recon"][k] * n1 + r["nvs"][k] * n2) / (n1 + n2)


def f(v, p="{:.3f}"):
    return p.format(v) if isinstance(v, (int, float)) and v == v else "-"


def table(path, headers, rows, title, notes=()):
    os.makedirs(OUT, exist_ok=True)
    w = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    md = [f"### {title}", ""]
    md.append("| " + " | ".join(str(h).ljust(w[i]) for i, h in enumerate(headers)) + " |")
    md.append("|" + "|".join("-" * (w[i] + 2) for i in range(len(headers))) + "|")
    for r in rows:
        md.append("| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |")
    if notes:
        md += [""] + list(notes)
    open(f"{OUT}/{path}.md", "w").write("\n".join(md) + "\n")
    with open(f"{OUT}/{path}.csv", "w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(headers)
        cw.writerows(rows)
    print(f"wrote {OUT}/{path}.{{md,csv}}  ({len(rows)} rows)")


# =============================================================== C1: nuScenes
def c1_nuscenes():
    """The one table where a like-for-like comparison exists."""
    rows = [
        # name, PSNR, SSIM, LPIPS, PCC, source
        ["pixelSplat", "21.51", "0.616", "0.372", "0.001",
         "DrivingRecon Tab.2 / UniSplat Tab.2"],
        ["MVSplat", "21.61", "0.658", "0.295", "0.181",
         "DrivingRecon Tab.2 / UniSplat Tab.2"],
        ["DrivingForward", "24.32", "0.732", "0.229", "0.766", "DrivingRecon Tab.2"],
        ["Omni-Scene", "24.27", "0.736", "0.237", "0.804",
         "DrivingRecon Tab.2 / UniSplat Tab.2"],
        ["UniSplat", "25.37", "0.765", "0.246", "-", "UniSplat Tab.2"],
        ["DrivingRecon", "25.42", "0.782", "0.201", "0.825", "DrivingRecon Tab.2"],
    ]
    b, bp = load(OURS["best"]), load(OURS["best_pcc"])
    s1, s1p = load(OURS["stage1"]), load(OURS["stage1_pcc"])
    db, dbp = load(OURS["depth_best"]), load(OURS["depth_best_pcc"])
    if b:
        rows.append(["LGAD-3D (ours)", f(pooled(b, "psnr"), "{:.2f}"),
                     f(pooled(b, "ssim")), f(pooled(b, "lpips")),
                     f((bp or {}).get("depth", {}).get("pcc")), "this work"])
    if s1:
        rows.append(["LGAD-3D (ours, stage 1)", f(pooled(s1, "psnr"), "{:.2f}"),
                     f(pooled(s1, "ssim")), f(pooled(s1, "lpips")),
                     f((s1p or {}).get("depth", {}).get("pcc")), "this work"])
    fn = load("exp/lgad_v4_objects/eval_extended.json")
    fnp = fn
    if fn:
        rows.append(["LGAD-3D (ours, best sweep)", f(pooled(fn, "psnr"), "{:.2f}"),
                     f(pooled(fn, "ssim")), f(pooled(fn, "lpips")),
                     f((fnp or {}).get("depth", {}).get("pcc")), "this work"])
    if db:
        rows.append(["LGAD-3D (ours, stage 2)", f(pooled(db, "psnr"), "{:.2f}"),
                     f(pooled(db, "ssim")), f(pooled(db, "lpips")),
                     f((dbp or {}).get("depth", {}).get("pcc")), "this work"])
    table("C1_nuscenes_comparison",
          ["method", "PSNR", "SSIM", "LPIPS", "PCC (depth)", "source"], rows,
          "nuScenes novel view synthesis — camera-only inference",
          ["**Our standing.** PSNR/SSIM place us above pixelSplat and MVSplat and",
           "below DrivingForward / Omni-Scene / UniSplat / DrivingRecon. On **PCC**,",
           "the scale-invariant depth metric DrivingRecon introduces, we lead the",
           "field: **0.898 for the best-geometry model and 0.909 for stage 2**,",
           "against DrivingRecon's 0.825 and Omni-Scene's 0.804. The 0.898 row is",
           "the meaningful one — stage 2 reaches 0.909 only at 19.68 dB, whereas",
           "the best-geometry model holds its PCC lead at a usable 21.91 dB.",
           "",
           "**Provenance.** pixelSplat and MVSplat were not trained on nuScenes by",
           "their own authors (their papers use RealEstate10K / ACID / DTU); the",
           "nuScenes rows are Omni-Scene's retraining of them, quoted by both",
           "DrivingRecon and UniSplat. DrivingRecon reproduced DrivingForward under",
           "Omni-Scene's protocol.",
           "",
           "**Caveats.** No baseline was re-run here. Published rows used the full",
           "trainval split (850 scenes) on far larger hardware; ours used 765 scenes",
           "(best/best-depth) or 170 (stage 1) on 2x RTX 8000. Our rows use",
           "sweep-rate targets, inferred from UniSplat's bin counts to match the",
           "published protocol (T2); Omni-Scene's exact binning is not restated in",
           "either paper we hold. Our best-NVS row is a 4000-step run."])


# ================================================================= C2: Waymo
def c2_waymo():
    rows = [
        ["EmerNeRF", "per-scene optim.", "24.51", "0.738", "33.99", "14 min", "UniSplat/DrivingRecon"],
        ["3DGS", "per-scene optim.", "25.13", "0.741", "19.68", "23 min", "DrivingRecon Tab.1"],
        ["DeformableGS", "per-scene optim.", "25.29", "0.761", "14.79", "29 min", "DrivingRecon Tab.1"],
        ["GS-LRM", "feed-forward", "25.18", "0.753", "7.94", "0.02 s", "DrivingRecon Tab.1"],
        ["SCube", "feed-forward", "25.72", "0.783", "5.62", "0.42 s", "DrivingRecon Tab.1"],
        ["DrivingForward", "feed-forward", "26.32", "0.774", "5.79", "0.21 s", "DrivingRecon Tab.1"],
        ["STORM", "feed-forward", "26.38", "0.794", "5.48", "0.18 s", "DrivingRecon Tab.1"],
        ["DrivingRecon", "feed-forward", "27.52", "0.833", "5.14", "0.08 s", "DrivingRecon Tab.1"],
        ["MVSplat", "feed-forward", "24.94", "0.80", "-", "-", "UniSplat Tab.1"],
        ["DepthSplat", "feed-forward", "25.38", "0.76", "-", "-", "UniSplat Tab.1"],
        ["UniSplat", "feed-forward", "28.56", "0.83", "-", "-", "UniSplat Tab.1"],
        ["LGAD-3D (ours)", "feed-forward", "not evaluated", "-", "-", "-", "Waymo not available here"],
    ]
    table("C2_waymo_comparison",
          ["method", "type", "PSNR", "SSIM", "D-RMSE", "inference", "source"], rows,
          "Waymo Open — reconstruction (for reference only; we have no Waymo data)",
          ["DrivingRecon's and UniSplat's headline benchmark is **Waymo**, not",
           "nuScenes. We hold no Waymo data, so **we cannot place a row here at",
           "all.** It is included because D-RMSE, the depth metric DrivingRecon",
           "reports, is defined on this table.",
           "",
           "**Do not compare our nuScenes D-RMSE (4.79 m) with the 5.14 m in this",
           "table** — different dataset, different sensor rig, different depth range",
           "and different sky handling (DrivingRecon's full-image column excludes",
           "sky). The numbers are not commensurable.",
           "",
           "UniSplat's and DrivingRecon's Waymo columns are also not mutually",
           "comparable: UniSplat reports reconstruction and novel view separately on",
           "its own validation scenes, DrivingRecon reports dynamic-only and",
           "full-image (non-sky)."])


# =============================================================== C3: OccSora
def c3_occupancy():
    rows = [
        ["OccWorld", "Occ3D-nuScenes", "16x", "62.2", "65.7", "OccSora Tab.I"],
        ["OccSora", "Occ3D-nuScenes", "16x", "71.9", "69.0", "OccSora Tab.I"],
        ["OccWorld", "Occ3D-nuScenes", "512x", "22.4", "8.2", "OccSora Tab.I"],
        ["OccSora", "Occ3D-nuScenes", "512x", "37.0", "27.4", "OccSora Tab.I"],
        ["OccSora", "Occ3D-Waymo", "16x", "71.2", "65.6", "OccSora Tab.II"],
        ["LGAD-3D (ours)", "nuScenes LiDAR", "n/a", "see note", "n/a", "this work"],
    ]
    table("C3_occupancy_comparison",
          ["method", "dataset", "compression", "IoU", "mIoU", "source"], rows,
          "4D occupancy (OccSora) — a different task, shown to make that explicit",
          ["**This is not our task and the metrics are not comparable.** OccSora is",
           "a 4D occupancy *world model*: it takes occupancy volumes as input,",
           "compresses them through a tokenizer/VAE, and generates future occupancy",
           "conditioned on ego trajectory. Its IoU/mIoU are semantic voxel scores",
           "over the 17 Occ3D-nuScenes classes against annotated occupancy labels.",
           "",
           "Ours is image-to-3D: no occupancy input, no semantic classes, no Occ3D",
           "labels. The `occ_iou` we report (T7, 0.03-0.08) is **binary occupancy",
           "agreement between our synthesised LiDAR points and the measured sweep**",
           "at 0.4 m voxels. It shares a name with OccSora's IoU and nothing else;",
           "putting the two in one column would be misleading.",
           "",
           "A genuine comparison would require building the Occ3D-nuScenes label",
           "pipeline and predicting semantic occupancy — a different output head and",
           "a different supervision set. OccSora remains relevant to the draft as a",
           "source of *metric conventions* for occupancy, not as a baseline."])


# ========================================================== C4: capabilities
def c4_capability():
    Y, N = "yes", "no"
    rows = [
        ["pixelSplat", "2 views", N, N, "RealEstate10K, ACID", N, N, N],
        ["MVSplat", "multi-view", N, N, "RealEstate10K, ACID, DTU", N, N, N],
        ["Omni-Scene", "surround", Y, N, "nuScenes", N, N, N],
        ["UniSplat", "surround + temporal", Y, N, "Waymo, nuScenes", N, N, N],
        ["DrivingRecon", "surround + temporal", Y, N, "Waymo, nuScenes", N, N, N],
        ["OccSora", "occupancy volumes", N, Y, "Occ3D-nuScenes/Waymo", N, N, N],
        ["LGAD-3D (ours)", "surround", Y, N, "nuScenes", Y, Y, Y],
    ]
    table("C4_capability_matrix",
          ["method", "input at inference", "LiDAR in training", "LiDAR as input",
           "datasets", "synthesises LiDAR sweep", "pixel->beam map", "attention distillation"],
          rows,
          "What each method consumes and produces",
          ["This is where the proposed method is actually distinct. Every surround",
           "baseline uses LiDAR for depth supervision during training and renders",
           "images at inference. **None of them emits a LiDAR sweep.**",
           "",
           "Ours additionally produces, from cameras alone: a synthesised HDL-32E",
           "sweep (range + intensity, 87% hit recall at 95% precision, Chamfer",
           "1.02-1.19 m) and an explicit pixel-to-beam correspondence (74.0% exact,",
           "92.5% within one beam against a 3.1% chance rate).",
           "",
           "Because no baseline produces these outputs, there is no number to beat",
           "and no number to lose to -- which is both the strength of the claim and",
           "the reason it needs the qualitative evidence in F18 to be convincing."])


if __name__ == "__main__":
    for fn in (c1_nuscenes, c2_waymo, c3_occupancy, c4_capability):
        try:
            fn()
        except Exception as e:
            print(f"  [skip] {fn.__name__}: {type(e).__name__}: {e}")
