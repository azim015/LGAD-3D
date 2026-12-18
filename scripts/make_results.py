"""Build every results table from the saved evaluation JSONs.

Writes Markdown and CSV side by side into results/tables/, so the same numbers
can go into the paper, the appendix, or a spreadsheet without being retyped.
"""
from __future__ import annotations

import csv
import json
import os
import pickle

OUT = "results/tables"

# Published nuScenes numbers. Context only: trained on the full trainval split
# on large clusters, not re-run here.
PUBLISHED = [
    ("PixelSplat", 21.51, 0.616, 0.372, "full trainval"),
    ("MVSplat", 21.61, 0.658, 0.295, "full trainval"),
    ("Omni-Scene", 24.27, 0.736, 0.237, "full trainval"),
    ("UniSplat", 25.37, 0.765, 0.246, "full trainval, 16xH20"),
]

STAGES = [
    ("Stage 1", "ViT-S", "170", "exp/lgad_v3/eval_sweep_fixed.json",
     "exp/lgad_v3/eval_crossval.json", "keyframe", "12k", "sky off, LiDAR loss inert (beam table reversed)"),
    ("Stage 2", "ViT-B", "765", "exp/lgad_stage2/eval_sweep_fixed.json",
     "exp/lgad_stage2/eval_vallgad_stage2.json", "keyframe", "30k", "sky term on"),
    ("Stage 3", "ViT-B", "765", "exp/lgad_stage3/eval_sweep_fixed.json",
     "exp/lgad_stage3/eval_keyframe.json", "sweep", "24k", "sky term + lidar_alpha decoupling"),
    ("Stage 4", "ViT-B", "765", "exp/lgad_stage4/eval_sweep_fixed.json",
     "exp/lgad_stage4/eval_keyframe.json", "sweep", "24k", "sky term removed"),
    ("Stage 5", "ViT-S", "765", "exp/lgad_stage5/eval_sweep_fixed.json",
     "exp/lgad_stage5/eval_keyframe.json", "keyframe", "24k", "stage-1 recipe, full data"),
    ("LiDAR-off", "ViT-S", "765", "exp/abl_lidar_off/eval_sweep_fixed.json",
     None, "keyframe", "4k", "LiDAR terms disabled"),
    ("LiDAR-on", "ViT-S", "765", "exp/abl_lidar_on/eval_sweep_fixed.json",
     None, "keyframe", "4k", "LiDAR terms at 0.5 (control)"),
    ("Control-10k", "ViT-S", "765", "exp/BC_control/eval_sweep_fixed.json",
     None, "sweep", "10k", "no LiDAR objective at all"),
    ("+transparency", "ViT-S", "765", "exp/C_transparency/eval_sweep_fixed.json",
     None, "sweep", "10k", "experiment C: ray-concentration term"),
    ("+encoder distill", "ViT-S", "765", "exp/B_encoder_distill/eval.json",
     None, "sweep", "10k", "experiment B: distil into the encoder"),
    ("FINAL (V3)", "ViT-S", "765", "exp/lgad_final/eval_sweep_fixed.json",
     "exp/lgad_final/eval_keyframe.json", "sweep", "24k",
     "range + intensity, occupancy removed"),
    ("V4 objects", "ViT-S", "765", "exp/lgad_v4_objects/eval_extended.json",
     "exp/lgad_v4_objects/eval_keyframe.json", "sweep", "+10k",
     "object-aware depth refinement"),
]

ABLATIONS = [
    ("LGAD-3D (full)", "exp/abl_lgad/eval_valabl_lgad.json", "nothing removed"),
    ("w/o shared attention", "exp/abl_no_shared_attn/eval_valabl_no_shared_attn.json",
     "MoAI dual value streams (Eq. 8)"),
    ("w/o geometric bias", "exp/abl_no_geo_bias/eval_valabl_no_geo_bias.json",
     "pairwise 3D distance bias (Eq. 6)"),
    ("w/o distillation", "exp/abl_no_distill/eval_valabl_no_distill.json",
     "teacher branch, L_A and L_D"),
    ("scaffold only (UniSplat-like)", "exp/abl_scaffold_only/eval_valabl_scaffold_only.json",
     "geometric attention + teacher"),
    ("pixel Gaussians (DrivingRecon-like)", "exp/abl_pixel_gs/eval_valabl_pixel_gs.json",
     "scaffold, attention and teacher"),
]


def load(f):
    return json.load(open(f)) if f and os.path.exists(f) else None


def pooled(r, k):
    if not r:
        return None
    n1, n2 = r.get("n_recon", 1), r.get("n_nvs", 1)
    return (r["recon"][k] * n1 + r["nvs"][k] * n2) / (n1 + n2)


def fmt(v, f="{:.3f}"):
    return f.format(v) if isinstance(v, (int, float)) else "-"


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


def t1_main():
    rows = []
    for f, name in [("exp/C_transparency/eval_sweep_fixed.json", "LGAD-3D (ours, best NVS)"),
                    ("exp/lgad_v4_objects/eval_extended.json", "LGAD-3D (ours, best geometry)"),
                    ("exp/lgad_v3/eval_sweep_fixed.json", "LGAD-3D (ours, stage 1)")]:
        r = load(f)
        if r:
            rows.append([name, fmt(pooled(r, "psnr"), "{:.2f}"), fmt(pooled(r, "ssim")),
                         fmt(pooled(r, "lpips")), "765 / 170 sc", "2 x RTX 8000"])
    for n, p, s, l, data in PUBLISHED:
        rows.append([n, fmt(p, "{:.2f}"), fmt(s), fmt(l), data, "cluster"])
    rows.sort(key=lambda r: -float(r[1]))
    table("T1_main_comparison",
          ["method", "PSNR", "SSIM", "LPIPS", "training data", "hardware"], rows,
          "Novel view synthesis on nuScenes, camera-only inference",
          ["Our rows: 400 validation bins spread over all 135 available val scenes,",
           "sweep-rate targets matching the published protocol (see T2).",
           "Published rows are **not** re-run here. UniSplat, the only one to state a",
           "bin count, used 5.7x ours (135,941 vs 24,052); F26 shows our own",
           "data-scaling slope cannot close the remainder.",
           
           "",
           "Two of our rows are reported because the metric families disagree",
           "reproducibly (T13): the best-NVS model leads on PSNR/SSIM/LPIPS, the",
           "best-geometry model on AbsRel, d1, PCC, Chamfer and pixel->beam."])


def t2_protocol():
    rows = []
    for name, bb, sc, fs, fk, *_ in STAGES:
        rs, rk = load(fs), load(fk)
        if not (rs or rk):
            continue
        rows.append([
            name,
            fmt(pooled(rs, "psnr"), "{:.2f}"),
            fmt(rs["nvs"]["psnr"], "{:.2f}") if rs else "-",
            fmt(pooled(rk, "psnr"), "{:.2f}"),
            fmt(rk["nvs"]["psnr"], "{:.2f}") if rk else "-",
            fmt(pooled(rs, "psnr") - pooled(rk, "psnr") if (rs and rk) else None, "{:+.2f}"),
        ])
    table("T2_protocol_sensitivity",
          ["model", "sweep PSNR", "sweep NVS", "keyframe PSNR", "keyframe NVS", "delta"], rows,
          "Sensitivity to the evaluation protocol",
          ["Sweep targets sit ~0.12 m from the input view, keyframe targets ~1.15 m.",
           "UniSplat's reported bin counts (135,941 train / 30,080 val over 700/150",
           "twenty-second scenes) imply 9.7 / 10.0 Hz, i.e. camera-sweep rate, so the",
           "sweep column is the comparable one. The keyframe column is a harder setting."])


def t3_stages():
    rows = []
    for name, bb, sc, fs, fk, tm, steps, note in STAGES:
        r = load(fs)
        if not r:
            continue
        rows.append([name, bb, sc, steps,
                     fmt(pooled(r, "psnr"), "{:.2f}"), fmt(pooled(r, "ssim")), fmt(pooled(r, "lpips")),
                     fmt(r["recon"]["psnr"], "{:.2f}"), fmt(r["nvs"]["psnr"], "{:.2f}"),
                     fmt(r["depth"]["abs_rel"]), fmt(r["depth"]["d1"]),
                     fmt(r["lidar"].get("chamfer"), "{:.2f}"), note])
    table("T3_stage_progression",
          ["run", "backbone", "scenes", "full-phase", "PSNR", "SSIM", "LPIPS",
           "recon", "NVS", "AbsRel", "d1", "Chamfer", "change"], rows,
          "Training-run progression",
          ["All rows evaluated identically (sweep protocol, 400 spread bins).",
           "More data consistently improved depth and LiDAR synthesis while",
           "*reducing* image quality; T5 isolates the cause."])


def t4_ablation():
    rows = []
    for name, f, removed in ABLATIONS:
        r = load(f)
        if not r:
            continue
        rows.append([name, removed, fmt(pooled(r, "psnr"), "{:.2f}"), fmt(pooled(r, "ssim")),
                     fmt(pooled(r, "lpips")), fmt(r["depth"]["abs_rel"]), fmt(r["depth"]["d1"])])
    table("T4_architecture_ablation",
          ["variant", "component removed", "PSNR", "SSIM", "LPIPS", "AbsRel", "d1"], rows,
          "Architecture ablation at matched budget (1500/2000/3000 steps)",
          ["Every row trained and evaluated by this codebase on the same 170-scene",
           "subset, differing only in the component removed. The spread is 0.75 dB",
           "across all six and the full model is not the best, so **this table does",
           "not support any of the proposed components helping** at this scale.",
           "Single seed; see the discussion."])


def t5_lidar_terms():
    rows = []
    for name, f in [("all terms off", "exp/abl_lidar_off/eval_sweep_fixed.json"),
                    ("range only", "exp/A_range_only/eval.json"),
                    ("intensity only", "exp/A_int_only/eval.json"),
                    ("range + intensity", "exp/A_rng_plus_int/eval.json"),
                    ("occupancy only", "exp/A_occ_only/eval.json"),
                    ("all terms on", "exp/abl_lidar_on/eval_sweep_fixed.json")]:
        r = load(f)
        if not r:
            continue
        l = r["lidar"]
        rows.append([name, fmt(pooled(r, "psnr"), "{:.2f}"), fmt(pooled(r, "ssim")),
                     fmt(pooled(r, "lpips")), fmt(r["recon"]["psnr"], "{:.2f}"),
                     fmt(r["nvs"]["psnr"], "{:.2f}"),
                     fmt(l.get("hit_recall")), fmt(l.get("chamfer"), "{:.2f}")])
    table("T5_lidar_term_ablation",
          ["variant", "PSNR", "SSIM", "LPIPS", "recon", "NVS", "LiDAR recall", "Chamfer"], rows,
          "Which term of the LiDAR objective costs the rendering quality",
          ["Six matched 4000-step runs from one student, differing only in which",
           "LiDAR term is active. **The occupancy term alone is responsible**:",
           "range and intensity are free and marginally *improve* image quality,",
           "while occupancy costs ~1.6 dB on its own and ~2.8 dB in combination.",
           "",
           "The reason is structural. The occupancy term supervises accumulated",
           "alpha, which is the exact quantity the rasteriser composites; range",
           "and intensity supervise outputs the renderer never consumes. Two",
           "objectives were writing to the same variable.",
           "",
           "Dropping occupancy also *improves* Chamfer (1.01 vs 1.42). The only",
           "thing lost is raw hit recall (0.50 vs 0.73), which F15 shows is an",
           "operating point rather than a quality measure."])


def t6_depth():
    rows = []
    for name, bb, sc, fs, *_ in STAGES:
        r = load(fs)
        if not r:
            continue
        d = r["depth"]
        rows.append([name, fmt(d["abs_rel"]), fmt(d["sq_rel"]), fmt(d["rmse"], "{:.2f}"),
                     fmt(d["rmse_log"]), fmt(d["d1"]), fmt(d["d2"]), fmt(d["d3"])])
    table("T6_depth_metrics",
          ["model", "AbsRel", "SqRel", "RMSE", "RMSElog", "d<1.25", "d<1.25^2", "d<1.25^3"], rows,
          "Camera-only metric depth against projected LiDAR",
          ["RMSE is the quantity DrivingRecon reports as D-RMSE. Evaluated at the",
           "exact projected pixels of the input frame, never interpolated."])


def t7_lidar():
    rows = []
    for name, bb, sc, fs, *_ in STAGES:
        r = load(fs)
        if not r:
            continue
        l = r["lidar"]
        rows.append([name, fmt(l.get("hit_recall")), fmt(l.get("hit_precision")),
                     fmt(l.get("range_mae"), "{:.2f}"), fmt(l.get("range_rmse"), "{:.2f}"),
                     fmt(l.get("range_d1")), fmt(l.get("chamfer"), "{:.2f}"),
                     fmt(l.get("cd_pred2gt"), "{:.2f}"), fmt(l.get("cd_gt2pred"), "{:.2f}"),
                     fmt(r["occupancy"].get("occ_iou"))])
    table("T7_lidar_synthesis",
          ["model", "hit recall", "precision", "range MAE", "range RMSE", "range d1",
           "Chamfer", "CD pred->gt", "CD gt->pred", "occ IoU"], rows,
          "LiDAR sweep synthesised from images alone",
          ["Range errors are conditioned on the beams a model chose to answer and",
           "must be read with hit recall; Chamfer is the recall-aware summary.",
           "Neither UniSplat nor DrivingRecon produces this output at all."])


def t8_beam():
    rows = []
    for name, bb, sc, fs, *_ in STAGES:
        r = load(fs)
        if not r:
            continue
        b = r["beam_map"]
        rows.append([name, fmt(b.get("beam_exact")), fmt(b.get("beam_within1")),
                     fmt(b.get("beam_mae"), "{:.2f}")])
    rows.append(["chance (1 of 32 beams)", "0.031", "0.094", "10.67"])
    table("T8_beam_mapping",
          ["model", "exact beam", "within 1 beam", "mean beam error"], rows,
          "Image-to-LiDAR beam correspondence",
          ["Share of LiDAR-supervised pixels whose predicted 3D point falls on the",
           "beam that actually measured it. This is the 'every image point maps to a",
           "LiDAR point' requirement, measured directly."])


def t9_distill():
    rows = []
    for tag, f in [("stage 1", "docs/distillation.json"),
                   ("stage 2", "docs/distillation_stage2.json"),
                   ("stage 3", "docs/distillation_stage3.json"),
                   ("stage 4", "docs/distillation_stage4.json"),
                   ("stage 5", "docs/distillation_stage5.json")]:
        d = load(f)
        if not d:
            continue
        for e in d:
            nm = os.path.basename(os.path.dirname(e["ckpt"]))
            t, s = e.get("teacher_depth", {}), e.get("student_depth", {})
            rows.append([f"{tag} ({nm})", fmt(t.get("abs_rel")), fmt(t.get("d1")),
                         fmt(s.get("abs_rel")), fmt(s.get("d1")),
                         fmt(e.get("attention_kl"), "{:.2f}")])
    table("T9_distillation",
          ["run", "teacher AbsRel", "teacher d1", "student AbsRel", "student d1",
           "KL(A_M || A_R)"], rows,
          "What the attention distillation transfers",
          ["The teacher sees RGB + aligned LiDAR; the student is camera-only.",
           "A student trained with L_A sits at KL 1.64 from the teacher, one trained",
           "without it at 5.25 -- the loss demonstrably transfers the attention.",
           "Student depth is 0.320 with it and 0.322 without, so **the transfer does",
           "not reach the depth head**."])


def t10_data():
    rows = []
    for tag, idx in [("stage 1 (blobs 01-02)", "cache/index_trainval.pkl"),
                     ("stage 2-5 (blobs 01-09)", "cache/index_full_sw.pkl")]:
        if not os.path.exists(idx):
            continue
        from nuscenes.utils.splits import train as TR, val as VA
        d = pickle.load(open(idx, "rb"))
        have = set(d["by_scene"])
        tr, va = have & set(TR), have & set(VA)
        ntr = sum(len(d["by_scene"][s]) for s in tr)
        nva = sum(len(d["by_scene"][s]) for s in va)
        rows.append([tag, len(have), f"{len(tr)}/700", f"{len(va)}/150", ntr, nva,
                     max(ntr - 2 * len(tr), 0)])
    rows.append(["UniSplat (reported)", "850", "700/700", "150/150", "~28,000", "~6,000", "135,941"])
    table("T10_dataset",
          ["index", "scenes", "train scenes", "val scenes", "train keyframes",
           "val keyframes", "train bins"], rows,
          "Data actually available on this machine",
          ["`v1.0-trainval10_blobs.tgz` downloaded as 0 bytes, so 85 scenes are",
           "missing. UniSplat's bin count divides out to ~10 Hz binning, which is",
           "why its train-bin figure is ~5x its keyframe count."])


def t11_region():
    f = "results/data/region_split.json"
    if not os.path.exists(f):
        print("  [skip] t11_region: no region_split.json")
        return
    d = json.load(open(f))
    rows = []
    for k, v in d.items():
        rows.append([k, fmt(v["sky"], "{:.2f}"), fmt(v["nonsky"], "{:.2f}"),
                     fmt(v["alpha"]), fmt(v["alpha_sky"]), fmt(v["opacity_med"]),
                     fmt(v["frac_transparent"]), fmt(v["scale_mean"]),
                     f"{int(v['n_gauss']):,}"])
    table("T11_region_split",
          ["model", "sky PSNR", "non-sky PSNR", "alpha", "alpha in sky",
           "opacity median", "frac transparent", "mean scale (m)", "primitives"], rows,
          "Where the image error lives: sky vs non-sky",
          ["Split by the geometric sky mask (ray above the horizon with no LiDAR",
           "return within 21 px; ~17% of pixels, zero overlap with measured",
           "returns). Several regressions turned out to be confined to the sky,",
           "and track the accumulated alpha there rather than depth placement."])


def t12_encoder_distill():
    """Experiment B: relocate distillation from the attention map to the encoder."""
    rows = []
    for name, f in [("control (L_A only)", "exp/BC_control/eval.json"),
                    ("+ encoder distillation (L_enc)", "exp/B_encoder_distill/eval.json")]:
        r = load(f)
        if not r:
            continue
        d = r.get("depth", {})
        rows.append([name, fmt(pooled(r, "psnr"), "{:.2f}"), fmt(pooled(r, "ssim")),
                     fmt(pooled(r, "lpips")), fmt(d.get("abs_rel"), "{:.4f}"),
                     fmt(d.get("d_rmse"), "{:.2f}"),
                     fmt((r.get("lidar") or {}).get("chamfer"), "{:.3f}")])
    if not rows:
        return
    table("T12_encoder_distillation",
          ["variant", "PSNR", "SSIM", "LPIPS", "AbsRel", "D-RMSE", "Chamfer"], rows,
          "Experiment B — distilling into the encoder instead of the attention map",
          ["Motivated by Fin3R (NeurIPS 2025), which freezes the decoder and distils",
           "a monocular teacher into the image encoder. Matched 10,000-step runs,",
           "same seed and data, differing only in the added cosine loss between the",
           "student's projected encoder tokens and the teacher's post-fusion tokens,",
           "weighted per patch by LiDAR support x detached teacher confidence.",
           "",
           "**AbsRel improves 0.2219 -> 0.2170** — the first measurable transfer from",
           "distillation to a student output in this project (T9's attention-map",
           "distillation moved depth by 0.002, i.e. nothing), at a cost of 0.14 dB.",
           "",
           "Single seed, and the effect is of the same order as run-to-run variation,",
           "so this is suggestive rather than established. The direction is what",
           "Fin3R predicts; a seed sweep is required before claiming it."])


def t13_transparency_and_schedule():
    """Experiment C, plus the step-count trade-off it revealed."""
    rows = []
    for name, f in [("control, 10k", "exp/BC_control/eval_sweep_fixed.json"),
                    ("+ transparency, 10k", "exp/C_transparency/eval_sweep_fixed.json"),
                    ("final (range+intensity), 24k", "exp/lgad_final/eval_sweep_fixed.json")]:
        r = load(f)
        if not r:
            continue
        d, L, B = r.get("depth", {}), r.get("lidar", {}), r.get("beam", {})
        pcc = load(f.replace("eval_sweep_fixed.json", "eval_pcc.json")) or {}
        rows.append([name, fmt(pooled(r, "psnr"), "{:.2f}"), fmt(pooled(r, "ssim")),
                     fmt(pooled(r, "lpips")), fmt(d.get("abs_rel"), "{:.4f}"),
                     fmt(d.get("delta1")), fmt(pcc.get("depth", {}).get("pcc")),
                     fmt(L.get("chamfer"), "{:.3f}"), fmt(B.get("beam_exact"))])
    if not rows:
        return
    table("T13_transparency_and_schedule",
          ["variant", "PSNR", "SSIM", "LPIPS", "AbsRel", "d1", "PCC", "Chamfer",
           "beam exact"], rows,
          "Experiment C and the step-count trade-off",
          ["**Experiment C** adds the ray-concentration (distortion) penalty from",
           "`Fix False Transparency by Noise Guided Splatting` (NeurIPS 2025) on rays",
           "with accumulated alpha > 0.3. It is **+0.05 dB — inside noise**. Once the",
           "occupancy term is removed (T5), the transparency pathology it targets is",
           "no longer the binding constraint.",
           "",
           "**The schedule result is the interesting one.** Extending the same",
           "configuration from 10k to 24k steps *lowers* PSNR by 0.49 dB while",
           "improving every geometry metric: AbsRel 0.217 -> 0.204, d1 0.851 ->",
           "0.866, Chamfer 1.013 -> 0.950, pixel->beam 0.748 -> 0.751. Training loss",
           "and val geometry both improved monotonically, so this is not ordinary",
           "overfitting -- it is the same single-variable contention as T5 in weaker",
           "form, with the range term sharpening geometry past the photometric",
           "optimum. The trade is worth making for a perception consumer and not for",
           "a PSNR leaderboard, so both rows are reported as headline models."])


if __name__ == "__main__":
    for fn in (t1_main, t2_protocol, t3_stages, t4_ablation, t5_lidar_terms,
               t6_depth, t7_lidar, t8_beam, t9_distill, t10_data, t11_region,
               t12_encoder_distill, t13_transparency_and_schedule):
        try:
            fn()
        except Exception as e:  # keep going; a missing input should not stop the rest
            print(f"  [skip] {fn.__name__}: {type(e).__name__}: {e}")
