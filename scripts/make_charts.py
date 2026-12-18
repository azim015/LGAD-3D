"""Charts for the results and discussion, from saved logs and diagnostics.

Every panel reads a file under results/data/ or an experiment log, so nothing
here depends on a GPU or on re-running a model.
"""
from __future__ import annotations

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "results/figures"
DATA = "results/data"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})
C = ["#2f6f9f", "#c4622d", "#4a8f5b", "#8a5fa8", "#b03a48", "#7a7a7a"]


def save(fig, name, caption=""):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    if caption:
        open(f"{OUT}/{name}.txt", "w").write(caption.strip() + "\n")
    print(f"wrote {OUT}/{name}.{{png,pdf}}")


def parse_log(path, phase="full"):
    """Pull the per-step loss terms out of a training log."""
    if not os.path.exists(path):
        return {}
    steps, terms = [], {}
    pat = re.compile(rf"^\[{phase}\]\s+(\d+)/(\d+)\s")
    for line in open(path):
        m = pat.match(line)
        if not m:
            continue
        steps.append(int(m.group(1)))
        for k, v in re.findall(r"(\w+)=([-\d.eE+]+)", line):
            if k == "lr":
                continue
            try:
                terms.setdefault(k, []).append(float(v))
            except ValueError:
                pass
    n = len(steps)
    return {"steps": steps, **{k: v for k, v in terms.items() if len(v) == n}}


# ---------------------------------------------------------------- F11 / F12

def f11_training_curves():
    runs = [("stage 1 (ViT-S, 170 sc)", "exp/lgad_v3/run.log"),
            ("stage 2 (ViT-B, 765 sc)", "exp/lgad_stage2/run.log"),
            ("stage 4 (ViT-B, no sky)", "exp/lgad_stage4/run.log"),
            ("stage 5 (ViT-S, 765 sc)", "exp/lgad_stage5/run.log")]
    keys = [("r_l1", "render L1"), ("r_ssim", "render 1-SSIM"),
            ("r_lpips", "render LPIPS"), ("measured", "measured depth (Huber)")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    for ax, (k, lab) in zip(axes.ravel(), keys):
        for i, (tag, p) in enumerate(runs):
            d = parse_log(p)
            if k in d:
                ax.plot(d["steps"], d[k], color=C[i], lw=1.2, label=tag)
        ax.set_title(lab)
        ax.set_xlabel("full-phase step")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Training curves, Gaussian/rendering phase", y=1.0)
    save(fig, "F11_training_curves", """
Rendering and depth losses during the Gaussian phase. Stage 5 fits the training
targets at least as well as stage 1 (lower render L1), yet scores ~2.4 dB lower
at evaluation, which is what first indicated the regression was not a fitting
failure.""")


def f12_loss_decomposition():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (tag, p) in zip(axes, [("stage 4 (ViT-B, 765 sc)", "exp/lgad_stage4/run.log"),
                                   ("stage 5 (ViT-S, 765 sc)", "exp/lgad_stage5/run.log")]):
        d = parse_log(p)
        for i, k in enumerate(["measured", "lidar", "align", "guide", "coverage", "reg"]):
            if k in d:
                ax.plot(d["steps"], d[k], color=C[i % len(C)], lw=1.1, label=k)
        ax.set_yscale("log")
        ax.set_title(tag)
        ax.set_xlabel("full-phase step")
    axes[0].set_ylabel("loss term (log scale)")
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("Objective decomposition (Eq. 10 terms)", y=1.02)
    save(fig, "F12_loss_decomposition", """
Individual terms of the training objective. The measured-depth and LiDAR terms
dominate; the attention-alignment term falls steadily, confirming the
distillation is active throughout rather than saturating early.""")


# ---------------------------------------------------------------------- F13

def f13_per_scene():
    f = f"{DATA}/per_scene.json"
    if not os.path.exists(f):
        print("  [skip] F13: no per_scene.json")
        return
    d = json.load(open(f))
    order = [k for k in ("stage1_vits_170sc", "stage5_vits_765sc", "lidar_on_4k",
                         "lidar_off_4k") if k in d]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for i, k in enumerate(order):
        v = np.array([r["recon_psnr"] for r in d[k]])
        axes[0].plot(np.sort(v), np.linspace(0, 1, len(v)), color=C[i], lw=1.6,
                     label=f"{k}  (mean {v.mean():.2f})")
    axes[0].set_xlabel("per-scene reconstruction PSNR (dB)")
    axes[0].set_ylabel("cumulative fraction of scenes")
    axes[0].set_title("Distribution over 60 validation scenes")
    axes[0].legend(fontsize=7, loc="lower right")

    if "stage1_vits_170sc" in d and "lidar_off_4k" in d:
        a = np.array([r["recon_psnr"] for r in d["stage1_vits_170sc"]])
        b = np.array([r["recon_psnr"] for r in d["lidar_off_4k"]])
        n = min(len(a), len(b))
        delta = b[:n] - a[:n]
        axes[1].bar(range(n), np.sort(delta), color=np.where(np.sort(delta) > 0, C[2], C[1]))
        axes[1].axhline(0, color="k", lw=0.8)
        axes[1].set_xlabel("validation scene (sorted)")
        axes[1].set_ylabel("PSNR delta (dB)")
        axes[1].set_title(f"best model - stage 1   (mean {delta.mean():+.2f} dB, "
                          f"better in {(delta > 0).sum()}/{n})")
    save(fig, "F13_per_scene_distribution", """
Per-scene reconstruction PSNR. The curves are near-parallel, so differences
between runs are uniform shifts rather than a tail of broken frames -- which is
how the earlier 3 dB estimate was traced to an unrepresentative evaluation
subsample rather than to a failure mode.""")


# ---------------------------------------------------------------------- F14

def f14_topk():
    f = f"{DATA}/topk_sweep.json"
    if not os.path.exists(f):
        print("  [skip] F14: no topk_sweep.json")
        return
    rows = json.load(open(f))["rows"]
    fig, ax1 = plt.subplots(figsize=(5.6, 3.6))
    ax2 = ax1.twinx()
    ax2.grid(False)
    for i, cull in enumerate(sorted({r["min_opacity"] for r in rows})):
        sel = sorted([r for r in rows if r["min_opacity"] == cull], key=lambda r: r["topk"])
        tk = [r["topk"] for r in sel]
        ax1.plot(tk, [r["psnr"] for r in sel], "o-", color=C[i], lw=1.6,
                 label=f"PSNR, cull>{cull}")
        ax2.plot(tk, [r["alpha"] for r in sel], "s--", color=C[i], lw=1.0, alpha=0.6,
                 label=f"alpha, cull>{cull}")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("per-tile compositing budget (topk)")
    ax1.set_ylabel("PSNR (dB)")
    ax2.set_ylabel("accumulated alpha")
    ax1.legend(fontsize=7, loc="lower right")
    ax2.legend(fontsize=7, loc="upper left")
    ax1.set_title("Compositing budget vs quality")
    save(fig, "F14_topk_opacity_sweep", """
Rendered quality against the per-tile compositing budget, with and without
culling near-transparent primitives before binning. Transparent primitives
occupy topk slots ahead of the opaque surface behind them, so the front-most
real surface gets truncated away; culling is nearly free and recovers most of
the loss. Gaussian density is bounded by this budget, not by the anchor count.""")


# ---------------------------------------------------------------------- F15

def f15_lidar_pr():
    f = f"{DATA}/lidar_pr.json"
    if not os.path.exists(f):
        print("  [skip] F15: no lidar_pr.json")
        return
    d = json.load(open(f))
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for i, (tag, rows) in enumerate(d.items()):
        r = [x["hit_recall"] for x in rows]
        m = [x["range_mae"] for x in rows]
        ax.plot(r, m, "o-", color=C[i], lw=1.6, label=tag)
        for x in rows[::2]:
            ax.annotate(f"{x['alpha_threshold']:g}", (x["hit_recall"], x["range_mae"]),
                        fontsize=6, xytext=(3, 3), textcoords="offset points",
                        color=C[i])
    ax.set_xlabel("hit recall (fraction of measured beams answered)")
    ax.set_ylabel("range MAE on answered beams (m)")
    ax.set_title("LiDAR synthesis: accuracy vs recall")
    ax.legend(fontsize=7)
    save(fig, "F15_lidar_precision_recall", """
Accuracy against coverage for the synthesised sweep, swept over the beam
acceptance threshold (labelled). Range error conditioned on answered beams is
not a standalone number: a model answering few beams is graded only on the easy
subset. The operating point is a choice, not a property of the model.""")


# ---------------------------------------------------------------------- F22

def f22_beam_table():
    f = "cache/ring_elevation.npy"
    if not os.path.exists(f):
        print("  [skip] F22: no ring_elevation.npy")
        return
    emp = np.load(f)
    nominal = np.array([10.67 - 1.3333 * i for i in range(32)])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(range(32), emp, "o-", color=C[0], lw=1.6, ms=3, label="measured from nuScenes")
    axes[0].plot(range(32), nominal, "s--", color=C[1], lw=1.4, ms=3, label="datasheet order")
    axes[0].set_xlabel("ring index stored in LIDAR_TOP")
    axes[0].set_ylabel("beam elevation (deg)")
    axes[0].set_title("HDL-32E beam ordering")
    axes[0].legend(fontsize=7)
    axes[1].bar(range(32), np.abs(emp - nominal), color=C[3])
    axes[1].set_xlabel("ring index")
    axes[1].set_ylabel("|error| (deg)")
    axes[1].set_title(f"Consequence of assuming datasheet order (max {np.abs(emp-nominal).max():.1f} deg)")
    save(fig, "F22_beam_table_correction", """
nuScenes stores ring 0 as the *bottom* beam (-30.6 deg), the reverse of the
datasheet ordering. Assuming the datasheet order mis-indexes every beam, which
leaves range metrics looking plausible (both sides use the same table) while
making any pixel-to-beam comparison meaningless and, worse, binning each ray
against the candidate set of the opposite beam.""")


# -------------------------------------------------------------- F23 summary

def f23_summary():
    """One panel placing our runs against the published numbers."""
    import csv as _csv
    f = "results/tables/T1_main_comparison.csv"
    if not os.path.exists(f):
        print("  [skip] F23: no T1 csv")
        return
    rows = list(_csv.DictReader(open(f)))
    names = [r["method"] for r in rows]
    psnr = [float(r["PSNR"]) for r in rows]
    ours = ["ours" in n.lower() or "LGAD" in n for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh(range(len(names)), psnr,
            color=[C[0] if o else C[5] for o in ours])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("PSNR (dB), camera-only, sweep-rate protocol")
    ax.set_xlim(18, 27)
    for i, v in enumerate(psnr):
        ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_title("Where this work lands (blue = ours, 4-9% of the training data)")
    save(fig, "F23_headline_comparison", """
Headline comparison. Our rows use 765 of 850 scenes at most, and the stage-1 row
only 170; published rows used the full trainval split on far larger hardware and
are not re-run here.""")


if __name__ == "__main__":
    for fn in (f11_training_curves, f12_loss_decomposition, f13_per_scene,
               f14_topk, f15_lidar_pr, f22_beam_table, f23_summary):
        try:
            fn()
        except Exception as e:
            print(f"  [skip] {fn.__name__}: {type(e).__name__}: {e}")
