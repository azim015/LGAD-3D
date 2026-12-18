"""Architecture figure for the paper (the draft's Figure 1 is a placeholder).

Two rows: the training-only multimodal branch on top, the camera-only
deployment path underneath, with the draft's equation numbers attached to the
blocks they implement.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = "results/figures"
TRAIN = "#c4622d"
SHARED = "#2f6f9f"
LOSS = "#4a8f5b"
GREY = "#6b6b6b"


def box(ax, x, y, w, h, text, color, fs=8, lw=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.010,rounding_size=0.018",
                                linewidth=lw, edgecolor=color,
                                facecolor=color + "16", zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color="#111", zorder=4, linespacing=1.4)
    return (x, y, w, h)


def arrow(ax, a, b, color=GREY, lw=1.4, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", color=color, lw=lw,
                                 linestyle=ls, mutation_scale=12, zorder=5,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L = lambda b: (b[0], b[1] + b[3] / 2)
T = lambda b: (b[0] + b[2] / 2, b[1] + b[3])
B = lambda b: (b[0] + b[2] / 2, b[1])


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.4, 6.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.0, 0.962, "LGAD-3D", fontsize=14, weight="bold", color="#111")
    ax.text(0.0, 0.922,
            "LiDAR-guided geometric attention distillation for image-only 3D scene reconstruction",
            fontsize=9.5, color="#444")

    # ================= row 1: training-only branch =================
    ax.text(0.0, 0.845, "TRAINING ONLY", fontsize=8, weight="bold", color=TRAIN)
    lid = box(ax, 0.00, 0.60, 0.145, 0.185,
              "LiDAR sweep\n+ per-return\nring index", TRAIN, fs=8.2)
    assoc = box(ax, 0.195, 0.60, 0.175, 0.185,
                "point $\\to$ pixel $\\to$ patch\n$\\to$ beam association\n\n"
                "motion compensation,\nprojection, patch index\nEq. 1–3", TRAIN, fs=7.6)
    teach = box(ax, 0.420, 0.60, 0.215, 0.185,
                "multimodal teacher branch\n\n"
                "point-to-patch attention pooling (Eq. 4)\n"
                "geometric-bias attention (Eq. 5–6)\n"
                "$\\to$ dense depth + confidence", TRAIN, fs=7.5)
    arrow(ax, R(lid), L(assoc), TRAIN)
    arrow(ax, R(assoc), L(teach), TRAIN)

    # ================= inputs =================
    img = box(ax, 0.015, 0.395, 0.145, 0.135,
              "6 surround RGB\nimages + fixed\ncalibration", SHARED, fs=8.2)
    arrow(ax, T(img), B(lid), SHARED, ls=(0, (3, 2)))
    ax.text(0.105, 0.556, "same frames", fontsize=6.8, color="#666",
            va="center", ha="left")

    # ================= row 2: deployment path =================
    ax.text(0.195, 0.282, "CAMERA-ONLY — ALL THAT INFERENCE NEEDS", fontsize=8,
            weight="bold", color=SHARED)
    stud = box(ax, 0.195, 0.075, 0.205, 0.185,
               "image-only student branch\n\n"
               "provisional depth $\\to$ anchors\n"
               "one attention map applied to\n"
               "appearance + geometry values\n(Eq. 8, after MoAI)", SHARED, fs=7.5)
    geo = box(ax, 0.425, 0.075, 0.115, 0.185,
              "dense metric\ndepth,\nconfidence,\nappearance\n\nEq. 9", SHARED, fs=7.8)
    scaf = box(ax, 0.565, 0.075, 0.125, 0.185,
               "sparse voxel\nscaffold\n\nconfidence-weighted\nfusion; never\nseeded by LiDAR",
               SHARED, fs=7.4)
    dec = box(ax, 0.715, 0.075, 0.125, 0.185,
              "dual Gaussian\ndecoder\n\npoint-anchored\n+ voxel-anchored\n+ background",
              SHARED, fs=7.4)
    arrow(ax, (img[0] + img[2], img[1] + 0.03), (stud[0], stud[1] + stud[3] * 0.55),
          SHARED, rad=-0.18)
    arrow(ax, R(stud), L(geo), SHARED)
    arrow(ax, R(geo), L(scaf), SHARED)
    arrow(ax, R(scaf), L(dec), SHARED)

    # ================= distillation =================
    arrow(ax, (teach[0] + teach[2] * 0.30, teach[1]),
          (stud[0] + stud[2] * 0.70, stud[1] + stud[3]), LOSS, lw=2.0)
    ax.text(0.455, 0.455,
            "$\\mathcal{L}_A$  attention KL,\n      confidence-weighted (Eq. 7)\n"
            "$\\mathcal{L}_D$  dense depth guidance",
            fontsize=7.8, color=LOSS, ha="left", va="center")

    # ================= outputs =================
    o1 = box(ax, 0.858, 0.075, 0.126, 0.085, "novel-view\nRGB + depth", SHARED, fs=7.6)
    o2 = box(ax, 0.858, 0.175, 0.126, 0.085,
             "synthesised LiDAR sweep\nrange + intensity", SHARED, fs=7.0)
    arrow(ax, (dec[0] + dec[2], 0.117), L(o1), SHARED)
    arrow(ax, (dec[0] + dec[2], 0.218), L(o2), SHARED)

    # ================= supervision =================
    sup = box(ax, 0.195, 0.00, 0.789, 0.050,
              "$\\mathcal{L}=\\lambda_L\\mathcal{L}_L+\\lambda_A\\mathcal{L}_A"
              "+\\lambda_D\\mathcal{L}_D+\\lambda_R\\mathcal{L}_R"
              "+\\lambda_C\\mathcal{L}_C+\\lambda_G\\mathcal{L}_G$  (Eq. 10)"
              "    +  coverage · confidence calibration · LiDAR range / occupancy / intensity",
              LOSS, fs=7.8, lw=1.2)

    # ================= legend =================
    for i, (c, t) in enumerate([
            (TRAIN, "training only"),
            (SHARED, "camera-only path"),
            (LOSS, "supervision")]):
        y = 0.252 - i * 0.038
        ax.plot([0.015, 0.052], [y, y], color=c, lw=2.4)
        ax.text(0.058, y, t, fontsize=7.4, va="center", color="#333")

    ax.text(0.015, 0.085,
            "At inference the teacher branch\nis never constructed and every\n"
            "teacher.* tensor is stripped\nfrom the checkpoint, so the\n"
            "camera-only claim is enforced\nby the code.",
            fontsize=6.8, color="#666", va="top", linespacing=1.45)

    fig.savefig(f"{OUT}/F21_architecture.png", bbox_inches="tight", dpi=220)
    fig.savefig(f"{OUT}/F21_architecture.pdf", bbox_inches="tight")
    plt.close(fig)
    open(f"{OUT}/F21_architecture.txt", "w").write(
        "Architecture of LGAD-3D. A multimodal teacher branch, present only "
        "during training, pools LiDAR returns into the image patches they "
        "project into (Eq. 4) and runs a geometric-bias attention over the "
        "surround patch grid (Eq. 5-6). Its attention map is distilled into the "
        "image-only student by a confidence-weighted KL (Eq. 7). The student "
        "applies a single attention map to both an appearance and a geometry "
        "value stream (Eq. 8, adapting MoAI's cross-modal attention "
        "instillation), predicts dense metric depth, lifts it into a sparse "
        "voxel scaffold, and decodes a Gaussian scene rendered both to novel "
        "views and -- by casting the real HDL-32E beam pattern through it -- to "
        "a synthesised LiDAR sweep.\n")
    print(f"wrote {OUT}/F21_architecture.{{png,pdf}}")


if __name__ == "__main__":
    main()
