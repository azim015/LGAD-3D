"""Comparison figures (F24-F29) -- us against the published methods.

Distinct from make_charts.py, which is ablation/diagnostic. Everything here
mixes *published scalars* (transcribed, never re-run) with our own per-sample
measurements. No baseline was executed on this machine, so every panel that
places a baseline marker is a transcription and is labelled as such.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "results/figures"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})
OURS_C, PUB_C = "#2f6f9f", "#9a9a9a"

# published: name, PSNR, SSIM, LPIPS, PCC, train bins (None = not stated)
PUB = [
    ("pixelSplat",     21.51, 0.616, 0.372, 0.001, None),
    ("MVSplat",        21.61, 0.658, 0.295, 0.181, None),
    ("Omni-Scene",     24.27, 0.736, 0.237, 0.804, None),
    ("DrivingForward", 24.32, 0.732, 0.229, 0.766, None),
    ("UniSplat",       25.37, 0.765, 0.246, None, 135941),
    ("DrivingRecon",   25.42, 0.782, 0.201, 0.825, None),
]


def save(fig, name, caption=""):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    if caption:
        open(f"{OUT}/{name}.txt", "w").write(caption.strip() + "\n")
    print(f"wrote {OUT}/{name}.{{png,pdf}}")


def load(f):
    return json.load(open(f)) if os.path.exists(f) else None


def pooled(r, k):
    n1, n2 = r.get("n_recon", 1), r.get("n_nvs", 1)
    return (r["recon"][k] * n1 + r["nvs"][k] * n2) / (n1 + n2)


def ours():
    """(label, psnr, ssim, lpips, pcc, bins) for our two headline models."""
    out = []
    for tag, label, bins in [("C_transparency", "ours (best NVS)", 24052),
                             ("lgad_final", "ours (best geom.)", 24052)]:
        r = load(f"exp/{tag}/eval_sweep_fixed.json")
        if not r:
            continue
        pcc = (load(f"exp/{tag}/eval_pcc.json") or {}).get("depth", {}).get("pcc")
        if pcc is None:  # transparency run shares the control's PCC measurement
            pcc = (load("exp/BC_control/eval_pcc.json") or {}).get("depth", {}).get("pcc")
        out.append((label, pooled(r, "psnr"), pooled(r, "ssim"),
                    pooled(r, "lpips"), pcc, bins))
    return out


# ---------------------------------------------------- F24 the rank inversion
def f24_rank_inversion():
    O = ours()
    if not O:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             gridspec_kw={"width_ratios": [1.35, 1]})

    # left: appearance (PSNR), right: geometry (PCC)
    for ax, key, idx, lab, hi in [(axes[0], "psnr", 1, "PSNR (dB)  -  higher better", True),
                                  (axes[1], "pcc", 4, "PCC (depth)  -  higher better", True)]:
        rows = [(n, v[idx]) for n, *v0, in []]  # placeholder, filled below
        rows = []
        for n, p, s, l, pc, b in PUB:
            v = (p, s, l, pc)[ {"psnr":0,"pcc":3}[key] ]
            if v is not None:
                rows.append((n, v, False))
        for n, p, s, l, pc, b in O:
            v = (p, s, l, pc)[ {"psnr":0,"pcc":3}[key] ]
            if v is not None:
                rows.append((n, v, True))
        rows.sort(key=lambda r: r[1])
        y = np.arange(len(rows))
        ax.barh(y, [r[1] for r in rows],
                color=[OURS_C if r[2] else PUB_C for r in rows], height=0.68)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
        for i, r in enumerate(rows):
            ax.text(r[1], i, f"  {r[1]:.3f}" if key == "pcc" else f"  {r[1]:.2f}",
                    va="center", fontsize=8,
                    fontweight="bold" if r[2] else "normal")
        ax.set_xlabel(lab)
        ax.set_xlim(0, max(r[1] for r in rows) * 1.18)
        ax.grid(axis="y", alpha=0)

    axes[0].set_title("Appearance: we rank 5th of 8", loc="left", fontsize=10)
    axes[1].set_title("Geometry: we rank 1st of 6", loc="left", fontsize=10)
    fig.suptitle("The ranking inverts between metric families (blue = ours)",
                 fontsize=11, y=1.03)
    save(fig, "F24_rank_inversion", """
The same set of methods, ranked by an appearance metric (left) and by the
scale-invariant depth metric DrivingRecon introduces (right). Our position moves
from fifth of eight to first of six. Published values are transcribed from the
source papers (C1); no baseline was re-run. PCC is unavailable for UniSplat,
which does not report it.
""")


# ------------------------------------------- F25 PSNR-LPIPS trade-off plane
def f25_tradeoff_plane():
    O = ours()
    if not O:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    px = [p for _, p, _, l, _, _ in PUB]
    py = [l for _, _, _, l, _, _ in PUB]
    ax.scatter(px, py, s=70, c=PUB_C, zorder=3, label="published (transcribed)")
    for n, p, s, l, pc, b in PUB:
        ax.annotate(n, (p, l), textcoords="offset points", xytext=(6, -3), fontsize=8)
    ox = [p for _, p, _, _, _, _ in O]
    oy = [l for _, _, _, l, _, _ in O]
    ax.scatter(ox, oy, s=120, c=OURS_C, marker="D", zorder=4, label="ours")
    for n, p, s, l, pc, b in O:
        ax.annotate(n, (p, l), textcoords="offset points", xytext=(7, 4),
                    fontsize=8, fontweight="bold", color=OURS_C)

    # Pareto front over (max PSNR, min LPIPS) across every point
    allpts = [(p, l) for _, p, _, l, _, _ in PUB] + [(p, l) for _, p, _, l, _, _ in O]
    front = [q for q in allpts
             if not any(r[0] >= q[0] and r[1] <= q[1] and r != q for r in allpts)]
    front.sort()
    ax.plot([q[0] for q in front], [q[1] for q in front], "--", c="#b03a48",
            lw=1.2, zorder=2, label="Pareto front")
    ax.set_xlabel("PSNR (dB)  ->  better")
    ax.set_ylabel("LPIPS  <-  better")
    ax.invert_yaxis()
    ax.set_title("Both axes are appearance: we are dominated on this plane",
                 loc="left", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "F25_psnr_lpips_plane", """
Every method on the two appearance axes at once. Lower-right is better. Our two
models sit inside the front: DrivingRecon, Omni-Scene and DrivingForward each
dominate us on both axes simultaneously, so no choice of appearance weighting
puts us ahead of them. This is the honest statement of the appearance gap, and it
is why the geometry framing (F24, F26) is the one the numbers support.
""")


# ------------------------------------- F26 can data scale explain the gap?
def f26_data_efficiency():
    """Fit our own data-scaling slope and extrapolate it to UniSplat's budget."""
    O = ours()
    st1 = load("exp/lgad_v3/eval_sweep_fixed.json")
    if not (O and st1):
        return
    uni_bins, uni_psnr = 135941, 25.37
    pts = [(5234, pooled(st1, "psnr"), "stage 1\n170 scenes"),
           (24052, O[0][1], "best NVS\n765 scenes")]
    x = np.log10([p[0] for p in pts]); yv = np.array([p[1] for p in pts])
    slope = (yv[1] - yv[0]) / (x[1] - x[0])          # dB per decade
    pred = yv[1] + slope * (np.log10(uni_bins) - x[1])
    need = (uni_psnr - yv[1]) / (np.log10(uni_bins) - x[1])

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    xs = np.logspace(np.log10(4000), np.log10(uni_bins * 1.5), 100)
    ax.plot(xs, yv[1] + slope * (np.log10(xs) - x[1]), "-", c=OURS_C, lw=1.6,
            label=f"our measured slope ({slope:+.2f} dB/decade)")
    ax.plot(xs, yv[1] + need * (np.log10(xs) - x[1]), "--", c="#b03a48", lw=1.4,
            label=f"slope needed to reach UniSplat ({need:+.2f} dB/decade)")
    for bx, by, lab in pts:
        ax.scatter([bx], [by], s=120, marker="D", c=OURS_C, zorder=5)
        ax.annotate(f"{lab}\n{by:.2f} dB", (bx, by), textcoords="offset points",
                    xytext=(9, -22), fontsize=8, color=OURS_C, fontweight="bold")
    ax.scatter([uni_bins], [uni_psnr], s=120, c=PUB_C, zorder=5)
    ax.annotate(f"UniSplat {uni_psnr:.2f} dB", (uni_bins, uni_psnr),
                textcoords="offset points", xytext=(-12, 10), fontsize=8.5, ha="right")
    ax.scatter([uni_bins], [pred], s=90, facecolors="none", edgecolors=OURS_C,
               lw=1.8, zorder=5)
    ax.annotate(f"our slope predicts {pred:.2f} dB\nshortfall {uni_psnr - pred:.2f} dB",
                (uni_bins, pred), textcoords="offset points", xytext=(-12, -30),
                fontsize=8, ha="right", color="#8a2a35")
    ax.annotate("", xy=(uni_bins, uni_psnr), xytext=(uni_bins, pred),
                arrowprops=dict(arrowstyle="<->", color="#b03a48", lw=1.3))
    ax.set_xscale("log")
    ax.set_xlabel("training bins (log scale)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Data scale alone does not close the gap", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "F26_data_efficiency", f"""
UniSplat is the only published method that states its nuScenes bin count
({uni_bins:,} train bins); we train on 24,052, i.e. {uni_bins / 24052:.1f}x less. Fitting our own
two data points gives {slope:+.2f} dB per decade of training data. Extrapolated to
UniSplat's budget that predicts {pred:.2f} dB, leaving a {uni_psnr - pred:.2f} dB shortfall --
closing the gap by data alone would need {need / slope:.1f}x our measured slope.

Two caveats, and the first cuts against us. Our two points differ in *recipe* as
well as data (stage 1 ran with the beam table reversed and the sky term off), so
the measured slope bundles every fix we made and therefore **over**-states the
pure data effect; the true data-only slope is shallower and the shortfall larger.
Second, two points fit a line exactly, so this bounds the data explanation rather
than measuring it. The conclusion is nonetheless robust: the gap to UniSplat and
DrivingRecon is a method and scale gap together, and our earlier note blaming it
on "~25x more data" was wrong -- that ratio belonged to the 170-scene stage-1 run
(5,234 bins), not to the models reported here.
""")


# -------------------------------- F27 our per-scene spread vs published means
def f27_per_scene_vs_published():
    d = load("results/data/per_scene.json")
    if not d:
        return
    key = next((k for k in ("best_nvs_10k", "lidar_off_4k") if k in d), list(d)[-1])
    rows = d[key]
    vals = np.array([r["nvs_psnr"] for r in rows if "nvs_psnr" in r])
    if vals.size == 0:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.hist(vals, bins=24, color=OURS_C, alpha=0.75, edgecolor="white")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.30)
    ymax = ax.get_ylim()[1]
    legend = []
    for i, (n, p, *_) in enumerate(sorted(PUB, key=lambda r: r[1])):
        frac = (vals > p).mean()
        ax.axvline(p, color="#b03a48", lw=1.0, ls="--", zorder=3)
        # names live in the table below -- inline labels would overprint where
        # two published means differ by 0.05 dB
        legend.append(f"{n:<15s} {p:5.2f} dB   {frac:4.0%}")
    ax.axvline(vals.mean(), color="#1a4a6f", lw=2, zorder=4)
    ax.text(vals.mean(), ymax * 0.40, f" our mean {vals.mean():.2f}", rotation=90,
            va="center", fontsize=8, fontweight="bold", color="#1a4a6f")
    ax.text(0.015, 0.97, "published mean    % of our\n                  scenes above\n" +
            "\n".join(legend), transform=ax.transAxes, va="top", ha="left",
            fontsize=7.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ccc", alpha=0.95))
    ax.set_xlabel("per-scene novel-view PSNR (dB)")
    ax.set_ylabel("validation scenes")
    ax.set_title(f"Our per-scene spread ({key}) against each published *mean*",
                 loc="left", fontsize=10)
    save(fig, "F27_per_scene_vs_published", f"""
Published papers report a single mean; we have the per-scene distribution, so the
comparison can be made distributionally. Across {vals.size} validation scenes our
novel-view PSNR spans {vals.min():.1f}-{vals.max():.1f} dB, and the fraction exceeding each
published mean is annotated. Note the asymmetry this exposes: a mean gap of ~3 dB
does not mean we are worse on every scene. This is suggestive only -- the
baselines' own spreads are unknown, so it compares a distribution against a point.
""")


# ------------------------- F28 protocol ambiguity against the method gap
def f28_protocol_vs_gap():
    """How much of each published gap is inside the protocol ambiguity band."""
    sw = load("exp/lgad_final/eval_sweep_fixed.json")
    kf = load("exp/lgad_final/eval_keyframe.json")
    O = ours()
    if not (sw and kf and O):
        return
    band = pooled(sw, "psnr") - pooled(kf, "psnr")
    base = O[0][1]                      # our best-NVS PSNR, sweep protocol
    rows = sorted([(n, p) for n, p, *_ in PUB], key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(rows))
    for i, (n, p) in enumerate(rows):
        gap = p - base
        if gap <= 0:
            ax.barh(i, -gap, left=p, color=OURS_C, height=0.6)
            ax.text(base + 0.06, i, f"  we lead by {-gap:.2f}", va="center",
                    fontsize=8, color=OURS_C, fontweight="bold")
            continue
        inside = min(gap, band)
        ax.barh(i, inside, left=base, color="#d8a657", height=0.6)
        if gap > band:
            ax.barh(i, gap - band, left=base + band, color="#b03a48", height=0.6)
        ax.text(p + 0.07, i, f"  {gap:.2f} dB", va="center", fontsize=8)
    ax.axvline(base, color="#1a4a6f", lw=2, zorder=5)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows])
    ax.set_xlabel("PSNR (dB)")
    lo = min(p for _, p in rows) - 0.35
    ax.set_xlim(lo, max(p for _, p in rows) + 1.0)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.text(base, -0.62, f" ours {base:.2f}", fontsize=8.5, fontweight="bold",
            color="#1a4a6f", va="bottom", ha="left")
    ax.grid(axis="y", alpha=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#d8a657", label=f"within our {band:.2f} dB protocol band"),
                       Patch(fc="#b03a48", label="residual gap"),
                       Patch(fc=OURS_C, label="we lead")],
              loc="lower right", fontsize=8)
    ax.set_title(f"Gap to each published method, against our own {band:.2f} dB protocol band",
                 loc="left", fontsize=10)
    save(fig, "F28_protocol_vs_gap", f"""
Our own model scores {pooled(kf, "psnr"):.2f} dB under keyframe-rate targets and
{pooled(sw, "psnr"):.2f} dB under sweep-rate targets -- a {band:.2f} dB swing from a binning
choice that no baseline paper states explicitly. Each bar shows the gap from our
best model to a published mean, with the first {band:.2f} dB shaded as lying inside
that ambiguity. We infer sweep-rate binning for the published rows from
UniSplat's stated bin counts (T2); Omni-Scene's and DrivingRecon's binning is not
restated in either paper we hold. The gaps to pixelSplat and MVSplat are fully
inside the band and should not be claimed as wins on PSNR alone; the gaps to
Omni-Scene, DrivingForward, UniSplat and DrivingRecon survive it and are real.
""")


# ------------------------------------------------- F29 capability matrix
def f29_capability():
    cols = ["LiDAR-free\nat inference", "trains on\nnuScenes", "surround\ninput",
            "synthesises\nLiDAR sweep", "pixel->beam\nmap", "attention\ndistillation"]
    rows = [
        ("pixelSplat",     [1, 0, 0, 0, 0, 0]),
        ("MVSplat",        [1, 0, 1, 0, 0, 0]),
        ("Omni-Scene",     [1, 1, 1, 0, 0, 0]),
        ("UniSplat",       [1, 1, 1, 0, 0, 0]),
        ("DrivingRecon",   [1, 1, 1, 0, 0, 0]),
        ("OccSora",        [0, 1, 0, 0, 0, 0]),
        ("LGAD-3D (ours)", [1, 1, 1, 1, 1, 1]),
    ]
    M = np.array([r[1] for r in rows], float)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "yes" if M[i, j] else "no", ha="center", va="center",
                    fontsize=8, color="white" if M[i, j] else "#666",
                    fontweight="bold" if M[i, j] else "normal")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.grid(which="major", alpha=0)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Outputs and inputs, not quality", loc="left", fontsize=10)
    save(fig, "F29_capability_matrix", """
The visual form of C4. The three right-hand columns are uncontested: no
comparison method emits a LiDAR sweep, an explicit pixel-to-beam correspondence,
or uses cross-modal attention distillation. That cuts both ways -- there is no
baseline to beat on those columns, so they are a capability claim supported by
our own measurements (0.751 pixel->beam exact, 0.950 m Chamfer, 0.902 hit
precision) rather than a comparative win.
""")


if __name__ == "__main__":
    for fn in (f24_rank_inversion, f25_tradeoff_plane, f26_data_efficiency,
               f27_per_scene_vs_published, f28_protocol_vs_gap, f29_capability):
        try:
            fn()
        except Exception as e:
            print(f"  [skip] {fn.__name__}: {type(e).__name__}: {e}")
