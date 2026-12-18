"""Aggregate eval JSONs into the result tables used in the report."""
from __future__ import annotations

import argparse
import glob
import json
import os

# Published nuScenes numbers, for context only.  These models were trained on the
# full nuScenes trainval split on large GPU clusters; they are NOT retrained here
# and are not an apples-to-apples comparison with our protocol.  See docs/protocol.md.
PUBLISHED = [
    ("PixelSplat (reported by Omni-Scene)", 21.51, 0.616, 0.372),
    ("MVSplat (reported by Omni-Scene)", 21.61, 0.658, 0.295),
    ("Omni-Scene", 24.27, 0.736, 0.237),
    ("UniSplat (ICLR'26)", 25.37, 0.765, 0.246),
]


def img_row(name, r):
    def g(d, k, f="{:.3f}"):
        v = r.get(d, {}).get(k)
        return f.format(v) if isinstance(v, (int, float)) else "-"

    return (
        name,
        g("protocol", "psnr", "{:.2f}"), g("protocol", "ssim"), g("protocol", "lpips"),
        g("nvs", "psnr", "{:.2f}"), g("nvs", "ssim"), g("nvs", "lpips"),
        g("recon", "psnr", "{:.2f}"),
        g("depth", "abs_rel"), g("depth", "rmse", "{:.2f}"), g("depth", "d1"),
    )


def lidar_row(name, r):
    def g(d, k, f="{:.3f}"):
        v = r.get(d, {}).get(k)
        return f.format(v) if isinstance(v, (int, float)) else "-"

    return (
        name,
        g("lidar", "hit_recall"), g("lidar", "hit_precision"),
        g("lidar", "range_mae", "{:.2f}"), g("lidar", "range_rmse", "{:.2f}"),
        g("lidar", "range_d1"),
        g("lidar", "chamfer"), g("lidar", "cd_gt2pred"),
        g("occupancy", "occ_iou"),
        g("beam_map", "beam_exact"), g("beam_map", "beam_within1"),
        g("beam_map", "beam_mae", "{:.1f}"),
    )


def pooled(r):
    """Pool the reconstruction and novel-view sets into the single number the
    Omni-Scene / UniSplat nuScenes protocol reports."""
    out = {}
    for k in ("psnr", "ssim", "lpips"):
        a, b = r.get("recon", {}).get(k), r.get("nvs", {}).get(k)
        na = r.get("n_recon", 6)
        nb = r.get("n_nvs", 6)
        if a is not None and b is not None:
            out[k] = (a * na + b * nb) / (na + nb)
    return out


def md_table(rows, headers):
    w = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    out = ["| " + " | ".join(h.ljust(w[i]) for i, h in enumerate(headers)) + " |"]
    out.append("|" + "|".join("-" * (w[i] + 2) for i in range(len(headers))) + "|")
    for r in rows:
        out.append("| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="exp/*/eval_val*.json")
    ap.add_argument("--out", default="docs/results.md")
    args = ap.parse_args()

    results = {}
    for f in sorted(glob.glob(args.glob)):
        with open(f) as fh:
            r = json.load(fh)
        r["protocol"] = pooled(r)
        name = r.get("tag") or os.path.basename(os.path.dirname(f))
        results[name] = r

    hdr_img = ["method", "PSNR", "SSIM", "LPIPS", "nvsPSNR", "nvsSSIM", "nvsLPIPS",
               "recPSNR", "AbsRel", "D-RMSE", "d1"]
    hdr_lid = ["method", "hitRec", "hitPrec", "MAE", "RMSE", "rngd1",
               "Chamfer", "CDgt→pred", "occIoU", "beamEx", "beam±1", "beamMAE"]
    rows = [img_row(k, v) for k, v in sorted(results.items())]
    lrows = [lidar_row(k, v) for k, v in sorted(results.items())]

    lines = ["# Results", "",
             "All rows below are produced by this codebase under one identical",
             "protocol (see `docs/protocol.md`): camera-only inference on the",
             "nuScenes official validation scenes available on this machine.", "",
             "## Novel view synthesis, reconstruction and depth", "",
             md_table(rows, hdr_img), "",
             "`PSNR/SSIM/LPIPS` pool the reconstruction and novel-view targets, as",
             "the Omni-Scene / UniSplat nuScenes protocol reports them. `D-RMSE` is",
             "DrivingRecon's depth metric. Depth is scored against projected LiDAR",
             "at the exact projected pixels.", "",
             "## LiDAR synthesis and occupancy", "",
             md_table(lrows, hdr_lid), "",
             "`MAE`/`RMSE`/`rngd1` are conditioned on the beams a model chose to",
             "answer, so they must be read **together with `hitRec`**: a model that",
             "returns on more beams is graded on a harder subset. `Chamfer` is the",
             "recall-aware summary, and `CDgt→pred` is its coverage-limited",
             "direction -- how far a measured point is from the nearest synthesised",
             "one.", "",
             "`beamEx`/`beam±1` are the share of supervised pixels whose predicted",
             "3D point falls on the LiDAR beam that actually measured it (chance is",
             "1/32 = 0.031).", "",
             "## Published numbers (context, not a controlled comparison)", "",
             md_table(
                 [(n, f"{p:.2f}", f"{s:.3f}", f"{l:.3f}") for n, p, s, l in PUBLISHED],
                 ["method", "PSNR", "SSIM", "LPIPS"],
             ),
             "",
             "These were trained on the full nuScenes trainval split on large",
             "clusters (UniSplat: 16xH20). This machine holds a 170-scene subset.",
             "They are listed for context; the controlled comparison is the main",
             "table above.", ""]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
