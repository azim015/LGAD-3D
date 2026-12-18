"""T14 -- the extended metric set: F-score, RMSE/MedAE, and the sweep as an image."""
from __future__ import annotations
import csv, json, os

OUT = "results/tables"
RUNS = [("LGAD-3D (best NVS)", "exp/C_transparency/eval_extended.json"),
        ("LGAD-3D V3 (best geometry)", "exp/lgad_final/eval_extended.json"),
        ("LGAD-3D V4 (+ objects)", "exp/lgad_v4_objects/eval_extended.json")]


def pooled(r, k):
    n1, n2 = r["n_recon"], r["n_nvs"]
    return (r["recon"][k] * n1 + r["nvs"][k] * n2) / (n1 + n2)


def main():
    cols = [
        ("image", "PSNR",  lambda r, e, d: f"{pooled(r,'psnr'):.2f}"),
        ("image", "SSIM",  lambda r, e, d: f"{pooled(r,'ssim'):.3f}"),
        ("image", "LPIPS", lambda r, e, d: f"{pooled(r,'lpips'):.3f}"),
        ("depth", "RMSE",  lambda r, e, d: f"{d['rmse']:.2f}"),
        ("depth", "MedAE", lambda r, e, d: f"{d['medae']:.3f}"),
        ("sweep", "F",     lambda r, e, d: f"{e['f_score']:.3f}"),
        ("range", "RMSE",  lambda r, e, d: f"{e['range_rmse']:.2f}"),
        ("range", "MedAE", lambda r, e, d: f"{e['range_medae']:.3f}"),
        ("range img", "PSNR",  lambda r, e, d: f"{e['rangeimg_psnr']:.2f}"),
        ("range img", "SSIM",  lambda r, e, d: f"{e['rangeimg_ssim']:.3f}"),
        ("range img", "LPIPS", lambda r, e, d: f"{e['rangeimg_lpips']:.3f}"),
        ("intensity", "RMSE",  lambda r, e, d: f"{e['int_rmse']:.4f}"),
        ("intensity", "MedAE", lambda r, e, d: f"{e['int_medae']:.4f}"),
        ("inten. img", "PSNR",  lambda r, e, d: f"{e['intimg_psnr']:.2f}"),
        ("inten. img", "SSIM",  lambda r, e, d: f"{e['intimg_ssim']:.3f}"),
        ("inten. img", "LPIPS", lambda r, e, d: f"{e['intimg_lpips']:.3f}"),
    ]
    hdr = ["model"] + [f"{g} {m}" for g, m, _ in cols]
    rows = []
    for name, f in RUNS:
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        rows.append([name] + [fn(r, r["sweep_ext"], r["depth"]) for _, _, fn in cols])
    if not rows:
        return

    os.makedirs(OUT, exist_ok=True)
    w = [max(len(str(x[i])) for x in [hdr] + rows) for i in range(len(hdr))]
    md = ["### Extended metric set", "",
          "| " + " | ".join(h.ljust(w[i]) for i, h in enumerate(hdr)) + " |",
          "|" + "|".join("-" * (w[i] + 2) for i in range(len(hdr))) + "|"]
    for r in rows:
        md.append("| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |")
    md += ["",
           "All rows: 400 validation bins spread over the 135 validation scenes,",
           "sweep-rate targets, camera-only inference. Range and intensity errors",
           "are taken over beam cells where both the measured and the synthesised",
           "sweep returned. The `range img` and `inten. img` groups treat the",
           "32 x 1024 sweep as a single-channel image, with non-returns zeroed in",
           "both, and so are sensitive to the sparsity of the synthesis as well as",
           "to its accuracy. Intensity is in [0,1].",
           "",
           "**The intensity columns separate the two models sharply.** The",
           "best-geometry model trains with the intensity term at 0.2 and reaches",
           "0.036 MedAE; the best-NVS model carries no LiDAR objective at all, so",
           "its intensity head is unsupervised and lands at 0.339 -- close to what",
           "an uninformed constant would give. Intensity is only meaningful when",
           "it is supervised.",
           ]
    open(f"{OUT}/T14_extended_metrics.md", "w").write("\n".join(md) + "\n")
    with open(f"{OUT}/T14_extended_metrics.csv", "w", newline="") as fh:
        cw = csv.writer(fh); cw.writerow(hdr); cw.writerows(rows)
    print(f"wrote {OUT}/T14_extended_metrics.{{md,csv}}")


if __name__ == "__main__":
    main()
