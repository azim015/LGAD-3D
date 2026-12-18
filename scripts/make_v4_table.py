"""T16 -- V4 object-aware refinement against its own V3 baseline."""
from __future__ import annotations
import csv, json, os

OUT = "results/tables"
A = "exp/lgad_final/eval_extended.json"
B = "exp/lgad_v4_objects/eval_extended.json"
# matched-recall range MAE, from results/data/lidar_pr_v3v4.json
MATCHED = [(0.309, 1.893, 1.630), (0.339, 1.974, 1.742), (0.369, 2.053, 1.860),
           (0.398, 2.126, 1.989), (0.428, 2.181, 2.124)]
# on/off-object AbsRel, 120 bins
ONOFF = {"on": (0.3086, 0.2992), "off": (0.1934, 0.1906)}


def pooled(r, k):
    n1, n2 = r["n_recon"], r["n_nvs"]
    return (r["recon"][k] * n1 + r["nvs"][k] * n2) / (n1 + n2)


def main():
    a, b = json.load(open(A)), json.load(open(B))
    rows = []
    def add(name, va, vb, fmt="{:.4f}", higher=False):
        d = vb - va
        rows.append([name, fmt.format(va), fmt.format(vb), f"{d:+.4f}",
                     "better" if (d > 0) == higher and abs(d) > 1e-9 else
                     ("worse" if abs(d) > 1e-9 else "-")])
    add("PSNR (pooled)", pooled(a, "psnr"), pooled(b, "psnr"), "{:.2f}", True)
    add("SSIM", pooled(a, "ssim"), pooled(b, "ssim"), "{:.3f}", True)
    add("LPIPS", pooled(a, "lpips"), pooled(b, "lpips"), "{:.3f}", False)
    for k, n, f, hi in (("abs_rel", "depth AbsRel", "{:.4f}", False),
                        ("rmse", "depth RMSE (m)", "{:.3f}", False),
                        ("medae", "depth MedAE (m)", "{:.4f}", False),
                        ("d1", "depth d<1.25", "{:.4f}", True),
                        ("pcc", "depth PCC", "{:.4f}", True)):
        add(n, a["depth"][k], b["depth"][k], f, hi)
    for k, n, f, hi in (("f_score", "sweep F-score", "{:.4f}", True),
                        ("hit_recall", "hit recall", "{:.4f}", True),
                        ("hit_precision", "hit precision", "{:.4f}", True),
                        ("range_rmse", "range RMSE (m)", "{:.3f}", False),
                        ("range_mae", "range MAE (m)", "{:.3f}", False),
                        ("range_medae", "range MedAE (m)", "{:.4f}", False)):
        add(n, a["sweep_ext"][k], b["sweep_ext"][k], f, hi)
    add("Chamfer (m)", a["lidar"]["chamfer"], b["lidar"]["chamfer"], "{:.4f}", False)

    hdr = ["metric", "V3", "V4", "delta", ""]
    w = [max(len(str(x[i])) for x in [hdr] + rows) for i in range(len(hdr))]
    md = ["### V4: object-aware depth refinement against its V3 baseline", "",
          "| " + " | ".join(h.ljust(w[i]) for i, h in enumerate(hdr)) + " |",
          "|" + "|".join("-" * (w[i] + 2) for i in range(len(hdr))) + "|"]
    for r in rows:
        md.append("| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |")

    md += ["", "**Matched-recall range MAE.** Recall fell, so the accuracy gain",
           "could be a move along the operating curve rather than a better curve.",
           "It is not: V4 is lower at every recall in the overlap.", "",
           "| recall | V3 MAE | V4 MAE | delta |", "|---|---|---|---|"]
    for r, x, y in MATCHED:
        md.append(f"| {r:.3f} | {x:.3f} | {y:.3f} | {y-x:+.3f} |")
    md += ["", "**On-object versus off-object depth.** The prior is supposed to act",
           "on objects specifically, and it does: the relative gain is twice as",
           "large there. Objects are also the harder case in both models.", "",
           "| region | V3 AbsRel | V4 AbsRel | relative |", "|---|---|---|---|"]
    for k, (x, y) in ONOFF.items():
        md.append(f"| {k}-object | {x:.4f} | {y:.4f} | {100*(y-x)/x:+.1f}% |")
    md += ["",
           "V4 adds 74k parameters, a dense objectness and instance-embedding",
           "head plus a bilateral depth refinement gated by objectness. nuScenes",
           "3D boxes supervise the head during training; inference stays",
           "camera-only. Fine-tuned 10k steps from the V3 checkpoint."]
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/T16_v4_objects.md", "w").write("\n".join(md) + "\n")
    with open(f"{OUT}/T16_v4_objects.csv", "w", newline="") as fh:
        cw = csv.writer(fh); cw.writerow(hdr); cw.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
