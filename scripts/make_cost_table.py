"""T17 -- what the camera-only deployment actually saves."""
from __future__ import annotations
import csv, json, os

OUT = "results/tables"


def main():
    c = json.load(open("results/data/cost.json"))
    st = json.load(open("results/data/cost_stages.json"))
    g = c["groups"]
    tot, dep, drop = c["params_total"], c["params_deployed"], c["params_discarded"]

    rows = [
        ["parameters (M)", f"{tot/1e6:.2f}", f"{dep/1e6:.2f}", f"-{100*drop/tot:.1f}%"],
        ["peak GPU memory (MB)", f"{c['mem_train_mb']:.0f}", f"{c['mem_infer_mb']:.0f}",
         f"-{100*(1-c['mem_infer_mb']/c['mem_train_mb']):.0f}%"],
        ["time per sample (ms)", f"{c['t_train_ms']:.0f}", f"{c['t_infer_ms']:.0f}",
         f"{c['t_train_ms']/c['t_infer_ms']:.1f}x faster"],
        ["input read (MB)", f"{st['img_mb']+st['lidar_mb']:.1f}", f"{st['img_mb']:.1f}",
         f"-{100*st['lidar_mb']/(st['img_mb']+st['lidar_mb']):.0f}%"],
    ]
    hdr = ["", "training", "inference", "change"]
    w = [max(len(str(r[i])) for r in [hdr] + rows) for i in range(4)]
    md = ["### Training cost against deployment cost", "",
          "| " + " | ".join(h.ljust(w[i]) for i, h in enumerate(hdr)) + " |",
          "|" + "|".join("-" * (w[i] + 2) for i in range(4)) + "|"]
    for r in rows:
        md.append("| " + " | ".join(str(c_).ljust(w[i]) for i, c_ in enumerate(r)) + " |")

    md += ["", "**What is discarded.** The teacher branch is the whole of it:",
           f"{drop/1e6:.2f}M parameters, {100*drop/tot:.1f}% of the trained model. Everything",
           "else -- student, scaffold, Gaussian decoder, background model and both",
           "renderers -- is deployed.", ""]
    md += ["| module | params (M) | deployed |", "|---|---|---|"]
    for k, v in sorted(g.items(), key=lambda x: -x[1]):
        md.append(f"| {k} | {v/1e6:.2f} | {'no' if k == 'teacher' else 'yes'} |")

    md += ["", "**Where inference time goes.**", "",
           "| stage | ms | share |", "|---|---|---|"]
    s_tot = sum(st["stages"].values())
    for k, v in st["stages"].items():
        md.append(f"| {k} | {v:.1f} | {100*v/s_tot:.1f}% |")
    md += ["",
           "The splatting rasteriser is 73% of inference. It is written in plain",
           "PyTorch because this machine has no CUDA toolkit, so these timings are",
           "valid for the training/inference ratio reported above and are **not**",
           "comparable with published figures from compiled implementations. The",
           "learned components -- encoder, attention and heads -- are 18%.",
           "",
           "**The second sensor output is close to free.** Adding the synthesised",
           f"sweep costs {c['t_sweep_ms']-c['t_infer_ms']:.0f}\\,ms "
           f"({100*(c['t_sweep_ms']/c['t_infer_ms']-1):.0f}% of inference time), no extra",
           "memory and no parameters: the beam renderer casts rays through Gaussians",
           "the image path has already produced."]
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/T17_cost.md", "w").write("\n".join(md) + "\n")
    with open(f"{OUT}/T17_cost.csv", "w", newline="") as fh:
        cw = csv.writer(fh); cw.writerow(hdr); cw.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
