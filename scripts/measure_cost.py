"""How much lighter the model is at inference than at training.

The framework's premise is that LiDAR-side machinery exists only to train the
student. This quantifies what that buys: parameters discarded, memory not
allocated, and time not spent, measured on the same batch and machine.

Latency figures include our pure-PyTorch rasteriser, which has no compiled
kernel on this machine. They are therefore valid for the train/inference
*ratio* reported here and are not comparable with published timings.
"""
from __future__ import annotations
import argparse, json, importlib.util, sys, time
import torch

spec = importlib.util.spec_from_file_location("qp", "scripts/make_qualitative_panel.py")
qp = importlib.util.module_from_spec(spec); sys.modules["qp"] = qp
spec.loader.exec_module(qp)
from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.models.lgad import LGAD3D, ModelCfg

TRAIN_ONLY = ("teacher",)        # modules dropped at deployment


def groups(model):
    out = {}
    for n, p in model.named_parameters():
        out[n.split(".")[0]] = out.get(n.split(".")[0], 0) + p.numel()
    return out


def timeit(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return dt, torch.cuda.max_memory_allocated() / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="exp/lgad_v4_objects/last.pth")
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default="results/data/cost.json")
    args = ap.parse_args()
    dev = "cuda"

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    cfg["data"]["boxes_path"] = "cache/boxes.pkl"
    ds = NuScenesBins(DataCfg(**cfg["data"], split="val"))
    batch = collate([ds[10]])
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(dev)

    # ---- training-time model: teacher present ---------------------------
    mc = ModelCfg(**cfg["model"]); mc.use_teacher = True
    train_m = LGAD3D(mc).to(dev)
    train_m.load_state_dict(sd["model"], strict=False)
    g = groups(train_m)
    n_tot = sum(g.values())
    n_drop = sum(v for k, v in g.items() if k in TRAIN_ONLY)
    n_dep = n_tot - n_drop

    # ---- deployed model: teacher absent ---------------------------------
    mi = ModelCfg(**cfg["model"]); mi.use_teacher = False
    inf_m = LGAD3D(mi).to(dev).eval()
    inf_m.load_state_dict({k: v for k, v in sd["model"].items()
                           if not k.startswith("teacher.")}, strict=False)

    print(f"{'module':22s} {'params':>9s}   deployed?")
    for k, v in sorted(g.items(), key=lambda x: -x[1]):
        print(f"  {k:20s} {v/1e6:7.2f}M   {'no (train only)' if k in TRAIN_ONLY else 'yes'}")
    print(f"  {'TOTAL':20s} {n_tot/1e6:7.2f}M")
    print(f"\n  trained   {n_tot/1e6:.2f}M")
    print(f"  deployed  {n_dep/1e6:.2f}M   ({100*n_dep/n_tot:.1f}% of trained)")
    print(f"  discarded {n_drop/1e6:.2f}M   ({100*n_drop/n_tot:.1f}%)")

    # ---- training step: forward with teacher + backward -----------------
    def train_step():
        out = train_m(batch, want_teacher=True, render=True, topk=args.topk)
        loss = (out["render_rgb"].mean() + out["student"]["depth"].mean()
                + out["teacher"]["depth"].mean())
        loss.backward()
        train_m.zero_grad(set_to_none=True)

    @torch.no_grad()
    def infer_step():
        inf_m(batch, want_teacher=False, render=True, topk=args.topk)

    @torch.no_grad()
    def infer_with_sweep():
        o = inf_m(batch, want_teacher=False, render=True, topk=args.topk)
        lidT = batch.get("lidar_T_calib", batch["lidar_T"])[0]
        inf_m.render_lidar(o["scenes"][0], lidT, n_az=1024)

    t_tr, m_tr = timeit(train_step, iters=args.iters)
    t_in, m_in = timeit(infer_step, iters=args.iters)
    t_sw, m_sw = timeit(infer_with_sweep, iters=args.iters)

    print(f"\n{'':26s} {'time':>9s} {'peak mem':>10s}")
    print(f"  training step (fwd+bwd)   {t_tr*1e3:8.0f}ms {m_tr:9.0f}MB")
    print(f"  inference (images+depth)  {t_in*1e3:8.0f}ms {m_in:9.0f}MB")
    print(f"  inference (+ LiDAR sweep) {t_sw*1e3:8.0f}ms {m_sw:9.0f}MB")
    print(f"\n  inference is {t_tr/t_in:.1f}x faster and uses "
          f"{100*(1-m_in/m_tr):.0f}% less peak memory than a training step")

    json.dump(dict(params_total=n_tot, params_deployed=n_dep,
                   params_discarded=n_drop, groups=g,
                   t_train_ms=t_tr*1e3, t_infer_ms=t_in*1e3, t_sweep_ms=t_sw*1e3,
                   mem_train_mb=m_tr, mem_infer_mb=m_in, mem_sweep_mb=m_sw),
              open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
