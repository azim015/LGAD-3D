"""Evidence for the central claim: does distilling the teacher's geometric
attention actually move the image-only student?

Reports, on the validation split:

* depth accuracy of the **teacher** (RGB + aligned LiDAR) — the headroom
* depth accuracy of the **student** (RGB only) — what is deployed
* the attention divergence KL(A^M || A^R) that Eq. 7 minimises, compared against
  the divergence a model trained *without* the alignment loss reaches

The last number is the one that matters: if the alignment loss does nothing, a
model trained without it should show the same divergence.
"""
from __future__ import annotations

import argparse
import json

import torch

from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.eval.metrics import depth_metrics
from lgad3d.models.attention import attention_alignment_loss
from lgad3d.models.lgad import LGAD3D, ModelCfg


def _infer_n_attr(state, default):
    """Read the attribute-channel count off the checkpoint's own head."""
    w = state.get("point_head.net.4.bias")
    return int(w.shape[0]) if w is not None else default


def load(ckpt, with_teacher=True):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    mc = ModelCfg(**cfg["model"])
    mc.n_attr = _infer_n_attr(sd["model"], mc.n_attr)
    has_teacher = any(k.startswith("teacher.") for k in sd["model"])
    mc.use_teacher = with_teacher and has_teacher
    m = LGAD3D(mc).cuda().eval()
    state = sd["model"] if mc.use_teacher else {
        k: v for k, v in sd["model"].items() if not k.startswith("teacher.")
    }
    m.load_state_dict(state, strict=False)
    return m, cfg, has_teacher


@torch.no_grad()
def run(ckpt, n, teacher_ref=None):
    m, cfg, has_teacher = load(ckpt)
    ds = NuScenesBins(DataCfg(**cfg["data"], split="val"))
    ref = None
    if not has_teacher and teacher_ref:
        # This model has no teacher of its own; borrow one purely as a
        # measuring stick for the attention divergence.
        ref, _, _ = load(teacher_ref)

    acc = {"t": [], "s": [], "kl": []}
    for i in range(min(n, len(ds))):
        b = collate([ds[i * (len(ds) // max(n, 1)) % len(ds)]])
        for k, v in b.items():
            if isinstance(v, torch.Tensor):
                b[k] = v.cuda()
        out = m(b, want_teacher=has_teacher, render=False)
        sd_, sv = b["sparse_depth"], b["sparse_valid"]
        acc["s"].append(depth_metrics(out["student"]["depth"], sd_, sv))
        tout = out.get("teacher")
        if tout is None and ref is not None:
            tout = ref(b, want_teacher=True, render=False)["teacher"]
        if tout is not None:
            acc["t"].append(depth_metrics(tout["depth"], sd_, sv))
            w = b["pt_mask"].any(-1).flatten(1).float() * tout["patch_conf"].flatten(1)
            kl = sum(
                attention_alignment_loss(tout["attn"][l], out["student"]["attn"][l], w,
                                         n_sample=2784)
                for l in range(len(out["student"]["attn"]))
            ) / max(len(out["student"]["attn"]), 1)
            acc["kl"].append(float(kl))

    def mean(rows, key):
        vals = [r[key] for r in rows if key in r]
        return sum(vals) / len(vals) if vals else None

    return {
        "ckpt": ckpt,
        "teacher_depth": {k: mean(acc["t"], k) for k in ("abs_rel", "rmse", "d1")} if acc["t"] else {},
        "student_depth": {k: mean(acc["s"], k) for k in ("abs_rel", "rmse", "d1")},
        "attention_kl": sum(acc["kl"]) / len(acc["kl"]) if acc["kl"] else None,
        "n": min(n, len(ds)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--teacher-ref", default=None,
                    help="checkpoint whose teacher is used to score models that have none")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="docs/distillation.json")
    args = ap.parse_args()

    res = [run(c, args.n, args.teacher_ref) for c in args.ckpts]
    print(json.dumps(res, indent=2))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", args.out)
