"""Three-phase trainer (Sec. 4.6).

Phase A  fit the multimodal teacher on aligned RGB + partially withheld LiDAR
Phase B  freeze the teacher; train the student with measured depth, dense
         guidance and attention alignment
Phase C  train the scaffold and Gaussian decoder with rendering + geometric
         supervision while fine-tuning the student

Run with ``torchrun --nproc_per_node=2 -m lgad3d.train --config configs/<x>.yaml``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .config import load_config
from .data.factory import build_dataset
from .data.nuscenes_dataset import collate
from .losses import objectives as O
from .eval.metrics import points_to_range_image
from .models.attention import attention_alignment_loss
from .render.beam_render import HDL32E_ELEV_DEG
from .models.lgad import LGAD3D, ModelCfg


# --------------------------------------------------------------------- helpers

def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def log(msg: str, path: str | None = None):
    if is_main():
        print(msg, flush=True)
        if path:
            with open(path, "a") as f:
                f.write(msg + "\n")


def to_device(batch, dev):
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            batch[k] = [x.to(dev, non_blocking=True) for x in v]
    return batch


def lidar_dropout(pt_mask, p: float):
    """Withhold a random fraction of patch point-sets from the teacher's input.

    Their depths are still supervised, which is what teaches the teacher to
    *complete* geometry rather than merely copy the returns it was given.
    """
    if p <= 0:
        return pt_mask, None
    B, V, P, M = pt_mask.shape
    drop = torch.rand(B, V, P, 1, device=pt_mask.device) < p
    return pt_mask & ~drop, drop


# ------------------------------------------------------------------- one step

def compute_losses(model, out, batch, cfg, phase, lw):
    m = model.module if hasattr(model, "module") else model
    s = out["student"]
    t = out.get("teacher")
    sd, sv = batch["sparse_depth"], batch["sparse_valid"]
    parts, total = {}, 0.0

    if phase == "teacher":
        ll = O.measured_depth_loss(t["depth"], None, sd, sv)
        lc = O.confidence_loss(t["conf"], t["depth"], sd, sv)
        total = ll + 0.1 * lc
        parts = {"teach_depth": ll.item(), "teach_conf": lc.item()}
        return total, parts

    # ---- measured geometry (Eq. 11)
    # The rendered-depth term only applies to the input views that were actually
    # rasterised this step; they are the leading entries of the render stack.
    rend_d, sd_r, sv_r = None, sd, sv
    if "render_depth" in out and out.get("in_idx") is not None:
        n_in = len(out["in_idx"])
        if n_in:
            rend_d = out["render_depth"][:, :n_in]
            sd_r = sd[:, out["in_idx"]]
            sv_r = sv[:, out["in_idx"]]
    ll = O.measured_depth_loss(s["depth"], None, sd, sv)
    if rend_d is not None:
        ll = ll + lw.get("render_depth", 0.5) * O.measured_depth_loss(
            rend_d, None, sd_r, sv_r & (rend_d > 1e-3)
        )
    total = total + lw["measured"] * ll
    parts["measured"] = ll.item()

    # --- object-aware depth refinement -----------------------------------
    if "obj_logit" in s and "obj_id" in batch:
        oid = batch["obj_id"]
        if lw.get("objectness", 0) > 0:
            lo_ = O.objectness_loss(s["obj_logit"][:, :, 0], oid)
            total = total + lw["objectness"] * lo_
            parts["objectness"] = lo_.item()
        if lw.get("obj_embed", 0) > 0:
            le_ = O.instance_embedding_loss(s["obj_emb"].flatten(0, 1),
                                            oid.flatten(0, 1))
            total = total + lw["obj_embed"] * le_
            parts["obj_embed"] = le_.item()
        if lw.get("obj_depth", 0) > 0:
            ld_ = O.object_depth_loss(s["depth"][:, :, 0], batch["obj_dmin"],
                                      batch["obj_dmax"], oid)
            total = total + lw["obj_depth"] * ld_
            parts["obj_depth"] = ld_.item()

    lconf = O.confidence_loss(s["conf"], s["depth"], sd, sv)
    total = total + lw["conf"] * lconf
    parts["conf"] = lconf.item()

    if lw.get("sky", 0) > 0 and "sky_mask" in batch:
        lsky = O.sky_depth_loss(s["depth"], batch["sky_mask"], lw.get("sky_far", 70.0))
        total = total + lw["sky"] * lsky
        parts["sky"] = lsky.detach().item()

    # ---- distillation from the teacher
    if t is not None and lw["align"] > 0 and s["attn"]:
        # Reliability weights: a row is only a target where the teacher actually
        # had support and is confident.  Detached by construction.
        has = batch["pt_mask"].any(-1).flatten(1).float()
        w = has * t["patch_conf"].flatten(1).detach()
        la = 0.0
        layers = range(len(s["attn"]))
        for i in layers:
            la = la + attention_alignment_loss(t["attn"][i], s["attn"][i], w)
        la = la / max(1, len(s["attn"]))
        total = total + lw["align"] * la
        parts["align"] = la.detach().item()

    if t is not None and lw.get("encoder_distill", 0) > 0:
        has = batch["pt_mask"].any(-1).flatten(1).float()
        lf = O.encoder_distill_loss(
            s.get("distill_feat"), t.get("fused_tokens"), has,
            t["patch_conf"].flatten(1))
        if lf is not None:
            total = total + lw["encoder_distill"] * lf
            parts["enc_dist"] = lf.detach().item()

    if t is not None and lw["guide"] > 0:
        ld = O.dense_guidance_loss(s["depth"], t["depth"], t["conf"])
        total = total + lw["guide"] * ld
        parts["guide"] = ld.item()

    # ---- rendering
    if "render_rgb" in out:
        pred = out["render_rgb"].flatten(0, 1)
        gt = out["tgt_gt"].flatten(0, 1)
        # SIG-style frequency matching: withhold image frequencies the
        # representation cannot resolve. The support map is DETACHED -- left
        # attached, the model could push depth outward to blur away its own
        # errors instead of fixing them.
        if lw.get("freq_match", 0) > 0 and "render_depth" in out:
            rd = out["render_depth"].flatten(0, 1).detach()
            sup = O.depth_support(rd, lw.get("freq_near", 8.0),
                                  lw.get("freq_far", 60.0))
            pred, gt = O.frequency_matched(pred, gt, sup,
                                           strength=lw["freq_match"])
            parts["freq_sup"] = float(sup.mean())

        lr, rp = model_render_loss(model, pred, gt)
        total = total + lw["render"] * lr
        parts.update({f"r_{k}": float(v) for k, v in rp.items()})

        # ---- diffusion prior: a second, appearance-side teacher.
        # Frozen, training-only, and applied to a random subset of rendered
        # views so the cost stays a few percent of a step.
        # DDP does not forward arbitrary attributes, so unwrap before looking
        # the critic up. Getting this wrong once silently skipped the loss for
        # a whole run, so a missing critic is now a hard error rather than a
        # no-op.
        want_diff = (lw.get("diff_feature", 0) > 0 or lw.get("diff_sds", 0) > 0)
        dprior = getattr(getattr(model, "module", model), "_diff_prior", None)
        if want_diff and dprior is None:
            raise RuntimeError(
                "diff_feature/diff_sds requested but no diffusion prior is "
                "attached to the model")
        if dprior is not None and want_diff:
            k = min(int(lw.get("diff_views", 2)), pred.shape[0])
            sel = torch.randperm(pred.shape[0], device=pred.device)[:k]
            pv, gv = pred[sel].clamp(0, 1), gt[sel]
            if lw.get("diff_feature", 0) > 0:
                lfe = dprior.feature_loss(pv, gv)
                total = total + lw["diff_feature"] * lfe
                parts["diff_feat"] = lfe.item()
            if lw.get("diff_sds", 0) > 0:
                lsd = dprior.sds_loss(pv)
                total = total + lw["diff_sds"] * lsd
                parts["diff_sds"] = lsd.item()

        n_in = len(out.get("in_idx", []))
        lcov = (
            O.coverage_loss(out["render_alpha"][:, :n_in], sv[:, out["in_idx"]])
            if n_in else out["render_alpha"].sum() * 0.0
        )
        total = total + lw["coverage"] * lcov
        parts["coverage"] = lcov.item()

        if lw.get("transparency", 0) > 0 and "render_distortion" in out:
            lt = O.transparency_loss(out["render_distortion"], out["render_alpha"])
            if lt is not None:
                total = total + lw["transparency"] * lt
                parts["transp"] = lt.detach().item()

        lg = sum(O.gaussian_regularization(g) for g in out["scenes"]) / len(out["scenes"])
        total = total + lw["reg"] * lg
        parts["reg"] = lg.detach().item()

    # ---- synthesised LiDAR sweep
    want_lidar = any(lw.get(k, 0) > 0 for k in
                     ("lidar", "lidar_range", "lidar_occupancy", "lidar_intensity"))
    if "beams" in out and want_lidar:
        lr_sum = lo_sum = 0.0
        li = 0.0
        for b, (bo, dirs_s, origin, R) in enumerate(out["beams"]):
            elev = cfg.get("beam_elev_deg") or HDL32E_ELEV_DEG
            gt_rng, gt_int = points_to_range_image(
                batch["lidar_ref"][b][:, :3], origin, R,
                elev, bo.range_img.shape[1],
                extra=batch["lidar_ref"][b][:, 4] / 255.0,
            )
            rng_t, occ_t = O.lidar_synthesis_loss(
                bo.range_img, bo.alpha, gt_rng, split=True)
            lr_sum = lr_sum + rng_t
            lo_sum = lo_sum + occ_t
            li = li + O.lidar_intensity_loss(bo.feat, gt_int, gt_rng)
        n_b = len(out["beams"])
        lr_sum, lo_sum = lr_sum / n_b, lo_sum / n_b
        # `lidar` keeps the old grouped behaviour (range + 0.2*occupancy);
        # `lidar_range` / `lidar_occupancy` override it when either is set.
        w_rng = lw.get("lidar_range")
        w_occ = lw.get("lidar_occupancy")
        if w_rng is None and w_occ is None:
            w_rng, w_occ = lw.get("lidar", 0.0), lw.get("lidar", 0.0) * 0.2
        else:
            w_rng, w_occ = w_rng or 0.0, w_occ or 0.0
        if w_rng:
            total = total + w_rng * lr_sum
            parts["lid_rng"] = lr_sum.detach().item() if not isinstance(lr_sum, float) else 0.0
        if w_occ:
            total = total + w_occ * lo_sum
            parts["lid_occ"] = lo_sum.detach().item() if not isinstance(lo_sum, float) else 0.0
        if lw.get("lidar_intensity", 0) > 0 and not isinstance(li, float):
            li = li / n_b
            total = total + lw["lidar_intensity"] * li
            parts["lid_int"] = li.detach().item()

    # ---- cross-view consistency
    if lw["consist"] > 0:
        from .models.branches import unproject_dense

        pts = unproject_dense(s["depth"], batch["K"], batch["cam2ref"])
        lcs = 0.0
        for b in range(pts.shape[0]):
            lcs = lcs + O.cross_view_consistency(
                pts[b], s["conf"][b, :, 0], batch["ref2cam"][b], batch["K"][b],
                s["depth"][b], s["depth"].shape[-2], s["depth"].shape[-1],
            )
        lcs = lcs / pts.shape[0]
        total = total + lw["consist"] * lcs
        parts["consist"] = lcs.detach().item()

    return total, parts


_render_loss = {}


def model_render_loss(model, pred, gt):
    dev = pred.device
    if "fn" not in _render_loss:
        _render_loss["fn"] = O.RenderLoss().to(dev)
    return _render_loss["fn"](pred, gt)


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    torch.manual_seed(cfg["seed"] + local_rank)

    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logf = os.path.join(out_dir, "train.log")
    if is_main():
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

    ds, sensor = build_dataset(cfg["data"], "train", cfg.get("dataset", "nuscenes"))
    # The sensor description travels with the data, not the config, so the beam
    # renderer and the ring embedding always match the dataset in use.
    cfg.setdefault("model", {})
    cfg["model"]["n_rings"] = sensor["n_rings"]
    if sensor["beam_elev_deg"] is not None:
        cfg["model"]["beam_elev_deg"] = sensor["beam_elev_deg"]
    cfg["beam_elev_deg"] = sensor["beam_elev_deg"]
    sampler = DistributedSampler(ds, shuffle=True) if world > 1 else None
    dl = DataLoader(
        ds, batch_size=cfg["batch_size"], sampler=sampler, shuffle=sampler is None,
        num_workers=cfg["workers"], collate_fn=collate, pin_memory=True,
        drop_last=True, persistent_workers=cfg["workers"] > 0,
        prefetch_factor=2 if cfg["workers"] > 0 else None,
    )

    mcfg = ModelCfg(**cfg["model"])
    model = LGAD3D(mcfg).to(dev)
    if cfg.get("resume"):
        sd = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        own = model.state_dict()
        # Shape-aware resume: a checkpoint from before an architecture change
        # (e.g. a head that gained an output channel) must contribute every
        # tensor that still matches and leave the rest at fresh init.
        # `strict=False` alone does not do this -- it tolerates missing keys but
        # still raises on a size mismatch.
        src = {k: v for k, v in sd["model"].items()
               if k in own and own[k].shape == v.shape}
        skipped = [k for k, v in sd["model"].items()
                   if k in own and own[k].shape != v.shape]
        missing, unexpected = model.load_state_dict(src, strict=False)
        log(f"resumed {cfg['resume']}: loaded {len(src)} tensors, "
            f"{len(skipped)} shape-mismatched (left at init), "
            f"{len(missing)} missing, {len(unexpected)} unexpected", logf)
        if skipped:
            log(f"  reinitialised: {', '.join(skipped[:6])}"
                + (" ..." if len(skipped) > 6 else ""), logf)

    n_tot = sum(p.numel() for p in model.parameters())
    n_stu = sum(p.numel() for p in model.student.parameters())
    n_dep = sum(p.numel() for n, p in model.named_parameters()
                if not n.startswith("teacher."))
    log(f"params: total {n_tot/1e6:.1f}M | deployed {n_dep/1e6:.1f}M "
        f"| student branch {n_stu/1e6:.1f}M", logf)
    log(f"train items {len(ds)} | world {world} | batch {cfg['batch_size']}", logf)

    # Frozen appearance critic, attached to the module so the loss can reach it
    # without threading it through every call. Not a parameter of the model, so
    # it is never optimised, never checkpointed and never deployed.
    if any(ph.get("loss_weights", {}).get(k, 0) > 0
           for ph in cfg["phases"] for k in ("diff_feature", "diff_sds")):
        from lgad3d.losses.diffusion_prior import DiffusionPrior
        model._diff_prior = DiffusionPrior(device=dev)
        log(f"diffusion prior attached: "
            f"{sum(p.numel() for p in model._diff_prior.parameters())/1e6:.0f}M frozen params "
            f"(training only)", logf)

    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model

    phases = cfg["phases"]
    global_step = 0
    for ph in phases:
        name = ph["name"]
        steps = ph["steps"]
        lw = ph["loss_weights"]
        log(f"\n=== phase '{name}' for {steps} steps ===", logf)

        # Which parameters this phase updates.
        for p in model.parameters():
            p.requires_grad_(False)
        groups = []
        if name == "teacher":
            tgt = list(model.teacher.parameters())
        elif name == "student":
            tgt = list(model.student.parameters())
        else:  # 'full'
            tgt = (
                list(model.student.parameters())
                + list(model.point_head.parameters())
                + list(model.to_scaffold.parameters())
                + list(model.fusion.parameters())
                + list(model.voxel_head.parameters())
                + (list(model.envmap.parameters()) if model.envmap is not None else [])
            )
        for p in tgt:
            p.requires_grad_(True)

        bb_names = set()
        if name == "teacher":
            bb_names = {id(p) for p in model.teacher.backbone.parameters()}
        else:
            bb_names = {id(p) for p in model.student.backbone.parameters()}
        backbone_ps = [p for p in tgt if id(p) in bb_names]
        other_ps = [p for p in tgt if id(p) not in bb_names]
        groups = [
            {"params": other_ps, "lr": ph["lr"]},
            {"params": backbone_ps, "lr": ph["lr"] * ph.get("backbone_lr_mult", 0.1)},
        ]
        opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))
        warm = ph.get("warmup", 200)

        def lr_at(it):
            if it < warm:
                return it / max(1, warm)
            p = (it - warm) / max(1, steps - warm)
            return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

        it = 0
        t0 = time.time()
        ema = {}
        while it < steps:
            if sampler is not None:
                sampler.set_epoch(global_step)
            for batch in dl:
                if it >= steps:
                    break
                batch = to_device(batch, dev)
                for gi, g in enumerate(opt.param_groups):
                    g["lr"] = ph["lr"] * (1 if gi == 0 else ph.get("backbone_lr_mult", 0.1)) * lr_at(it)

                if name == "teacher":
                    batch["pt_mask"], _ = lidar_dropout(batch["pt_mask"], ph.get("lidar_dropout", 0.3))

                do_render = name == "full"
                tgt_sel, in_idx = None, None
                if do_render:
                    # Rasterising all 12 targets every step is the dominant cost.
                    # Sample input views (which carry the LiDAR depth and
                    # coverage terms) and offset views (which carry the
                    # novel-view term) independently; over a few hundred steps
                    # every view is seen, and the objective is unchanged in
                    # expectation.  Input views come first in the render stack.
                    n_v = batch["image"].shape[1]
                    n_all = batch["tgt_image"].shape[1]
                    ki = min(ph.get("n_render_input", n_v), n_v)
                    ko = ph.get("n_render_offset", 3)
                    in_idx = torch.randperm(n_v, device=dev)[:ki].sort().values
                    off = torch.randperm(n_all - n_v, device=dev)[:ko] + n_v
                    tgt_sel = torch.cat([in_idx, off])

                do_beam = do_render and any(
                    lw.get(k, 0) > 0 for k in
                    ("lidar", "lidar_range", "lidar_occupancy", "lidar_intensity"))
                out = ddp(
                    batch,
                    want_teacher=(name != "student" or lw["align"] > 0
                                  or lw["guide"] > 0
                                  or lw.get("encoder_distill", 0) > 0)
                    and model.teacher is not None,
                    render=do_render,
                    render_lidar=do_beam,
                    topk=cfg.get("render_topk", 192),
                    tgt_sel=tgt_sel,
                    want_distortion=do_render and lw.get("transparency", 0) > 0,
                    lidar_n_az=ph.get("lidar_n_az", 256),
                    lidar_topk=ph.get("lidar_topk", 64),
                    elev_deg=cfg.get("beam_elev_deg"),
                )
                if do_render:
                    out["tgt_gt"] = batch["tgt_image"][:, tgt_sel]
                    out["in_idx"] = in_idx

                loss, parts = compute_losses(ddp, out, batch, cfg, name, lw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(tgt, cfg["grad_clip"])
                if torch.isfinite(gn):
                    opt.step()
                else:
                    log(f"[warn] step {it}: non-finite grad norm, skipped", logf)

                for k_, v_ in parts.items():
                    ema[k_] = v_ if k_ not in ema else 0.98 * ema[k_] + 0.02 * v_
                ema["loss"] = loss.item() if "loss" not in ema else 0.98 * ema["loss"] + 0.02 * loss.item()

                if it % cfg["log_every"] == 0:
                    sp = (time.time() - t0) / max(1, it + 1)
                    msg = " ".join(f"{k_}={v_:.4f}" for k_, v_ in sorted(ema.items()))
                    log(f"[{name}] {it}/{steps} {sp:.2f}s/it lr={opt.param_groups[0]['lr']:.2e} {msg}", logf)
                if it > 0 and it % cfg["ckpt_every"] == 0 and is_main():
                    torch.save({"model": model.state_dict(), "cfg": cfg, "phase": name, "it": it},
                               os.path.join(out_dir, "last.pth"))
                it += 1
                global_step += 1

        if is_main():
            torch.save({"model": model.state_dict(), "cfg": cfg, "phase": name},
                       os.path.join(out_dir, f"phase_{name}.pth"))
            torch.save({"model": model.state_dict(), "cfg": cfg, "phase": name},
                       os.path.join(out_dir, "last.pth"))
        log(f"=== phase '{name}' done in {(time.time()-t0)/60:.1f} min ===", logf)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
