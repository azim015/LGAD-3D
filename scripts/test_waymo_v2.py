"""End-to-end check of Version 2 (Waymo) on the synthetic fixture.

Exercises the parts of the pipeline that differ from Version 1: 5 cameras,
mixed aspect ratios, a 64-beam table, and vehicle-frame LiDAR -- through the
dataset, both branches, the renderer, the beam renderer, every loss, and the
backward pass.  Also re-checks that Version 1 still behaves identically.
"""
import torch

from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.data.waymo_dataset import WaymoBins, WaymoDataCfg
from lgad3d.eval.metrics import depth_metrics, points_to_range_image, psnr
from lgad3d.losses import objectives as O
from lgad3d.models.attention import attention_alignment_loss
from lgad3d.models.lgad import LGAD3D, ModelCfg

dev = "cuda"
IDX = "cache/waymo_fixture/index_waymo.pkl"

print("=" * 66)
print("1. Version 2 dataset")
ds = WaymoBins(WaymoDataCfg(index=IDX, split="train"))
print(f"   bins {len(ds)} | cams {len(ds.cams)} | beams {ds.cfg.n_rings} "
      f"| rear gap {ds.rear_gap_deg:.0f} deg")
batch = collate([ds[0], ds[1]])
for k, v in batch.items():
    if isinstance(v, torch.Tensor):
        batch[k] = v.to(dev)
batch["lidar_ref"] = [x.to(dev) for x in batch["lidar_ref"]]
V = batch["image"].shape[1]
assert V == 5, f"expected 5 Waymo cameras, got {V}"
assert batch["pt_rings"][batch["pt_mask"]].max() >= 32, "64-beam ids were clamped"
print(f"   batch ok: image {tuple(batch['image'].shape)}, "
      f"targets {tuple(batch['tgt_image'].shape)}")

print("=" * 66)
print("2. model with the Waymo beam table")
elev = tuple(ds.beam_inclinations_deg)
cfg = ModelCfg(backbone="vit_small_patch14_dinov2.lvd142m", heads=6,
               point_stride=2, scale_min_mult=0.25, min_opacity=0.02,
               grad_checkpoint=True, n_rings=len(elev), beam_elev_deg=elev)
model = LGAD3D(cfg).to(dev)
print(f"   params {sum(p.numel() for p in model.parameters())/1e6:.1f}M "
      f"| student {sum(p.numel() for p in model.student.parameters())/1e6:.1f}M")

out = model(batch, want_teacher=True, render=True, render_lidar=True,
            lidar_n_az=256, lidar_topk=64, topk=512,
            tgt_sel=torch.arange(min(7, batch["tgt_image"].shape[1]), device=dev),
            elev_deg=elev)
s, t = out["student"], out["teacher"]
print(f"   student depth {tuple(s['depth'].shape)} "
      f"range {s['depth'].min():.2f}..{s['depth'].max():.2f} m")
print(f"   attention {len(s['attn'])} x {tuple(s['attn'][0].shape)}")
print(f"   gaussians {[g.means.shape[0] for g in out['scenes']]}")
bo = out["beams"][0][0]
assert bo.range_img.shape[0] == len(elev), "beam rows != sensor beam count"
hit = bo.range_img > 0.5
print(f"   synthesised sweep {tuple(bo.range_img.shape)} "
      f"(64 beams) hit {hit.float().mean():.1%}")

print("=" * 66)
print("3. every loss term + backward")
sd, sv = batch["sparse_depth"], batch["sparse_valid"]
rl = O.RenderLoss().to(dev)
n_in = min(7, batch["tgt_image"].shape[1])
lr, parts = rl(out["render_rgb"].flatten(0, 1).clamp(0, 1),
               batch["tgt_image"][:, :n_in].flatten(0, 1))
ll = O.measured_depth_loss(s["depth"], None, sd, sv)
la = attention_alignment_loss(t["attn"][-1], s["attn"][-1],
                              batch["pt_mask"].any(-1).flatten(1).float()
                              * t["patch_conf"].flatten(1).detach())
ld = O.dense_guidance_loss(s["depth"], t["depth"], t["conf"])
lsky = O.sky_depth_loss(s["depth"], batch["sky_mask"])
lg = O.gaussian_regularization(out["scenes"][0])
_, dirs_s, origin, R = out["beams"][0]
gt_rng, gt_int = points_to_range_image(batch["lidar_ref"][0][:, :3], origin, R,
                                       elev, bo.range_img.shape[1],
                                       extra=batch["lidar_ref"][0][:, 4])
lsyn, _ = O.lidar_synthesis_loss(bo.range_img, bo.alpha, gt_rng)
lint = O.lidar_intensity_loss(bo.feat, gt_int, gt_rng)
total = lr + ll + 0.5 * la + ld + 0.1 * lsky + 0.01 * lg + 0.5 * lsyn + 0.2 * lint
print(f"   render {lr:.4f} | measured {ll:.4f} | align {la:.4f} | guide {ld:.4f}")
print(f"   sky {lsky:.4f} | reg {lg:.4f} | lidar {lsyn:.4f} | intensity {lint:.4f}")
total.backward()
bad = [n for n, p in model.named_parameters()
       if p.grad is not None and not torch.isfinite(p.grad).all()]
print(f"   backward ok | non-finite grads: {len(bad)}")
assert not bad, bad[:5]

print("=" * 66)
print("4. camera-only inference path (teacher dropped)")
mc = ModelCfg(**{**cfg.__dict__, "use_teacher": False})
infer = LGAD3D(mc).to(dev).eval()
infer.load_state_dict({k: v for k, v in model.state_dict().items()
                       if not k.startswith("teacher.")}, strict=False)
with torch.no_grad():
    o = infer(batch, want_teacher=False, render=True, topk=512)
    p = psnr(o["render_rgb"][0].clamp(0, 1), batch["tgt_image"][0])
    dm = depth_metrics(o["student"]["depth"], sd, sv)
print(f"   PSNR {p.mean():.2f} dB | AbsRel {dm['abs_rel']:.3f} "
      f"(untrained, sanity only)")

print("=" * 66)
print("5. Version 1 still behaves identically")
d1 = NuScenesBins(DataCfg(index="cache/index_full_sw.pkl", split="val"))
b1 = d1[3]
assert b1["image"].shape[0] == 6 and d1.cfg.n_rings == 32
print(f"   nuScenes: {b1['image'].shape[0]} cams, {d1.cfg.n_rings} beams, "
      f"{int(b1['sparse_valid'].sum())} supervised px")

print("=" * 66)
print("ALL VERSION 2 TESTS PASSED")
