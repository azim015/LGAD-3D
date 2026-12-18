"""End-to-end forward/backward smoke test on one real nuScenes sample."""
import time

import torch

from lgad3d.data.nuscenes_dataset import DataCfg, NuScenesBins, collate
from lgad3d.models.lgad import LGAD3D, ModelCfg
from lgad3d.models.attention import attention_alignment_loss
from lgad3d.losses import objectives as O

dev = "cuda"
ds = NuScenesBins(DataCfg(split="train"))
batch = collate([ds[10], ds[400]])
for k, v in batch.items():
    if isinstance(v, torch.Tensor):
        batch[k] = v.to(dev)
batch["lidar_ref"] = [x.to(dev) for x in batch["lidar_ref"]]

model = LGAD3D(ModelCfg()).to(dev)
n = sum(p.numel() for p in model.parameters())
ns = sum(p.numel() for p in model.student.parameters())
print(f"params total {n/1e6:.1f}M | student (deployed) {ns/1e6:.1f}M")

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
out = model(batch, want_teacher=True, render=True, render_lidar=True)
torch.cuda.synchronize()
print(f"forward {time.time()-t0:.2f}s  peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

s, t = out["student"], out["teacher"]
print(f"student depth {tuple(s['depth'].shape)} range "
      f"{s['depth'].min():.2f}..{s['depth'].max():.2f}")
print(f"teacher depth range {t['depth'].min():.2f}..{t['depth'].max():.2f}")
print(f"attn maps {len(s['attn'])} x {tuple(s['attn'][0].shape)}")
print(f"gaussians per sample: {[g.means.shape[0] for g in out['scenes']]}")
print(f"render rgb {tuple(out['render_rgb'].shape)} "
      f"alpha mean {out['render_alpha'].mean():.3f}")
bo = out["beams"][0][0]
hit = bo.range_img > 0
print(f"synthesised LiDAR: {tuple(bo.range_img.shape)} hit {hit.float().mean():.2%} "
      f"range {bo.range_img[hit].min():.1f}..{bo.range_img[hit].max():.1f} m")

# losses
rl = O.RenderLoss().to(dev)
lr, parts = rl(out["render_rgb"].flatten(0, 1).clamp(0, 1), batch["tgt_image"].flatten(0, 1))
sv = batch["sparse_valid"]
ll = O.measured_depth_loss(
    s["depth"], out["render_depth"][:, : sv.shape[1]], batch["sparse_depth"], sv
)
la = attention_alignment_loss(t["attn"][-1], s["attn"][-1], t["patch_conf"].flatten(1))
ld = O.dense_guidance_loss(s["depth"], t["depth"], t["conf"])
lg = O.gaussian_regularization(out["scenes"][0])
loss = lr + ll + 0.5 * la + ld + 0.01 * lg
print(f"losses: render {lr.item():.4f} {parts} | measured {ll.item():.4f} | "
      f"align {la.item():.4f} | guide {ld.item():.4f} | reg {lg.item():.4f}")

t0 = time.time()
loss.backward()
torch.cuda.synchronize()
print(f"backward {time.time()-t0:.2f}s  peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
bad = [n for n, p in model.named_parameters()
       if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()]
none = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
print(f"non-finite grads: {len(bad)} | params without grad: {len(none)}")
if none[:8]:
    print("  e.g.", none[:8])
print("SMOKE TEST OK")
