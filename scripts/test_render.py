"""Sanity + speed checks for the pure-PyTorch rasteriser and beam renderer."""
import math
import time

import torch

from lgad3d.render.rasterizer import rasterize
from lgad3d.render.beam_render import beam_directions, render_beams

dev = "cuda"
torch.manual_seed(0)


def eye_view(dist=0.0):
    v = torch.eye(4, device=dev)
    v[2, 3] = dist
    return v


def intr(H, W, f=None):
    f = f or 0.8 * W
    K = torch.eye(3, device=dev)
    K[0, 0] = K[1, 1] = f
    K[0, 2], K[1, 2] = W / 2, H / 2
    return K


print("=" * 60)
print("1. single centred Gaussian lands at the principal point")
H, W = 64, 64
means = torch.tensor([[0.0, 0.0, 5.0]], device=dev)
scales = torch.full((1, 3), 0.05, device=dev)
quats = torch.tensor([[1.0, 0, 0, 0]], device=dev)
op = torch.ones(1, device=dev)
col = torch.ones(1, 3, device=dev)
out = rasterize(means, scales, quats, op, col, eye_view(), intr(H, W), H, W)
am = out.alpha[0]
yx = (am == am.max()).nonzero()[0]
print(f"   peak at (y,x)={tuple(yx.tolist())} expected ~(32,32)  alpha={am.max():.3f}")
print(f"   depth at peak = {out.depth[0, yx[0], yx[1]].item():.3f} (expect 5.0)")
assert abs(yx[0].item() - 32) <= 1 and abs(yx[1].item() - 32) <= 1

print("=" * 60)
print("2. occlusion: opaque near Gaussian hides a far one")
means = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 10.0]], device=dev)
scales = torch.full((2, 3), 0.5, device=dev)
quats = torch.tensor([[1.0, 0, 0, 0]] * 2, device=dev)
op = torch.tensor([1.0, 1.0], device=dev)
col = torch.tensor([[1.0, 0, 0], [0.0, 1.0, 0]], device=dev)
out = rasterize(means, scales, quats, op, col, eye_view(), intr(H, W), H, W)
c = out.rgb[:, 32, 32]
print(f"   centre colour = {[round(x,3) for x in c.tolist()]} (expect red)")
print(f"   centre depth  = {out.depth[0,32,32].item():.3f} (expect ~3.0)")
assert c[0] > 0.9 and c[1] < 0.1

print("=" * 60)
print("3. a plane of Gaussians renders correct metric depth")
n = 80
gy, gx = torch.meshgrid(
    torch.linspace(-3, 3, n, device=dev), torch.linspace(-3, 3, n, device=dev), indexing="ij"
)
z = torch.full_like(gx, 8.0)
means = torch.stack([gx, gy, z], -1).reshape(-1, 3)
N = means.shape[0]
scales = torch.full((N, 3), 0.06, device=dev)
quats = torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)
op = torch.full((N,), 1.0, device=dev)
col = torch.rand(N, 3, device=dev)
out = rasterize(means, scales, quats, op, col, eye_view(), intr(H, W), H, W)
m = out.alpha[0] > 0.5
print(f"   covered px {m.float().mean():.2%}  depth mean={out.depth[0][m].mean():.3f} "
      f"std={out.depth[0][m].std():.4f} (expect 8.0, ~0)")
assert abs(out.depth[0][m].mean().item() - 8.0) < 0.05

print("=" * 60)
print("4. gradients flow to every parameter")
means = (torch.rand(500, 3, device=dev) * 4 - 2)
means[:, 2] += 6
means.requires_grad_(True)
# anisotropic scales + random rotations, else the quaternion gradient is
# legitimately zero (an isotropic Gaussian is rotation invariant)
scales = (torch.rand(500, 3, device=dev) * 0.15 + 0.05).requires_grad_(True)
quats = torch.randn(500, 4, device=dev).requires_grad_(True)
op = torch.full((500,), 0.6, device=dev, requires_grad=True)
col = torch.rand(500, 3, device=dev, requires_grad=True)
out = rasterize(means, scales, quats, op, col, eye_view(), intr(H, W), H, W)
out.rgb.square().mean().backward()
for nm, t in [("means", means), ("scales", scales), ("quats", quats), ("op", op), ("col", col)]:
    g = t.grad
    print(f"   {nm:7s} grad finite={bool(torch.isfinite(g).all())} |g|={g.abs().mean():.3e}")
    assert torch.isfinite(g).all() and g.abs().mean() > 0

print("=" * 60)
print("5. throughput at the nuScenes training resolution (224x406, 6 views)")
H, W = 224, 406
N = 150_000
means = torch.randn(N, 3, device=dev) * 12
means[:, 2] = means[:, 2].abs() + 3
scales = torch.full((N, 3), 0.12, device=dev)
quats = torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)
op = torch.full((N,), 0.5, device=dev)
col = torch.rand(N, 3, device=dev)
for p in (means, scales, quats, op, col):
    p.requires_grad_(True)
torch.cuda.synchronize()
t0 = time.time()
tot = 0.0
for _ in range(6):
    out = rasterize(means, scales, quats, op, col, eye_view(), intr(H, W), H, W)
    tot = tot + out.rgb.square().mean()
torch.cuda.synchronize()
tf = time.time() - t0
t0 = time.time()
tot.backward()
torch.cuda.synchronize()
tb = time.time() - t0
print(f"   N={N}  fwd 6 views {tf*1000:.0f} ms | bwd {tb*1000:.0f} ms")
print(f"   peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

print("=" * 60)
print("6. beam renderer recovers the range of a wall")
torch.cuda.reset_peak_memory_stats()
n = 160
a = torch.linspace(-math.pi, math.pi, n, device=dev)
h = torch.linspace(-2, 4, 40, device=dev)
R = 15.0
aa, hh = torch.meshgrid(a, h, indexing="ij")
means = torch.stack([R * torch.cos(aa), R * torch.sin(aa), hh], -1).reshape(-1, 3)
N = means.shape[0]
scales = torch.full((N, 3), 0.35, device=dev)
quats = torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)
op = torch.full((N,), 1.0, device=dev)
dirs, az, el = beam_directions(n_az=512, device=dev)
origin = torch.zeros(3, device=dev)
t0 = time.time()
bo = render_beams(means, scales, quats, op, origin, dirs)
torch.cuda.synchronize()
print(f"   {time.time()-t0:.3f} s  peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
hit = bo.range_img > 0
print(f"   hit rate {hit.float().mean():.2%}  range mean={bo.range_img[hit].mean():.3f} "
      f"std={bo.range_img[hit].std():.3f} (expect ~15.0)")
assert abs(bo.range_img[hit].mean().item() - 15.0) < 0.5
# The wall spans the full azimuth over a 6 m height band, so roughly half the
# beams must return.  A correct-looking mean range with a collapsed hit rate is
# the signature of rays being binned against the wrong beam row -- which is
# exactly what a mis-ordered elevation table causes, and it is otherwise silent.
assert hit.float().mean().item() > 0.40, "beam hit rate collapsed"

print("=" * 60)
print("ALL RENDER TESTS PASSED")
