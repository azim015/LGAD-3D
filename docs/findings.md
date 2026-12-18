# Findings from building this

Things that were not obvious, cost real quality, and would be easy to repeat.
Each was found by measuring, not by reading the code.

## 1. Two separate `0 * inf = NaN` sources in the rasteriser backward

The forward pass was finite everywhere and the renders looked plausible, but
450 parameters received non-finite gradients — and only the parameters that
produce the attention map, which made it look like an attention bug.

It was neither.

* **Splat radius.** `radius = 3*sqrt(mid + sqrt(mid^2 - det))`. For a *circular*
  splat `mid^2 - det` is exactly zero, where `sqrt'` is infinite. The radius is
  only used to size the tile footprint, so its incoming gradient is zero — and
  `0 * inf = NaN`. At initialisation every splat is circular, so this fired on
  step one. Fix: compute the radius under `no_grad`.
* **Behind-camera primitives.** `zc = z.clamp(min=1e-4)` made `fx*x/zc^2` reach
  ~1e22 for primitives behind a camera; `cov2d` then overflowed to `inf`, and
  although those primitives are excluded from binning (so their gradient is
  zero), `inf * 0` is again NaN. Fix: substitute a harmless depth for invalid
  primitives rather than clamping toward zero.

The general shape: *a masked-out quantity with an infinite local derivative
still poisons the backward pass.* Masking the forward is not enough.

`torch.cdist` has the same character and bit us a third time: it takes a square
root, whose derivative is infinite at coincident points, and at initialisation
every attention anchor sits at the same depth. The geometric bias now expands
the squared distance instead.

## 2. A splat near a *neighbouring* camera's optical centre destroys rendered depth

Rendered depth came out at exactly 0.1 m — the near plane — everywhere, while
rendered RGB looked fine, so nothing in the image loss flagged it.

Cause: the six nuScenes cameras are 1-2 m apart. A Gaussian predicted from
`CAM_FRONT_LEFT` at its own minimum depth can land centimetres from `CAM_FRONT`'s
optical centre. There it projects to a screen-filling blob at ~0 depth and wins
every alpha composite. Fix: `near = 0.8 m` plus the standard screen-space radius
clamp. This is specific to multi-camera rigs and does not arise in single-camera
3DGS.

## 3. Per-tile `topk` truncation was costing 1.6 dB, invisibly

The first fully trained model rendered washed-out, tile-blocky images, and the
training log said `coverage = 0.43` — i.e. accumulated alpha of only ~0.57 where
LiDAR had measured a surface.

Measured, holding the weights fixed:

| topk | opacity cull | kept | alpha | recon PSNR | nvs PSNR |
|---|---|---|---|---|---|
| 192 | — | 100% | 0.565 | 17.80 | 17.01 |
| 192 | `>0.02` | 52% | 0.716 | 18.68 | 17.52 |
| 384 | `>0.02` | 52% | 0.893 | 19.42 | 17.79 |
| 768 | `>0.02` | 52% | 0.953 | 19.64 | 17.89 |

**Half of all primitives were effectively transparent, and they were occupying
per-tile `topk` slots ahead of the opaque surface behind them.** The front-most
real surface was being truncated away. Culling by opacity before binning is
nearly free and recovers most of it. This is why compiled 3DGS implementations
prune transparent Gaussians — it is not only a speed optimisation.

## 4. Depth-head initialisation matters more than it should

A plain sigmoid on an inverse-depth parameterisation starts every pixel at
~2 m. For driving scenes the right prior is ~15 m. Biasing the final layer so
the first forward pass predicts 15 m (`heads.depth_init_bias`) removes a long
early phase where the scene is a 2 m shell and the rendering gradients are
meaningless.

## 5. The sky is better handled by Gaussians than by a coarse environment map

The draft argues for a separate background representation, and the model does
predict one. But *removing* the sky Gaussians and letting the 32x128
environment map cover those pixels made things **worse** (recon 19.42 -> 18.63,
nvs 17.79 -> 17.52): a Gaussian carrying the measured pixel colour reproduces
the sky exactly in the input view and approximately in a nearby one, which a
coarse equirectangular map cannot. The background model is still worth having
for the ~5% of pixels the splats genuinely miss — but it is a hole-filler, not a
sky model, at this resolution.

The honest conclusion is that the predicted *depth* of sky pixels (~10 m) is the
real defect, not the fact that they are Gaussians.

## 6. Checks that came back negative, and were still worth running

* **Accumulated LiDAR sweeps corrupting dynamic objects.** Five sweeps are
  accumulated for depth supervision, and the z-buffer keeps the nearest return,
  so a *receding* vehicle's older returns can win. Measured over five scenes:
  only **0.23%** of supervised pixels change by more than 1 m under the
  alternative rule (keyframe returns take precedence). Not worth the loss of
  comparability; left alone.
* **Overriding sky depth at inference.** The most visible artefact in the
  novel-view gallery is a smear in the upper region of front cameras, where no
  LiDAR return ever constrains depth and the model places sky at ~10 m, which
  then shows large parallax over a 0.5 s baseline. Forcing those pixels (above
  the horizon, no LiDAR within 21 px) to a fixed far depth does **not** fix it:
  at 60 m the result is a wash (pooled 20.13 vs 20.12; nvs +0.34 dB, recon
  −0.31 dB), and at 80 m or beyond it is much worse (17.82) because the scene
  builder drops anything past 0.97·d_max, which reduces to the "delete the sky"
  case already shown to hurt. The artefact needs a training-time signal — a sky
  supervision term, or a background model finer than 32×128 — not an inference
  override.
* **Rendering at finer Gaussian density without retraining.** Dropping
  `point_stride` from 2 to 1 at inference *hurt* (recon 19.42 -> 18.12), because
  the splat scale is predicted as a multiple of the sampling footprint, which
  halves. Density is a training-time decision, not an inference knob.

## 7. Environment

No CUDA toolkit on this machine, so `gsplat` and every other compiled splatting
kernel is unavailable; the rasteriser is written in plain PyTorch
(`docs/method.md`, Sec. 5). It reaches ~96 ms forward / 191 ms backward for six
224x406 views at 150k primitives, which is slower than a CUDA kernel but not the
bottleneck here.

Separately: installing `torchvision` without pinning pulled `torch 2.14+cu130`,
which the driver (CUDA 12.2) cannot run, and the leftover `*-cu13` wheels then
shadowed cuDNN so that **every convolution failed with
`CUDNN_STATUS_NOT_INITIALIZED` while matmuls still worked**. On this box: cu12
wheels only, and uninstall the cu13 generation entirely.
