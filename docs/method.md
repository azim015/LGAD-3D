# LGAD-3D — implementation notes

Map from the draft's equations to the code.

## 1. Sensor synchronisation and geometric projection (Sec. 4.1)

| Draft | Code |
|---|---|
| Eq. 1 `p^Cv = T_{Cv<-E} T_{E(tI)<-W} T_{W<-E(tL)} T_{E<-L} p^L` | `data/geometry.py:lidar_to_cam` |
| Eq. 2 pinhole projection + validity | `data/geometry.py:project` |
| resize/crop folded into `K` | `data/geometry.py:adjust_intrinsics` |
| z-buffering of sparse returns | `data/geometry.py:zbuffer_depth_map` |

Ego-motion compensation is real, not nominal: the LiDAR sweep and each camera
carry their own `ego_pose` at their own timestamp, and the chained transform
uses both. Non-keyframe sweeps (up to 5) are pulled in with their own poses,
which roughly 5x the depth supervision density; each is tagged with its age and
converted to a timing confidence `exp(-dt/0.1)`.

Independent object motion is *not* compensated (nuScenes gives no per-return
object velocity at sweep time). Those returns are down-weighted through the
timing confidence rather than silently trusted.

## 2. Point / pixel / patch / beam association (Sec. 4.2)

`data/nuscenes_dataset.py:NuScenesBins._correspondences`.

Every valid projection becomes a record holding the projected pixel, the
camera-axis depth, the intra-patch offset, the intensity, the sweep-age
confidence — and the **beam (ring) index**, which nuScenes stores as the 5th
field of `LIDAR_TOP`. The patch index is Eq. 3, `k = r*Nc + c` with 14 px
patches (the DINOv2 patch size), giving a 16x29 = 464 patch grid at 224x406.

A patch may hold 0, 1 or many returns; all depths are kept (one patch can span
several surfaces) up to `max_pts_per_patch=8`, nearest first, with an explicit
validity mask rather than a zero-depth sentinel. Roughly 73% of patches carry at
least one return.

The beam index is not decoration: it is embedded (`PointToPatchAttention.ring_emb`)
and is what lets the model learn which beams cross which image patch, which is
the structure the LiDAR-synthesis head later inverts.

## 3. Attention (Sec. 4.3-4.4)

`models/attention.py`.

* **Point-to-patch** (Eq. 4) — `PointToPatchAttention`. Variable-length set ->
  one geometric token, attention-pooled from the image patch query. Empty sets
  bypass pooling and receive a learned missing-measurement token. Teacher only.
* **Patch-to-patch** (Eq. 5) — `GeoBiasAttention`. Queries are all `V*464`
  patches of all six views (so attention is cross-view); keys are a stride-2
  average-pooled version of the same grid. The key support is a function of the
  image grid alone, never of LiDAR availability, which is what makes `A^M` and
  `A^R` comparable.
* **Geometric bias** (Eq. 6) — `geometric_bias`, with a learnable `eta`.
  Implemented with an expanded squared distance rather than `cdist`: `cdist`
  takes a square root whose derivative is infinite at coincident points, and at
  initialisation every anchor sits at the same depth.
* **Alignment loss** (Eq. 7) — `attention_alignment_loss`. Head-averaged,
  row-subsampled to bound memory, weighted by `omega = has_lidar_support *
  teacher_confidence`, both detached, so the student cannot dodge supervision by
  predicting low confidence.
* **Shared value streams** (Eq. 8, after MoAI) — `SharedValueAttention`. One
  attention map is applied to an appearance value stream and a geometry value
  stream. Geometry losses therefore shape the same attention the appearance path
  consumes, and no features are mixed across the two modalities. Setting
  `share_value_attention: false` gives each stream its own map; that is the
  ablation of this component.

## 4. Dense geometry and scene reconstruction (Sec. 4.5)

* Depth is predicted through a disparity parameterisation bounded to
  `[1, 80] m` (`heads.py:disp_to_depth`), initialised so the first forward pass
  predicts 15 m everywhere rather than the 2 m a plain sigmoid would give.
* Eq. 9 unprojection — `branches.py:unproject_dense`.
* Scaffold — `models/scaffold.py`. Confidence-weighted hash voxelisation, then
  local spatial attention as scatter-based message passing over the voxel
  6-neighbourhood (spconv is unavailable on this machine; this is the same
  operation without a compiled backend). **The LiDAR cloud never seeds this
  path, not even during training.**
* Dual Gaussian decoder — `models/gaussian_head.py`. Point-anchored primitives
  keep observed detail; voxel-anchored primitives (g=4 per occupied voxel) fill
  sparsely supported regions. Centres are anchor + bounded residual offset;
  scales and offsets are predicted as multiples of the anchor's *metric*
  footprint, so a splat at 60 m is as large relative to its sampling density as
  one at 5 m.
* Background — `models/envmap.py`. The sky has no finite LiDAR depth, so it is a
  predicted low-resolution equirectangular environment map composited with
  weight `1 - alpha`, not Gaussian surface.

## 5. Rendering

`render/` — a tile-based differentiable 3DGS rasteriser written in plain
PyTorch, because this machine has no CUDA toolkit and the usual compiled
kernels cannot be built. Validated in `scripts/test_render.py` against
analytically known scenes (centred splat, occlusion ordering, a plane at a known
metric depth) and for finite gradients w.r.t. every attribute.

Two guards matter and are easy to get wrong:

* `near = 0.8 m`. A splat predicted from one camera can land centimetres from a
  *neighbouring* rig camera's optical centre; it then projects to a
  screen-filling blob at ~0 depth and wins every alpha composite, which silently
  destroys rendered depth while leaving RGB plausible.
* the splat radius is computed under `no_grad`. For a circular splat the
  eigenvalue discriminant is exactly zero, where `sqrt'` is infinite, so the
  zero incoming gradient becomes `0 * inf = NaN`.

## 6. LiDAR synthesis — the deployment-time range output

`render/beam_render.py`. The real HDL-32E beam pattern (32 elevations, 1024
azimuths) is cast through the predicted Gaussian scene. For a ray `o + t d` and
a Gaussian `(mu, Sigma)` with `A = Sigma^-1`, the quadratic
`f(t) = (o - mu + t d)^T A (o - mu + t d)` is minimised at
`t* = -(d^T A e)/(d^T A d)` with `e = o - mu`, giving a closed-form peak
response and range; responses are composited front-to-back exactly as in
rasterisation, so the output is the expected first-return range. Binning happens
in the *sensor* frame, where beam rows are constant-elevation by construction.

This is what makes the system usable on a camera-only vehicle: it does not just
render pictures, it emits a synthetic sweep in the same format a LiDAR consumer
expects.

## 7. Objectives and schedule (Sec. 4.6)

`losses/objectives.py` and `train.py`. Eq. 10 term by term:

| term | function | note |
|---|---|---|
| `L_L` | `measured_depth_loss` | Eq. 11, Huber, on the dense head *and* the rendered depth, sampled at the projected pixels — never a per-patch average |
| `L_A` | `attention_alignment_loss` | Eq. 7 |
| `L_D` | `dense_guidance_loss` | teacher depth where teacher confidence is high; estimated targets stay separate from measured ones |
| `L_R` | `RenderLoss` | L1 + (1-SSIM) + LPIPS |
| `L_C` | `cross_view_consistency` | penalises geometry floating in front of what another camera sees |
| `L_G` | `gaussian_regularization` | scale, anisotropy, opacity |
| | `coverage_loss` | opacity must be present where LiDAR measured a return, so the model cannot dodge `L_L` by going transparent |
| | `confidence_loss` | confidence is trained against actual depth error |

Three phases, as specified: fit the teacher on aligned RGB + 30%-withheld LiDAR
(withheld returns are still supervised, which is what teaches completion rather
than copying); freeze it and train the student on measured depth + guidance +
attention alignment; then train the scaffold, Gaussian decoder and background
with rendering while fine-tuning the student.

## 8. What inference uses

Student branch, scaffold fusion, Gaussian decoder, background head, renderer.
Fixed camera intrinsics and rig extrinsics. **No LiDAR, no measured depth, no
teacher, no LiDAR-derived scale fitting.** `eval/evaluate.py` constructs the
model with `use_teacher=False` and drops every `teacher.*` key from the
checkpoint, so this is enforced rather than merely intended.
