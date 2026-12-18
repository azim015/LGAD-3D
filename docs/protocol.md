# Evaluation protocol, and what the comparisons do and do not show

## Data actually available on this machine

`/home/arezaei/datasets/nuscenes_trainval` holds the full `v1.0-trainval`
metadata but only part of the sensor blobs: **6,743 keyframes over 170 scenes**,
of the 34,149 keyframes / 850 scenes in the complete split. The index builder
(`lgad3d/data/build_index.py`) keeps only keyframes whose six camera files and
LiDAR file all exist, so nothing is silently half-loaded.

Split by the **official nuScenes scene lists**, intersected with what is present:

| split | scenes | keyframes | bins (items) |
|---|---|---|---|
| train | 139 | 5,512 | 5,234 |
| val | 31 | 1,231 | 1,169 |

No scene appears in both. The split is by scene, not by frame, so there is no
temporal leakage between train and val.

## Task definition

A **bin** is three consecutive keyframes `(t-1, t, t+1)` at 2 Hz, i.e. +/- 0.5 s
of ego motion. The centre keyframe's six surround cameras are the only model
input. Targets are all six cameras at all three keyframes:

* **reconstruction** — the six input views (6 targets)
* **novel view synthesis** — the six views at `t-1` and `t+1` (6 targets, one
  offset frame sampled per evaluation pass)
* **protocol** — the two pooled, which is the single number the Omni-Scene /
  UniSplat nuScenes protocol reports ("target views consisting of the first,
  last, and central frames of each bin")

Images are 224 x 406, matching UniSplat's nuScenes resolution. Resize and crop
are folded into the intrinsics, so projection stays exact.

## Inference is camera-only

`eval/evaluate.py` builds the model with `use_teacher=False` and strips every
`teacher.*` tensor from the checkpoint before loading. The forward pass is
called with `want_teacher=False`, and `pt_feats` / `pt_rings` / `pt_mask` are
never read. LiDAR appears only as ground truth for the depth, range and
occupancy metrics. There is no LiDAR-derived scale fitting at test time — the
UniSplat paper reports such a variant separately and is explicit that it falls
outside a strict camera-only setting.

## Metrics, and where they come from

| group | metric | source |
|---|---|---|
| image | PSNR, SSIM, LPIPS | UniSplat Tab. 2, Omni-Scene |
| depth | Abs Rel, RMSE, delta<1.25 | RMSE is DrivingRecon's D-RMSE |
| LiDAR synthesis | range MAE/RMSE, hit recall/precision, Chamfer | the sensor-synthesis claim |
| occupancy | IoU / precision / recall over 0.4 m voxels | OccSora, ODG convention, derived from point clouds |

Depth metrics are computed against projected LiDAR at the exact projected pixels
(not interpolated), on the input frame.

## What the published numbers mean here

`docs/results.md` lists PixelSplat / MVSplat / Omni-Scene / UniSplat nuScenes
numbers **for context only**. They are not a controlled comparison with this
work:

* they were trained on the full nuScenes trainval split (UniSplat reports
  135,941 training bins; this machine yields 5,234) on 16 H20 GPUs;
* Omni-Scene's exact bin spacing is not reproduced here, and bin spacing changes
  the difficulty of the novel-view term substantially;
* they are not re-run here, so differences include every difference in data
  scale, schedule and protocol, not only method.

The controlled comparison is the **ablation table**, where every row is trained
and evaluated by this codebase, on this data, under this protocol, for the same
number of steps, differing only in the component under test:

| row | what it removes |
|---|---|
| `pixel_gaussians` | scaffold + geometric attention (a DrivingRecon-style pixel-aligned Gaussian predictor) |
| `scaffold_only` | the teacher entirely (a UniSplat-style scaffold trained on measured depth alone) |
| `no_distill` | `L_A` and `L_D` |
| `no_geo_bias` | the geometric bias of Eq. 6 |
| `no_shared_attn` | the MoAI-style shared value streams of Eq. 8 |
| `lgad` (ours) | nothing |

Those rows isolate the contribution. The published table does not.
