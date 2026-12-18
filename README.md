# LGAD-3D: Camera-Only 3D Scene Reconstruction with Synthesised LiDAR Sweeps

<p align="center">
  <img src="docs/demo.gif" alt="Clear weather, Singapore: camera input, rendered view, measured LiDAR and synthesised LiDAR" width="100%">
  <br><sub><b>Clear weather, Singapore</b></sub>
</p>

<p align="center">
  <img src="docs/demo_rain.gif" alt="Rain, Boston: camera input, rendered view, measured LiDAR and synthesised LiDAR" width="100%">
  <br><sub><b>Rain, Boston</b></sub>
</p>

<p align="center">
  <sub>
  In each clip &mdash; top row: the real front-camera image and the same view
  rendered from the predicted Gaussian scene. Bottom row: the measured LiDAR
  sweep and the sweep synthesised by the model, both projected into that
  camera. <b>No LiDAR is used at inference</b>; the bottom-right panel comes
  from the six camera images alone.
  </sub>
</p>

---

## What this is

A feed-forward framework that reconstructs a 3D scene from surround-view
cameras on nuScenes. LiDAR supervises training and is absent at deployment,
and the deployed model reproduces the sensor rather than merely forgetting it:
from six images it emits a rendered view, dense metric depth, a synthesised
HDL-32E sweep with range and intensity, and an explicit pixel-to-beam
correspondence.

Two branches share an architecture but not weights. A **teacher** reads images
and registered LiDAR returns. A **student** reads images only and is distilled
from the teacher at two levels, the image encoder and the attention map. Only
the student ships: of 67.3M trained parameters, 37.5M deploy.

## Method

| Stage | Where |
|---|---|
| Sensor alignment, point&ndash;pixel&ndash;patch&ndash;beam association | `lgad3d/data/` |
| Teacher and student branches, geometric attention | `lgad3d/models/branches.py` |
| Object-aware depth refinement | `lgad3d/models/object_head.py` |
| Sparse voxel scaffold | `lgad3d/models/scaffold.py` |
| Gaussian decoder | `lgad3d/models/gaussian_head.py` |
| Tile-based differentiable rasteriser | `lgad3d/render/rasterizer.py` |
| LiDAR beam renderer | `lgad3d/render/beam_render.py` |
| Objectives | `lgad3d/losses/objectives.py` |

`docs/method.md` describes the implementation; `docs/protocol.md` the
evaluation protocol; `docs/findings.md` records defects that cost real quality
and would be easy to repeat.

The rasteriser and the beam renderer are written in plain PyTorch, because the
machine this was built on has no CUDA toolkit and no compiled splatting kernel
could be built. Both are validated against analytically known scenes.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt     # torch 2.10.0+cu128 / torchvision 0.25.0+cu128
```

nuScenes is not included. Point the data config at a local copy and build the
index cache first; see `docs/protocol.md`.

## Running

```bash
# train
PYTHONPATH=. python -m torch.distributed.run --nproc_per_node=2 \
    -m lgad3d.train --config configs/lgad_final.yaml

# evaluate, camera-only
PYTHONPATH=. python -m lgad3d.eval.evaluate \
    --ckpt exp/<run>/last.pth --split val --target-mode sweep

# export frame sequences and encode the demo video
PYTHONPATH=. python scripts/export_video_frames.py --frames 304 --out exports/video
python scripts/make_videos.py --dir exports/video --label --quad
```

Camera-only inference is enforced rather than assumed: the evaluator builds the
model with `use_teacher=False` and strips every `teacher.*` tensor from the
checkpoint before loading.

## Not in this repository

Checkpoints, the dataset, index caches, rendered frames and experiment outputs
are excluded by `.gitignore`. Some scripts still carry absolute dataset paths
from the machine they were written on.

## License

See `LICENSE`.
