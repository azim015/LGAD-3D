# Version 2 — Waymo Open Dataset

Version 1 (nuScenes) is unchanged. V2 reuses the model, losses, trainer and
evaluator untouched; only the data adapter and the sensor description differ.

## Status

**Built and tested end to end on a synthetic fixture. Not yet run on real Waymo
data, because there is none on this machine.**

`find / -iname "*waymo*" -o -iname "*.tfrecord"` returns nothing, and
`datasets/` holds only nuScenes. Waymo Open requires registering and accepting
its licence under a Google account, which is not something to do on someone
else's behalf, and the full perception split is ~1 TB against 97 GB free. A
subset of ~40–60 sequences would fit.

What *is* verified (`scripts/test_waymo_v2.py`, all passing):

| checked | result |
|---|---|
| dataset emits the V1 batch contract | 5 cameras, 464 patches, associations formed |
| 64-beam ring ids survive | 64 distinct rings, range 0–63 (was clamped to 31) |
| both branches + attention | `[2, 6, 2320, 560]` attention over 5 views |
| all nine loss terms | finite, non-zero where expected |
| backward | 0 non-finite gradients |
| camera-only inference | teacher dropped, renders and scores |
| beam renderer on 64 beams | `(64, 256)` range image, 39% hit |
| pixel→beam metric adapts | 0.0156 = exactly 1/64 chance, untrained |
| **V1 regression** | nuScenes still 6 cams / 32 beams / 45,626 supervised px |

## How to run it once data exists

Extraction runs in an **isolated venv**. Installing TensorFlow beside torch is
how the cuDNN shadowing incident in `docs/findings.md` happened, so the two
never share an environment. Extraction writes plain JPEG + npz + a pickle index;
training then needs neither TensorFlow nor the Waymo toolkit, exactly as the
nuScenes path needs no devkit.

```bash
# 1. extract (isolated venv, CPU only)
.venv-waymo/bin/python -m lgad3d.data.waymo_extract \
    --tfrecords '/path/to/waymo/*.tfrecord' \
    --out /path/to/waymo_extracted --every 1

# 2. train (main venv)
PYTHONPATH=. .venv/bin/python -m torch.distributed.run --nproc_per_node=2 \
    -m lgad3d.train --config configs/v2_waymo.yaml \
    --override data.index=/path/to/waymo_extracted/index_waymo.pkl

# 3. evaluate
PYTHONPATH=. .venv/bin/python -m lgad3d.eval.evaluate \
    --ckpt exp/v2_waymo/last.pth --split val --dataset waymo \
    --index /path/to/waymo_extracted/index_waymo.pkl --target-mode sweep
```

Storage: roughly 2–3 GB per sequence extracted. Budget ~60 sequences for the
97 GB available, or pass `--every 2` to halve it.

## What actually differs, and how each is handled

| difference | handling |
|---|---|
| **Camera convention.** Waymo's camera frame is x-forward, y-left, z-up (the vehicle convention); our projection assumes OpenCV z-forward, x-right, y-down. | Converted once during extraction (`WAYMO_CAM_TO_OPENCV`). Nothing downstream knows. This is the classic Waymo trap and silently mirrors every projection if missed. |
| **5 cameras, no rear coverage.** | Structurally free — `V` is dynamic. But a 360° synthesised sweep *cannot* be image-supported behind the vehicle; the index records `rear_gap_deg ≈ 110°` and it must be reported with any Waymo LiDAR-synthesis number. |
| **Mixed aspect ratios** — front 1920×1280 (1.50), side 1920×886 (2.17). | V1 resizes by width, which would leave a side image 187 rows tall for a 224-row input and zero-pad 17% of every side view while the intrinsics still claimed those rows were image. V2's `_fit_to_input` scales by the binding axis and centre-crops horizontally. |
| **64 beams with per-sequence inclinations**, not a datasheet constant. | Extracted per sequence into the index; the dataset sets `n_rings` from it and the trainer/evaluator pass it to the beam renderer and the ring embedding. nuScenes needed its 32-beam table *measured* (F22); Waymo ships its own. |
| **Points already in the vehicle frame.** | `sensor2ego` is identity; the Eq. 1 chain is otherwise unchanged. |
| **10 Hz frames, no separate sweep tier.** | Neighbouring *frames* serve as sweep-rate targets, so the T2 protocol still applies — and at 10 Hz Waymo matches the published nuScenes bin rate natively. |
| **No official split list in the extract.** | Sequences are labelled from the directory they came from when available (`training/` vs `validation/`), otherwise split deterministically by sequence-name hash. Always by sequence, never by frame. |
| **Intrinsics carry distortion** (k1, k2, p1, p2, k3). | Recorded in the index but not applied; the pinhole term is used, as on nuScenes. A later undistortion pass can consume them. |
| **Rolling shutter.** | Ignored, as on nuScenes (which provides no per-pixel timing at all). |

## Changes made to shared code

All behaviour-preserving for V1, verified by regression check:

* `nuscenes_dataset.py` gained three seams — `REF_CAM`, `_read_lidar_file`,
  `_fit_to_input` — so V2 subclasses rather than duplicates.
* The beam table and ring count became **data-driven** (`DataCfg.n_rings`,
  `DataCfg.beam_elev_deg`, `ModelCfg.beam_elev_deg`, `ModelCfg.n_rings`).
  Defaults reproduce V1 exactly. This fixed a latent bug: ring ids were hard
  clamped to 0–31 and the ring embedding had 32 entries, so Waymo's 64 beams
  collapsed into 32.
* `data/factory.py` selects the version from `dataset: nuscenes | waymo`;
  omitting the key keeps V1, so no existing config changes behaviour.
* `beam_assignment_accuracy` and the GT range image now take the sensor's table.

## Expectations, stated before the fact

Waymo is a *different* benchmark, not a harder or easier one, and published
Waymo numbers are not comparable to our nuScenes numbers (see `C2`). Two
predictions worth recording now so they can be checked later:

1. **Depth should be better than on nuScenes.** 64 beams give roughly twice the
   supervised pixel density, and Waymo's front camera has a narrower field of
   view at higher resolution.
2. **LiDAR synthesis recall should be worse.** With no rear camera, ~110° of
   every sweep has no image evidence at all. Reporting a single 360° recall
   figure would flatter the method; the sector-restricted figure is the honest
   one, and the evaluator should be extended to report both before any Waymo
   LiDAR number is published.

The second point is a known gap: the current evaluator scores the full sweep.
Restricting it to the camera-covered sector is a small change and should be made
before the first real Waymo run.
