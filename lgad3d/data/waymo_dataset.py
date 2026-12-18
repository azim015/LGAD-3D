"""Version 2 — Waymo Open Dataset.

A thin subclass of the nuScenes dataset (Version 1).  The batch contract is
identical, so the model, losses, trainer and evaluator are unchanged; only the
three documented seams differ.

What actually differs about Waymo, and how each is handled:

| difference | handling |
|---|---|
| 5 cameras, **no rear coverage** | nothing structural -- `V` is dynamic -- but a synthesised 360 deg sweep cannot be image-supported behind the vehicle. `rear_gap_deg` is carried in the index and reported. |
| mixed aspect ratios (front 1920x1280, side 1920x886) | `_fit_to_input` resizes by whichever axis binds, so a side camera is not zero-padded into the input. |
| 64-beam LiDAR with **per-frame** inclinations | the table is extracted per sequence and handed to the beam renderer, instead of the fixed HDL-32E table nuScenes needed. |
| points already in the vehicle frame | `sensor2ego` is identity; the Eq. 1 chain is otherwise unchanged. |
| no official split list in the archive | sequences are split by the directory they were extracted from when available, otherwise deterministically by sequence-name hash. |
| 10 Hz frames, no separate sweep tier | neighbouring *frames* serve as sweep-rate targets, so the protocol in T2 still applies. |
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass

import cv2
import numpy as np

from .nuscenes_dataset import DataCfg, NuScenesBins


@dataclass
class WaymoDataCfg(DataCfg):
    index: str = "cache/index_waymo.pkl"
    # Fraction of sequences held out when the archive carries no split labels.
    val_fraction: float = 0.2


class WaymoBins(NuScenesBins):
    """Version 2 — Waymo.  Produces exactly the batch dict Version 1 does."""

    REF_CAM = "FRONT"

    def __init__(self, cfg: WaymoDataCfg):
        # Deliberately bypasses NuScenesBins.__init__, which resolves the
        # nuScenes official scene lists; everything else is shared.
        self.cfg = cfg
        with open(cfg.index, "rb") as f:
            idx = pickle.load(f)
        self.records = idx["records"]
        self.cams = idx["cams"]
        self.beam_inclinations_deg = idx.get("beam_inclinations_deg")
        self.rear_gap_deg = idx.get("rear_gap_deg", 0.0)

        want_val = cfg.split != "train"
        self.items = []
        s = cfg.bin_stride
        for scene, idxs in idx["by_scene"].items():
            if self._is_val(scene, idx) != want_val:
                continue
            for pos in range(s, len(idxs) - s):
                self.items.append((idxs[pos], [idxs[pos - s], idxs[pos + s]]))

        self.nr = cfg.height // cfg.patch
        self.nc = cfg.width // cfg.patch
        self.n_patches = self.nr * self.nc
        # Waymo ships its beam table per sequence; prefer it over anything in
        # the config so the ring ids are never clamped to the 32-beam range.
        import numpy as _np
        self._elev = _np.asarray(
            self.beam_inclinations_deg if self.beam_inclinations_deg
            else (cfg.beam_elev_deg if cfg.beam_elev_deg is not None else []),
            dtype=_np.float32)
        if self._elev.size == 0:
            raise ValueError("Waymo index carries no beam_inclinations_deg")
        self.cfg.n_rings = int(self._elev.size)

    def _is_val(self, scene, idx):
        """Official label when the archive provided one, else a stable hash."""
        labels = idx.get("splits") or {}
        if scene in labels:
            return labels[scene] == "val"
        h = int(hashlib.md5(scene.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return h < self.cfg.val_fraction

    # ------------------------------------------------------------------ seams

    def _read_lidar_file(self, path):
        d = np.load(path)
        return (d["xyz"].astype(np.float32),
                d["intensity"].astype(np.float32),
                d["ring"].astype(np.float32))

    def _fit_to_input(self, img):
        """Resize by whichever axis binds, then centre-crop width / top-crop height.

        Waymo's side cameras are 1920x886 (aspect 2.17) against the front's
        1920x1280 (1.50).  Resizing purely by width leaves a side image only 187
        rows tall for a 224-row input, and Version 1 would zero-pad it -- 17% of
        every side view would be black, and the intrinsics would still claim the
        padded rows were image.  Scaling by the binding axis avoids that; the
        horizontal crop is centred because Waymo's side cameras are mounted
        symmetrically and the principal point sits near the middle.
        """
        cfg = self.cfg
        H0, W0 = img.shape[:2]
        scale = max(cfg.width / W0, cfg.height / H0)
        w1, h1 = int(round(W0 * scale)), int(round(H0 * scale))
        img = cv2.resize(img, (w1, h1), interpolation=cv2.INTER_AREA)
        crop_left = max(0, (w1 - cfg.width) // 2)
        crop_top = max(0, h1 - cfg.height)  # keep the road, drop sky
        img = img[crop_top : crop_top + cfg.height,
                  crop_left : crop_left + cfg.width]
        return img, scale, float(crop_top), float(crop_left)


def build_waymo_dataset(cfg: WaymoDataCfg):
    return WaymoBins(cfg)
