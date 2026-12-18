"""nuScenes surround-view dataset for LGAD-3D.

One item is a temporal *bin* of keyframes.  The centre keyframe supplies the six
input images; the bin's first / centre / last keyframes supply the render targets
(reconstruction on the centre, novel-view on the offsets), following the
Omni-Scene / UniSplat nuScenes protocol.

LiDAR is attached to the centre keyframe only, and is consumed exclusively by the
multimodal teacher branch and by the losses — never by the student's input path.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import (
    HDL32E_ELEV_DEG,
    adjust_intrinsics,
    lidar_to_cam,
    load_lidar,
    project,
    zbuffer_depth_map,
)

cv2.setNumThreads(0)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DataCfg:
    index: str = "cache/index_trainval.pkl"
    height: int = 224
    width: int = 406
    patch: int = 14
    max_pts_per_patch: int = 8
    # How far the novel-view targets sit from the input frame.
    #   "keyframe": +/- bin_stride keyframes (2 Hz) -> +/-0.5 s of ego motion
    #   "sweep":    +/- sweep_offset camera sweeps (~12 Hz) -> ~+/-0.1 s
    # The published nuScenes protocol (Omni-Scene / UniSplat) bins at ~10 Hz,
    # i.e. at sweep rate: their reported bin counts (135,941 train / 30,080 val)
    # divide out to 9.7 / 10.0 Hz over 700 / 150 twenty-second scenes.  The
    # keyframe setting is a materially harder task and is kept for reference.
    target_mode: str = "keyframe"
    sweep_offset: int = 1
    bin_stride: int = 1  # keyframes between the centre and each bin end
    n_target_offsets: int = 1  # how many offset frames to render per step
    use_sweeps: bool = True
    max_depth: float = 80.0
    # Sensor beam description.  Defaults are the measured nuScenes HDL-32E
    # table; Waymo supplies 64 inclinations per sequence and overrides both.
    n_rings: int = 32
    boxes_path: str | None = None
    beam_elev_deg: tuple | None = None
    sky_dilate: int = 21      # px; how far from a LiDAR return still counts as "measured"
    sky_min_elev: float = 0.03  # ray must point this far above horizontal
    split: str = "train"


class NuScenesBins(Dataset):
    """Version 1 — nuScenes.

    Three class-level seams (`REF_CAM`, `_read_lidar_file`, `_fit_to_input`) let
    the Waymo variant in `waymo_dataset.py` reuse this logic without altering
    any nuScenes behaviour.
    """

    REF_CAM = "CAM_FRONT"

    def __init__(self, cfg: DataCfg):
        self.cfg = cfg
        with open(cfg.index, "rb") as f:
            idx = pickle.load(f)
        self.records = idx["records"]
        self.cams = idx["cams"]

        from nuscenes.utils.splits import train as TRAIN_SCENES, val as VAL_SCENES

        want = set(TRAIN_SCENES) if cfg.split == "train" else set(VAL_SCENES)
        self.items = []  # (centre record idx, [offset record idxs])
        s = cfg.bin_stride
        for scene, idxs in idx["by_scene"].items():
            if scene not in want:
                continue
            for pos in range(s, len(idxs) - s):
                self.items.append((idxs[pos], [idxs[pos - s], idxs[pos + s]]))

        self.boxes = None
        if cfg.boxes_path:
            import pickle as _p
            self.boxes = _p.load(open(cfg.boxes_path, "rb"))

        self.nr = cfg.height // cfg.patch
        self.nc = cfg.width // cfg.patch
        self.n_patches = self.nr * self.nc
        self._elev = np.asarray(
            cfg.beam_elev_deg if cfg.beam_elev_deg is not None else HDL32E_ELEV_DEG,
            dtype=np.float32)

    def __len__(self) -> int:
        return len(self.items)

    # ---------------------------------------------------------------- images

    def _fit_to_input(self, img):
        """Resize to the input width, then crop sky rows off the top.

        Every nuScenes camera is 1600x900, so a single width-driven resize
        always leaves at least `height` rows.  Waymo mixes aspect ratios and
        overrides this.

        -> (image, scale, crop_top, crop_left)
        """
        cfg = self.cfg
        H0, W0 = img.shape[:2]
        scale = cfg.width / W0
        h1 = int(round(H0 * scale))
        img = cv2.resize(img, (cfg.width, h1), interpolation=cv2.INTER_AREA)
        crop_top = max(0, h1 - cfg.height)
        img = img[crop_top : crop_top + cfg.height]
        if img.shape[0] < cfg.height:
            img = np.pad(img, ((0, cfg.height - img.shape[0]), (0, 0), (0, 0)))
        return img, scale, crop_top, 0.0

    def _load_image(self, path):
        """Pixels only, for paths that share the keyframe's intrinsics."""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        img, _, _, _ = self._fit_to_input(img)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def _load_view(self, cam_rec):
        img = cv2.imread(cam_rec["path"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(cam_rec["path"])
        img, scale, crop_top, crop_left = self._fit_to_input(img)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        K = adjust_intrinsics(cam_rec["K"], scale, crop_top, crop_left)
        return rgb, K

    # --------------------------------------------------------------- lidar

    def _read_lidar_file(self, path):
        """-> (xyz [N,3], intensity [N], ring [N]).  Overridden for Waymo."""
        p = load_lidar(path)
        return p[:, :3], p[:, 3], p[:, 4]

    def _lidar_points(self, rec):
        xyz, inten, ring = self._read_lidar_file(rec["lidar"]["path"])
        t_src = np.zeros(len(xyz), dtype=np.float32)  # 0 = keyframe sweep
        s2e = [rec["lidar"]["sensor2ego"]]
        e2g = [rec["lidar"]["ego2global"]]
        grp = [np.zeros(len(xyz), dtype=np.int64)]
        if self.cfg.use_sweeps:
            for gi, sw in enumerate(rec.get("lidar_sweeps", []), start=1):
                sx, si, sr = self._read_lidar_file(sw["path"])
                xyz = np.concatenate([xyz, sx])
                inten = np.concatenate([inten, si])
                ring = np.concatenate([ring, sr])
                dt = abs(sw["timestamp"] - rec["lidar"]["timestamp"]) * 1e-6
                t_src = np.concatenate([t_src, np.full(len(sx), dt, dtype=np.float32)])
                s2e.append(sw["sensor2ego"])
                e2g.append(sw["ego2global"])
                grp.append(np.full(len(sx), gi, dtype=np.int64))
        return xyz, inten, ring, t_src, np.concatenate(grp), s2e, e2g

    def _correspondences(self, rec, cam_name, K, cam_rec, xyz, inten, ring, t_src, grp, s2e, e2g):
        """Project every sweep group into this camera and build the patch records."""
        cfg = self.cfg
        us, vs, zs, ins, rgs, tcs = [], [], [], [], [], []
        for gi in range(len(s2e)):
            m = grp == gi
            if not m.any():
                continue
            p_cam = lidar_to_cam(
                xyz[m], s2e[gi], e2g[gi], cam_rec["ego2global"], cam_rec["cam2ego"]
            )
            u, v, z, ok = project(p_cam, K, cfg.width, cfg.height, max_depth=cfg.max_depth)
            if not ok.any():
                continue
            us.append(u[ok]); vs.append(v[ok]); zs.append(z[ok])
            ins.append(inten[m][ok]); rgs.append(ring[m][ok]); tcs.append(t_src[m][ok])
        if not us:
            return None
        u = np.concatenate(us); v = np.concatenate(vs); z = np.concatenate(zs)
        it = np.concatenate(ins); rg = np.concatenate(rgs); tc = np.concatenate(tcs)

        depth_map, valid_map, ring_map = zbuffer_depth_map(
            u, v, z, cfg.height, cfg.width,
            extra=np.clip(rg.astype(np.int64), 0, len(self._elev) - 1),
        )

        # Patch assignment (Eq. 3) and the nearest-M selection per patch.
        c = np.clip((u / cfg.patch).astype(np.int64), 0, self.nc - 1)
        r = np.clip((v / cfg.patch).astype(np.int64), 0, self.nr - 1)
        k = r * self.nc + c
        order = np.lexsort((z, k))
        k_s = k[order]
        starts = np.searchsorted(k_s, k_s, side="left")
        rank = np.arange(k_s.size) - starts
        keep = rank < cfg.max_pts_per_patch
        sel, ks, rs = order[keep], k_s[keep], rank[keep]

        M = cfg.max_pts_per_patch
        feats = np.zeros((self.n_patches, M, 6), dtype=np.float32)
        rings = np.zeros((self.n_patches, M), dtype=np.int64)
        mask = np.zeros((self.n_patches, M), dtype=bool)

        du = (u[sel] % cfg.patch) / cfg.patch - 0.5  # intra-patch position
        dv = (v[sel] % cfg.patch) / cfg.patch - 0.5
        n_ring = len(self._elev)
        rgi = np.clip(rg[sel].astype(np.int64), 0, n_ring - 1)
        elev = self._elev[rgi] / 30.0  # beam elevation, normalised
        tconf = np.exp(-tc[sel] / 0.1)  # timing confidence from sweep age

        feats[ks, rs, 0] = du
        feats[ks, rs, 1] = dv
        feats[ks, rs, 2] = z[sel] / cfg.max_depth
        feats[ks, rs, 3] = np.log1p(z[sel])
        feats[ks, rs, 4] = it[sel] / 255.0
        feats[ks, rs, 5] = elev
        rings[ks, rs] = rgi
        mask[ks, rs] = True

        # Per-pixel records for the direct depth loss (Eq. 11).
        return {
            "feats": feats,
            "rings": rings,
            "mask": mask,
            "depth_map": depth_map,
            "valid_map": valid_map,
            "ring_map": ring_map,
            "tconf": tconf,
        }

    def _sky_mask(self, Ks, c2r, valid):
        """Pixels that are almost certainly empty sky.

        A ray qualifies when it points above the horizontal in the reference
        frame *and* no LiDAR return landed within `sky_dilate` px.  The LiDAR
        reaches +10 deg of elevation, so buildings and foliage above the horizon
        do get returns and are excluded; what survives is overwhelmingly sky.
        It is a prior, not a label, and is weighted accordingly in the loss.
        """
        cfg = self.cfg
        H, W = cfg.height, cfg.width
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) + 0.5,
                             np.arange(W, dtype=np.float32) + 0.5, indexing="ij")
        k = max(3, cfg.sky_dilate | 1)
        out = []
        for K, T, v in zip(Ks, c2r, valid):
            x = (xx - K[0, 2]) / K[0, 0]
            y = (yy - K[1, 2]) / K[1, 1]
            d = np.stack([x, y, np.ones_like(x)], -1)
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            up = (d @ T[:3, :3].T)[..., 2] > cfg.sky_min_elev
            near = cv2.dilate(v.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            out.append(up & ~near)
        return np.stack(out)

    # ---------------------------------------------------------------- item

    def __getitem__(self, i):
        cfg = self.cfg
        ci, offs = self.items[i]
        rec = self.records[ci]

        # Reference frame = CAM_FRONT ego frame of the centre keyframe.
        ref_e2g = rec["cams"][self.REF_CAM]["ego2global"]
        ref_w2e = np.linalg.inv(ref_e2g)

        imgs, Ks, c2r, w2c = [], [], [], []
        cam_recs = []
        for cam in self.cams:
            cr = rec["cams"][cam]
            rgb, K = self._load_view(cr)
            imgs.append(rgb)
            Ks.append(K)
            cam_recs.append((cr, K))
            cam2ref = ref_w2e @ cr["ego2global"] @ cr["cam2ego"]
            c2r.append(cam2ref)
            w2c.append(np.linalg.inv(cam2ref))

        xyz, inten, ring, t_src, grp, s2e, e2g = self._lidar_points(rec)
        corr = []
        for cam, (cr, K) in zip(self.cams, cam_recs):
            c = self._correspondences(
                rec, cam, K, cr, xyz, inten, ring, t_src, grp, s2e, e2g
            )
            if c is None:
                M = cfg.max_pts_per_patch
                c = {
                    "feats": np.zeros((self.n_patches, M, 6), np.float32),
                    "rings": np.zeros((self.n_patches, M), np.int64),
                    "mask": np.zeros((self.n_patches, M), bool),
                    "depth_map": np.zeros((cfg.height, cfg.width), np.float32),
                    "valid_map": np.zeros((cfg.height, cfg.width), bool),
                    "ring_map": np.zeros((cfg.height, cfg.width), np.int64),
                }
            corr.append(c)

        # LiDAR in the reference frame, for the beam-synthesis supervision.
        lid_ref = []
        for gi in range(len(s2e)):
            m = grp == gi
            if not m.any():
                continue
            T = ref_w2e @ e2g[gi] @ s2e[gi]
            h = np.concatenate([xyz[m], np.ones((m.sum(), 1), np.float32)], 1)
            lid_ref.append(np.concatenate([(h @ T.T)[:, :3], ring[m, None], inten[m, None]], 1))
        lid_ref = np.concatenate(lid_ref).astype(np.float32)
        # LiDAR sensor origin (keyframe) in the reference frame.
        lid_origin = (ref_w2e @ rec["lidar"]["ego2global"] @ rec["lidar"]["sensor2ego"])[:3, 3]
        lid_T = ref_w2e @ rec["lidar"]["ego2global"] @ rec["lidar"]["sensor2ego"]
        # Deployment-valid virtual sensor pose: the mount calibration alone.
        # `lid_T` above additionally folds in the ego motion between the LiDAR
        # sweep timestamp and the camera exposure, which a camera-only vehicle
        # has no LiDAR timestamp to compute.  The two differ by <50 ms of ego
        # motion; evaluation uses this one so the camera-only claim is exact.
        lid_T_calib = rec["lidar"]["sensor2ego"]

        # ----- render targets
        n_off = min(cfg.n_target_offsets, len(offs))
        chosen = offs[:1] if n_off == 1 else offs[:n_off]
        if cfg.split == "train" and n_off == 1:
            chosen = [offs[int(torch.randint(0, len(offs), (1,)).item())]]
        tgt_img, tgt_w2c, tgt_K, tgt_is_input = [], [], [], []
        for cam, (cr, K) in zip(self.cams, cam_recs):
            tgt_img.append(imgs[self.cams.index(cam)])
            tgt_w2c.append(w2c[self.cams.index(cam)])
            tgt_K.append(K)
            tgt_is_input.append(1)
        if cfg.target_mode == "sweep":
            # Offset views are neighbouring *camera sweeps* of the same
            # keyframe: same intrinsics and cam->ego, different ego pose.
            dirs = ["prev", "next"]
            if cfg.split == "train":
                dirs = [dirs[int(torch.randint(0, 2, (1,)).item())]]
            k = max(1, cfg.sweep_offset) - 1
            for direction in dirs[: max(1, n_off)]:
                for cam, (cr, K) in zip(self.cams, cam_recs):
                    sw = cr.get("sweeps", {}).get(direction, [])
                    if len(sw) <= k:
                        continue
                    e = sw[k]
                    rgb = self._load_image(e["path"])
                    cam2ref = ref_w2e @ e["ego2global"] @ cr["cam2ego"]
                    tgt_img.append(rgb)
                    tgt_w2c.append(np.linalg.inv(cam2ref))
                    tgt_K.append(K)
                    tgt_is_input.append(0)
        else:
            for oi in chosen:
                orec = self.records[oi]
                for cam in self.cams:
                    cr = orec["cams"][cam]
                    rgb, K = self._load_view(cr)
                    cam2ref = ref_w2e @ cr["ego2global"] @ cr["cam2ego"]
                    tgt_img.append(rgb)
                    tgt_w2c.append(np.linalg.inv(cam2ref))
                    tgt_K.append(K)
                    tgt_is_input.append(0)
        # A scene edge can leave a bin short of offset views; pad by repeating
        # the input views so the batch shape stays fixed.
        want = len(self.cams) * (1 + max(1, n_off))
        while len(tgt_img) < want:
            tgt_img.append(imgs[0]); tgt_w2c.append(w2c[0])
            tgt_K.append(Ks[0]); tgt_is_input.append(1)

        sky = self._sky_mask(Ks, c2r, [c["valid_map"] for c in corr])

        def st(a, dt=torch.float32):
            return torch.from_numpy(np.ascontiguousarray(np.stack(a))).to(dt)

        img = st(imgs).permute(0, 3, 1, 2)  # [V,3,H,W] in [0,1]
        out = {
            "image": img,
            "image_norm": (img - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
            / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
            "K": st(Ks),
            "cam2ref": st(c2r),
            "ref2cam": st(w2c),
            "pt_feats": st([c["feats"] for c in corr]),
            "pt_rings": st([c["rings"] for c in corr], torch.long),
            "pt_mask": st([c["mask"] for c in corr], torch.bool),
            "sparse_depth": st([c["depth_map"] for c in corr]).unsqueeze(1),
            "sparse_valid": st([c["valid_map"] for c in corr], torch.bool).unsqueeze(1),
            "sparse_ring": st([c["ring_map"] for c in corr], torch.long).unsqueeze(1),
            "sky_mask": torch.from_numpy(sky).unsqueeze(1),
            "tgt_image": st(tgt_img).permute(0, 3, 1, 2),
            "tgt_ref2cam": st(tgt_w2c),
            "tgt_K": st(tgt_K),
            "tgt_is_input": torch.tensor(tgt_is_input, dtype=torch.float32),
            "lidar_ref": torch.from_numpy(lid_ref),
            "lidar_origin": torch.from_numpy(lid_origin.astype(np.float32)),
            "lidar_T": torch.from_numpy(lid_T.astype(np.float32)),
            "lidar_T_calib": torch.from_numpy(lid_T_calib.astype(np.float32)),
            **self._object_maps(rec, ref_w2e, Ks, c2r),
            "token": rec["token"],
            "scene": rec["scene"],
        }
        return out


def _object_maps_impl(self, rec, ref_w2e, Ks, c2r):
    """Per-pixel ray-box entry/exit depth and instance id, one map per camera.

    The 3D box is a bounding box, so its image footprint contains background:
    only ~63% of measured returns inside a projected hull actually lie within
    the box's depth interval.  We therefore emit the interval and let the loss
    decide which pixels to trust, rather than pretending the hull is a mask.
    """
    import numpy as _np
    from .boxes import boxes_to_ref, ray_box_interval
    cfg = self.cfg
    V, H, W = len(self.cams), cfg.height, cfg.width
    dmin = _np.zeros((V, H, W), _np.float32)
    dmax = _np.zeros((V, H, W), _np.float32)
    iid = _np.full((V, H, W), -1, _np.int32)
    b = None if self.boxes is None else self.boxes.get(rec["token"])
    if b is not None and len(b["name"]):
        c, R, h = boxes_to_ref(b, ref_w2e)
        for v in range(V):
            r2c = _np.linalg.inv(c2r[v])
            dmin[v], dmax[v], iid[v] = ray_box_interval(
                c, R, h, Ks[v], r2c, H, W, cfg.max_depth)
    return {"obj_dmin": torch.from_numpy(dmin),
            "obj_dmax": torch.from_numpy(dmax),
            "obj_id": torch.from_numpy(iid)}


NuScenesBins._object_maps = _object_maps_impl


def collate(batch):
    """Stack everything except the ragged LiDAR cloud, which stays a list."""
    out = {}
    for k in batch[0]:
        if k in ("lidar_ref",):
            out[k] = [b[k] for b in batch]
        elif isinstance(batch[0][k], torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch])
        else:
            out[k] = [b[k] for b in batch]
    return out
