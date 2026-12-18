"""LGAD-3D: the assembled model.

Training graph
    images --+--> student branch --> depth/conf/appearance --> scaffold --> Gaussians
             |                            ^
    LiDAR  --+--> teacher branch ---------|  attention alignment + dense guidance

Inference graph (strictly camera-only)
    images -----> student branch --> depth/conf/appearance --> scaffold --> Gaussians
                                                                 |
                                                   +-------------+-------------+
                                                   v                           v
                                             novel-view RGB              synthesised LiDAR
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..render.beam_render import beam_directions, render_beams
from ..render.rasterizer import rasterize
from .branches import StudentBranch, TeacherBranch, ViTBackbone, unproject_dense
from .envmap import EnvMapHead, background_for_view
from .gaussian_head import PointGaussianHead, VoxelGaussianHead
from .scaffold import ScaffoldFusion, voxelize


@dataclass
class ModelCfg:
    backbone: str = "vit_small_patch14_dinov2.lvd142m"
    layers: tuple = (2, 5, 8, 11)
    heads: int = 6
    n_attn_layers: int = 4
    key_stride: int = 2
    eta: float = 1.0
    sigma: float = 8.0
    dmin: float = 1.0
    dmax: float = 80.0
    app_dim: int = 64

    # scaffold
    bounds: tuple = (-54.0, -54.0, -5.0, 54.0, 54.0, 11.0)
    voxel_size: tuple = (0.4, 0.4, 0.4)
    scaffold_dim: int = 96
    scaffold_rounds: int = 2
    max_voxels: int = 90_000
    voxel_g: int = 4

    # gaussians
    point_stride: int = 2  # subsample the depth map for point-anchored Gaussians
    n_per_point: int = 1
    scale_min_mult: float = 0.3   # as a multiple of the anchor footprint
    scale_max_mult: float = 3.0
    abs_min_scale: float = 0.01   # metres
    abs_max_scale: float = 1.5
    offset_mult: float = 2.0
    opacity_bias: float = 1.5
    conf_keep: float = 0.1
    min_opacity: float = 0.02
    n_attr: int = 16   # 14 for checkpoints predating the intensity/lidar_alpha fix
    # Beam elevations (degrees) of the sensor being synthesised.  None keeps the
    # measured nuScenes HDL-32E table; Waymo supplies its own 64-beam
    # inclinations per sequence, so V2 passes them in from the dataset index.
    beam_elev_deg: tuple | None = None
    n_rings: int = 32   # LiDAR beam count; 64 for Waymo

    use_envmap: bool = True
    env_h: int = 32
    env_w: int = 128
    sky_depth_frac: float = 0.97
    use_geo_bias: bool = True
    share_value_attention: bool = True
    encoder_distill: bool = False
    grad_checkpoint: bool = False
    use_teacher: bool = True
    use_voxel_branch: bool = True
    use_objects: bool = False
    voxel_rgb_base: bool = True
    nyquist_mult: float = 0.0
    obj_emb: int = 8
    use_point_branch: bool = True


class LGAD3D(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.student = StudentBranch(
            ViTBackbone(cfg.backbone, cfg.layers, grad_checkpoint=cfg.grad_checkpoint),
            cfg.heads, cfg.n_attn_layers, cfg.eta, cfg.sigma, cfg.key_stride,
            cfg.dmin, cfg.dmax, cfg.app_dim,
            use_geo_bias=cfg.use_geo_bias,
            share_value_attention=cfg.share_value_attention,
            encoder_distill=cfg.encoder_distill,
            use_objects=cfg.use_objects, obj_emb=cfg.obj_emb,
        )
        self.teacher = (
            TeacherBranch(
                ViTBackbone(cfg.backbone, cfg.layers, grad_checkpoint=cfg.grad_checkpoint),
                cfg.heads, cfg.n_attn_layers, cfg.eta, cfg.sigma, cfg.key_stride,
                cfg.dmin, cfg.dmax, use_geo_bias=cfg.use_geo_bias,
                n_rings=cfg.n_rings,
            )
            if cfg.use_teacher
            else None
        )

        pin = cfg.app_dim + 3 + 1 + 1  # appearance, rgb, depth, confidence
        self.point_head = PointGaussianHead(pin, cfg.n_per_point, n_attr=cfg.n_attr)
        self.to_scaffold = nn.Sequential(
            nn.Linear(pin, cfg.scaffold_dim), nn.GELU(),
            nn.Linear(cfg.scaffold_dim, cfg.scaffold_dim),
        )
        self.fusion = ScaffoldFusion(cfg.scaffold_dim, cfg.scaffold_rounds)
        self.envmap = (
            EnvMapHead(self.student.backbone.dim, cfg.env_h, cfg.env_w)
            if cfg.use_envmap else None
        )
        self.voxel_head = VoxelGaussianHead(cfg.scaffold_dim, cfg.voxel_g, n_attr=cfg.n_attr)
        self.gcfg = {
            "nyquist_mult": cfg.nyquist_mult,
            "scale_min_mult": cfg.scale_min_mult, "scale_max_mult": cfg.scale_max_mult,
            "abs_min_scale": cfg.abs_min_scale, "abs_max_scale": cfg.abs_max_scale,
            "offset_mult": cfg.offset_mult, "opacity_bias": cfg.opacity_bias,
        }

    # ------------------------------------------------------------------ scene

    def build_scene(self, s_out, batch, bi: int, keep_scaffold: bool = False):
        """Lift one sample's student predictions into a Gaussian scene."""
        cfg = self.cfg
        depth = s_out["depth"][bi : bi + 1]  # [1,V,1,H,W]
        conf = s_out["conf"][bi : bi + 1]
        app = s_out["app"][bi : bi + 1]
        rgb = batch["image"][bi : bi + 1]
        K = batch["K"][bi : bi + 1]
        c2r = batch["cam2ref"][bi : bi + 1]

        pts = unproject_dense(depth, K, c2r)[0]  # [V,H,W,3]
        V, H, W = pts.shape[:3]
        feat = torch.cat([app[0], rgb[0], depth[0, :, 0:1] / cfg.dmax, conf[0]], 1)

        st = cfg.point_stride
        f_s = feat[:, :, ::st, ::st]
        p_s = pts[:, ::st, ::st]
        rgb_s = rgb[0][:, :, ::st, ::st]
        c_s = conf[0][:, 0, ::st, ::st]
        d_s = depth[0][:, 0, ::st, ::st]
        # Pixels whose depth has saturated at the far bound are the model saying
        # "no finite surface here" -- sky and haze.  They must not become
        # Gaussians: at 80 m they would show ~5 deg of spurious parallax over a
        # 0.5 s baseline, whereas the background model is correctly at infinity.
        keep = (c_s > cfg.conf_keep) & (d_s < cfg.sky_depth_frac * cfg.dmax)

        # Metric size of one sampled pixel block at the predicted depth, so the
        # splat footprint grows with distance and far surfaces stay covered.
        fx = K[0, :, 0, 0].view(V, 1, 1)
        scale_ref = (d_s / fx * st).clamp(0.01, 3.0)

        parts = []
        if cfg.use_point_branch:
            parts.append(
                self.point_head(f_s, p_s, rgb_s, keep, scale_ref, self.gcfg)
            )

        if cfg.use_voxel_branch:
            flat_f = f_s.permute(0, 2, 3, 1).reshape(-1, f_s.shape[1])
            flat_p = p_s.reshape(-1, 3)
            flat_w = c_s.reshape(-1)
            m = keep.reshape(-1)
            flat_rgb = rgb_s.permute(0, 2, 3, 1).reshape(-1, 3)
            if bool(m.any()):
                # Carry RGB through the scatter so voxel Gaussians inherit the
                # mean colour of the observations that formed them.
                payload = torch.cat([self.to_scaffold(flat_f[m]), flat_rgb[m]], -1)
                vc, vf, cnt, wsum, keys, dims = voxelize(
                    flat_p[m], payload, flat_w[m],
                    cfg.bounds, cfg.voxel_size, cfg.max_voxels,
                )
                if vc.shape[0] > 0:
                    if keep_scaffold:
                        # Voxel centres, observation count and weight, kept so
                        # the scaffold can be visualised and exported rather
                        # than only consumed by the decoder.
                        self._last_scaffold = {
                            "centres": vc.detach(), "count": cnt.detach(),
                            "weight": wsum.detach(), "rgb": vf[:, -3:].detach(),
                        }
                    vrgb = vf[:, -3:]
                    vf = self.fusion(vc, vf[:, :-3], wsum, keys, dims)
                    vsr = torch.full((vc.shape[0],), float(cfg.voxel_size[0]),
                                     device=vc.device)
                    parts.append(self.voxel_head(vf, vc, vrgb, vsr, self.gcfg,
                                                 rgb_base=cfg.voxel_rgb_base))

        g = parts[0]
        for p in parts[1:]:
            g = g.cat(p)
        return g

    # ----------------------------------------------------------------- render

    def render_views(self, g, ref2cam, K, H, W, topk=192, env=None,
                     want_distortion=False):
        rgbs, deps, alphas, dists = [], [], [], []
        for i in range(ref2cam.shape[0]):
            o = rasterize(
                g.means, g.scales, g.quats, g.opacity, g.color,
                ref2cam[i], K[i], H, W, topk=topk,
                min_opacity=self.cfg.min_opacity,
                want_distortion=want_distortion,
            )
            rgb = o.rgb
            if env is not None:
                bg = background_for_view(env, ref2cam[i], K[i], H, W)
                rgb = rgb + (1.0 - o.alpha) * bg
            rgbs.append(rgb)
            deps.append(o.depth)
            alphas.append(o.alpha)
            if want_distortion:
                dists.append(o.distortion)
        out = (torch.stack(rgbs), torch.stack(deps), torch.stack(alphas))
        return out + ((torch.stack(dists),) if want_distortion else (None,))

    def render_lidar(self, g, lidar_T, n_az=1024, topk=96, max_range=80.0,
                     elev_deg=None):
        """Synthesise the LiDAR sweep: cast the real beam pattern through the scene.

        ``elev_deg`` overrides the sensor's beam table for this call; otherwise
        the configured one is used, defaulting to the measured HDL-32E table.
        """
        dev = g.means.device
        elev = elev_deg if elev_deg is not None else self.cfg.beam_elev_deg
        dirs_s, az, el = beam_directions(
            n_az=n_az, elev_deg=list(elev) if elev is not None else None, device=dev)
        R = lidar_T[:3, :3]
        origin = lidar_T[:3, 3]
        out = render_beams(
            g.means, g.scales, g.quats, g.opacity * g.lidar_alpha, origin, dirs_s, rot=R,
            feats=g.intensity[:, None], topk=topk, max_range=max_range,
            min_opacity=self.cfg.min_opacity,
        )
        return out, dirs_s, origin, R

    # ---------------------------------------------------------------- forward

    def forward(self, batch, want_teacher: bool = True, render: bool = True,
                render_lidar: bool = False, topk: int = 192, tgt_sel=None,
                lidar_n_az: int = 1024, lidar_topk: int = 96, elev_deg=None,
                want_distortion: bool = False, keep_scaffold: bool = False):
        """``tgt_sel`` renders only a subset of the target views, which bounds
        rasteriser memory during training without changing the objective in
        expectation (views are resampled every step)."""
        cfg = self.cfg
        img = batch["image_norm"]
        B, V, _, H, W = img.shape
        hp, wp = H // self.student.backbone.patch, W // self.student.backbone.patch

        s = self.student(img, batch["K"], batch["cam2ref"], hp, wp)
        out = {"student": s, "hp": hp, "wp": wp}

        if want_teacher and self.teacher is not None:
            t = self.teacher(
                img, batch["K"], batch["cam2ref"],
                batch["pt_feats"], batch["pt_rings"], batch["pt_mask"], hp, wp,
            )
            out["teacher"] = t

        if not render:
            return out

        envs = self.envmap(s["app_tokens"]) if self.envmap is not None else None
        scenes, rgbs, deps, alps, diss, scaffolds = [], [], [], [], [], []
        for b in range(B):
            g = self.build_scene(s, batch, b, keep_scaffold=keep_scaffold)
            if keep_scaffold and getattr(self, "_last_scaffold", None) is not None:
                scaffolds.append(self._last_scaffold)
                self._last_scaffold = None
            scenes.append(g)
            r2c = batch["tgt_ref2cam"][b]
            kk = batch["tgt_K"][b]
            if tgt_sel is not None:
                r2c, kk = r2c[tgt_sel], kk[tgt_sel]
            r, d, a, di = self.render_views(
                g, r2c, kk, H, W, topk, env=None if envs is None else envs[b],
                want_distortion=want_distortion,
            )
            rgbs.append(r)
            deps.append(d)
            alps.append(a)
            if di is not None:
                diss.append(di)
        out["scenes"] = scenes
        if keep_scaffold:
            out["scaffold"] = scaffolds
        # DDP walks the output structure to find tensors that require grad; it
        # does not look inside custom objects, so expose the Gaussian attributes
        # as a plain list too, otherwise the regularisation path looks "unused".
        out["scene_tensors"] = [
            t for g in scenes
            for t in (g.means, g.scales, g.quats, g.opacity, g.color,
                      g.intensity, g.lidar_alpha)
        ]
        out["render_rgb"] = torch.stack(rgbs)
        out["render_depth"] = torch.stack(deps)
        out["render_alpha"] = torch.stack(alps)
        if envs is not None:
            out["env"] = envs
        if diss:
            out["render_distortion"] = torch.stack(diss)

        if render_lidar:
            beams = [
                self.render_lidar(scenes[b], batch["lidar_T"][b],
                                  n_az=lidar_n_az, topk=lidar_topk,
                                  elev_deg=elev_deg)
                for b in range(B)
            ]
            out["beams"] = beams
            out["beam_tensors"] = [t for bo, *_ in beams
                                   for t in (bo.range_img, bo.alpha)]
        return out
