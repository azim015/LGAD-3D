"""The multimodal teacher branch and the image-only student branch.

Both share the same backbone architecture (separate weights) and the same
patch-to-patch attention operation over the same candidate-key support, which is
what makes their attention maps comparable for the alignment loss.  They differ
only in what informs the attention *anchors*:

* teacher: patch tokens fused with their aligned LiDAR returns
* student: RGB only, through a provisional depth head

The student additionally carries the MoAI-style dual value stream, so the single
attention map it computes is applied to both appearance and geometry.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import GeoBiasAttention, PointToPatchAttention, SharedValueAttention
from .object_head import ObjectDepthRefine, ObjectHead
from .heads import DPTHead, PatchGeoHead, disp_to_depth


class ViTBackbone(nn.Module):
    """DINOv2 ViT returning tokens from several depths."""

    def __init__(self, name: str = "vit_small_patch14_dinov2.lvd142m",
                 layers=(2, 5, 8, 11), pretrained: bool = True,
                 grad_checkpoint: bool = False):
        super().__init__()
        import timm

        self.net = timm.create_model(
            name, pretrained=pretrained, dynamic_img_size=True, num_classes=0
        )
        if grad_checkpoint:
            self.net.set_grad_checkpointing(True)
        self.layers = list(layers)
        self.dim = self.net.embed_dim
        self.patch = self.net.patch_embed.patch_size[0]

    def forward(self, x):
        return list(
            self.net.get_intermediate_layers(
                x, n=self.layers, reshape=False, return_prefix_tokens=False, norm=True
            )
        )


def patch_anchors(depth, K, cam2ref, hp, wp, patch):
    """Unproject patch-centre depths into the shared scene frame.

    depth [B,V,P]; K [B,V,3,3]; cam2ref [B,V,4,4] -> [B,V,P,3]
    """
    B, V, P = depth.shape
    dev = depth.device
    r = torch.arange(hp, device=dev)
    c = torch.arange(wp, device=dev)
    yy, xx = torch.meshgrid(r, c, indexing="ij")
    u = (xx.reshape(-1).float() + 0.5) * patch
    v = (yy.reshape(-1).float() + 0.5) * patch
    fx = K[..., 0, 0].unsqueeze(-1)
    fy = K[..., 1, 1].unsqueeze(-1)
    cx = K[..., 0, 2].unsqueeze(-1)
    cy = K[..., 1, 2].unsqueeze(-1)
    x = (u.view(1, 1, -1) - cx) / fx * depth
    y = (v.view(1, 1, -1) - cy) / fy * depth
    p = torch.stack([x, y, depth], -1)  # [B,V,P,3] camera frame
    R = cam2ref[..., :3, :3].unsqueeze(2)
    t = cam2ref[..., :3, 3].unsqueeze(2)
    return (R @ p.unsqueeze(-1)).squeeze(-1) + t


def unproject_dense(depth, K, cam2ref):
    """depth [B,V,1,H,W] -> points [B,V,H,W,3] in the scene frame."""
    B, V, _, H, W = depth.shape
    dev = depth.device
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev).float() + 0.5,
        torch.arange(W, device=dev).float() + 0.5,
        indexing="ij",
    )
    d = depth[:, :, 0]
    fx = K[..., 0, 0].view(B, V, 1, 1)
    fy = K[..., 1, 1].view(B, V, 1, 1)
    cx = K[..., 0, 2].view(B, V, 1, 1)
    cy = K[..., 1, 2].view(B, V, 1, 1)
    x = (xx - cx) / fx * d
    y = (yy - cy) / fy * d
    p = torch.stack([x, y, d], -1)  # [B,V,H,W,3]
    R = cam2ref[..., :3, :3].view(B, V, 1, 1, 3, 3)
    t = cam2ref[..., :3, 3].view(B, V, 1, 1, 3)
    return (R @ p.unsqueeze(-1)).squeeze(-1) + t


class _BranchCore(nn.Module):
    """Shared scaffolding: coarse key selection + stack of geometric attention."""

    def __init__(self, dim, heads, n_layers, eta, sigma, key_stride, use_geo_bias=True):
        super().__init__()
        self.key_stride = key_stride
        self.attn = nn.ModuleList(
            [GeoBiasAttention(dim, heads, eta, sigma, use_bias=use_geo_bias)
             for _ in range(n_layers)]
        )
        self.n_layers = n_layers

    def coarse_keys(self, tok, anc, conf, B, V, hp, wp):
        """Pool the patch grid of every view into the shared candidate-key set.

        The support depends only on the image grid, never on LiDAR, so both
        branches attend over an identical key set.
        """
        s = self.key_stride
        D = tok.shape[-1]
        t = tok.view(B, V, hp, wp, D).permute(0, 1, 4, 2, 3).reshape(B * V, D, hp, wp)
        t = F.avg_pool2d(t, s, s)
        hk, wk = t.shape[-2:]
        t = t.reshape(B, V, D, hk * wk).permute(0, 1, 3, 2).reshape(B, V * hk * wk, D)

        a = anc.view(B, V, hp, wp, 3).permute(0, 1, 4, 2, 3).reshape(B * V, 3, hp, wp)
        a = F.avg_pool2d(a, s, s).reshape(B, V, 3, hk * wk).permute(0, 1, 3, 2)
        a = a.reshape(B, V * hk * wk, 3)

        c = conf.view(B, V, 1, hp, wp).reshape(B * V, 1, hp, wp)
        c = F.avg_pool2d(c, s, s).reshape(B, V * hk * wk)
        return t, a, c


class TeacherBranch(_BranchCore):
    """RGB + aligned LiDAR.  Training only; never instantiated at deployment."""

    def __init__(self, backbone: ViTBackbone, heads=6, n_layers=4, eta=1.0, sigma=8.0,
                 key_stride=2, dmin=1.0, dmax=80.0, init_depth=15.0,
                 use_geo_bias=True, n_rings=32):  # teacher
        super().__init__(backbone.dim, heads, n_layers, eta, sigma, key_stride, use_geo_bias)
        self.backbone = backbone
        d = backbone.dim
        self.p2p = PointToPatchAttention(d, n_rings=n_rings)
        self.fuse = nn.Sequential(nn.LayerNorm(2 * d + 1), nn.Linear(2 * d + 1, d), nn.GELU(),
                                  nn.Linear(d, d))
        self.prov = PatchGeoHead(d, init_depth=init_depth)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "v": nn.Linear(d, d),
                "o": nn.Linear(d, d),
                "n": nn.LayerNorm(d),
                "ff": nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(),
                                    nn.Linear(2 * d, d)),
            })
            for _ in range(n_layers)
        ])
        self.heads_n = heads
        self.dense = DPTHead(d, out_ch=2, init_depth=init_depth)
        self.dmin, self.dmax = dmin, dmax

    def forward(self, img_norm, K, cam2ref, pt_feats, pt_rings, pt_mask, hp, wp,
                return_attn=True):
        B, V = img_norm.shape[:2]
        x = img_norm.flatten(0, 1)
        toks = self.backbone(x)
        D = toks[-1].shape[-1]
        f = toks[-1].view(B, V, -1, D)
        P = f.shape[2]

        g, has = self.p2p(f.flatten(1, 2), pt_feats.flatten(1, 2),
                          pt_rings.flatten(1, 2), pt_mask.flatten(1, 2))
        tok = f.flatten(1, 2) + self.fuse(torch.cat([f.flatten(1, 2), g, has], -1))

        d0, c0 = self.prov(tok, self.dmin, self.dmax)
        anc = patch_anchors(d0.view(B, V, P), K, cam2ref, hp, wp, self.backbone.patch)
        anc = anc.view(B, V * P, 3)

        tk, ak, ck = self.coarse_keys(tok, anc, c0, B, V, hp, wp)
        attn_maps = []
        h = tok
        for i, (att, blk) in enumerate(zip(self.attn, self.blocks)):
            A = att(h, tk, anc, ak, c0, ck)
            if return_attn:
                attn_maps.append(A)
            Nk = tk.shape[1]
            v = blk["v"](tk).view(B, Nk, self.heads_n, D // self.heads_n).transpose(1, 2)
            z = (A @ v).transpose(1, 2).reshape(B, -1, D)
            h = h + blk["o"](blk["n"](z))
            h = h + blk["ff"](h)

        dense_tok = [t.view(B, V, P, D).flatten(0, 1) for t in toks]
        dense_tok[-1] = h.view(B, V, P, D).flatten(0, 1)
        out = self.dense(dense_tok, hp, wp, img_norm.shape[-2:])
        depth = disp_to_depth(out[:, 0:1], self.dmin, self.dmax).view(B, V, 1, *img_norm.shape[-2:])
        conf = torch.sigmoid(out[:, 1:2]).view(B, V, 1, *img_norm.shape[-2:])
        return {
            "depth": depth, "conf": conf, "attn": attn_maps,
            "patch_depth": d0.view(B, V, P), "patch_conf": c0.view(B, V, P),
            "anchors": anc, "tokens": h,
            # Encoder output *after* LiDAR fusion but before any attention:
            # the earliest point at which the teacher's features are
            # LiDAR-informed, and the distillation target for Fin3R-style
            # encoder distillation.
            "fused_tokens": tok,
        }


class StudentBranch(_BranchCore):
    """Image-only.  This is the entire deployment-time geometry path."""

    def __init__(self, backbone: ViTBackbone, heads=6, n_layers=4, eta=1.0, sigma=8.0,
                 key_stride=2, dmin=1.0, dmax=80.0, app_dim=64, init_depth=15.0,
                 use_geo_bias=True, share_value_attention=True,
                 encoder_distill=False, use_objects: bool = False, obj_emb: int = 8):
        super().__init__(backbone.dim, heads, n_layers, eta, sigma, key_stride, use_geo_bias)
        self.backbone = backbone
        # Projection head for encoder-level distillation.  Fin3R finds that the
        # decoder handles view matching while the *encoder* carries geometry,
        # and distils into the encoder only; our L_A instead shapes an
        # attention map several layers downstream, which T9 shows is matched
        # without the benefit reaching the depth head.
        self.distill_proj = nn.Linear(backbone.dim, backbone.dim) if encoder_distill else None
        self.share_value_attention = share_value_attention
        if not share_value_attention:
            # Ablation: the appearance stream gets its own attention map instead
            # of reusing the geometry one.
            self.attn_app = nn.ModuleList(
                [GeoBiasAttention(backbone.dim, heads, eta, sigma, use_bias=use_geo_bias)
                 for _ in range(n_layers)]
            )
        d = backbone.dim
        self.to_app = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.to_geo = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.prov = PatchGeoHead(d, init_depth=init_depth)
        self.shared = nn.ModuleList([SharedValueAttention(d, heads) for _ in range(n_layers)])
        self.dense = DPTHead(d, out_ch=2, init_depth=init_depth)
        self.app_head = DPTHead(d, feat=96, out_ch=app_dim)
        self.app_dim = app_dim
        # Object-aware refinement. Off unless asked for, so existing
        # checkpoints load and behave identically.
        self.object_head = ObjectHead(app_dim, emb_dim=obj_emb) if use_objects else None
        self.object_refine = ObjectDepthRefine() if use_objects else None
        self.dmin, self.dmax = dmin, dmax

    def forward(self, img_norm, K, cam2ref, hp, wp, return_attn=True):
        B, V = img_norm.shape[:2]
        toks = self.backbone(img_norm.flatten(0, 1))
        D = toks[-1].shape[-1]
        f = toks[-1].view(B, V, -1, D)
        P = f.shape[2]
        tok = f.flatten(1, 2)

        # Provisional geometry: anchors and confidences come purely from RGB.
        d0, c0 = self.prov(tok, self.dmin, self.dmax)
        anc = patch_anchors(d0.view(B, V, P), K, cam2ref, hp, wp, self.backbone.patch)
        anc = anc.view(B, V * P, 3)

        app = self.to_app(tok)
        geo = self.to_geo(tok)
        attn_maps = []
        for li, (att, blk) in enumerate(zip(self.attn, self.shared)):
            geo_kv, ak, ck = self.coarse_keys(geo, anc, c0, B, V, hp, wp)
            app_kv = self.coarse_keys(app, anc, c0, B, V, hp, wp)[0]
            A = att(geo, geo_kv, anc, ak, c0, ck)
            if return_attn:
                attn_maps.append(A)
            A_app = (
                None if self.share_value_attention
                else self.attn_app[li](app, app_kv, anc, ak, c0, ck)
            )
            # One attention map, two value streams (Eq. 8 / MoAI instillation).
            app, geo = blk(A, app, geo, app_kv, geo_kv, A_app)

        dense_tok = [t.view(B, V, P, D).flatten(0, 1) for t in toks]
        geo_tok = list(dense_tok)
        geo_tok[-1] = geo.view(B, V, P, D).flatten(0, 1)
        out = self.dense(geo_tok, hp, wp, img_norm.shape[-2:])
        depth = disp_to_depth(out[:, 0:1], self.dmin, self.dmax).view(B, V, 1, *img_norm.shape[-2:])
        conf = torch.sigmoid(out[:, 1:2]).view(B, V, 1, *img_norm.shape[-2:])

        app_tok = list(dense_tok)
        app_tok[-1] = app.view(B, V, P, D).flatten(0, 1)
        appf = self.app_head(app_tok, hp, wp, img_norm.shape[-2:])
        appf = appf.view(B, V, self.app_dim, *img_norm.shape[-2:])
        obj_extra = {}
        if self.object_head is not None:
            o_logit, emb = self.object_head(appf.flatten(0, 1))
            dflat = depth.flatten(0, 1)
            cflat = conf.flatten(0, 1)
            dref, dgrp = self.object_refine(dflat, cflat, o_logit, emb)
            obj_extra = {
                "obj_logit": o_logit.view(B, V, 1, *img_norm.shape[-2:]),
                "obj_emb": emb.view(B, V, -1, *img_norm.shape[-2:]),
                "depth_raw": depth,
                "obj_group_depth": dgrp.view(B, V, 1, *img_norm.shape[-2:]),
            }
            depth = dref.view(B, V, 1, *img_norm.shape[-2:])

        return {
            **obj_extra,
            "depth": depth, "conf": conf, "attn": attn_maps, "app": appf,
            "app_tokens": app,
            "enc_tokens": tok,
            "distill_feat": self.distill_proj(tok) if self.distill_proj is not None else None,
            "patch_depth": d0.view(B, V, P), "patch_conf": c0.view(B, V, P),
            "anchors": anc,
        }
