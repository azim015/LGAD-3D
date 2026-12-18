"""The attention machinery of LGAD-3D (Sec. 4.2-4.4 of the method).

Three distinct operations, kept deliberately separate:

* :class:`PointToPatchAttention` (Eq. 4) pools the *variable-length* set of LiDAR
  returns falling inside a patch into one geometric token.  Teacher-only.
* :class:`GeoBiasAttention` (Eq. 5, 6) is the *patch-to-patch* operation over a
  fixed image-grid token set, biased by pairwise 3D distance between provisional
  anchors and weakened by anchor confidence.  Both branches run it with
  identical token identities and an identical candidate-key set, so their
  attention maps are directly comparable.
* :func:`attention_alignment_loss` (Eq. 7) is the confidence-weighted KL that
  distils the teacher's patch relations into the student.

:class:`SharedValueAttention` adapts MoAI's cross-modal attention instillation:
one attention map, computed once from the geometry-aware query/key stream, is
applied to *both* an appearance and a geometry value stream, so geometric
supervision flows into the appearance path and vice versa without mixing
features across modalities.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointToPatchAttention(nn.Module):
    """Eq. 4: ``g_{v,k} = sum_{j in S(v,k)} a_kj W_V l_j``."""

    def __init__(self, dim: int, pt_feat_dim: int = 6, n_rings: int = 32, hidden: int = 128):
        super().__init__()
        self.ring_emb = nn.Embedding(n_rings, 32)
        self.enc = nn.Sequential(
            nn.Linear(pt_feat_dim + 32, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.missing = nn.Parameter(torch.zeros(dim))
        self.scale = dim**-0.5

    def forward(self, patch_tok, pt_feats, pt_rings, pt_mask):
        """patch_tok [B,N,D]; pt_* [B,N,M,...] -> (g [B,N,D], has_pts [B,N,1])."""
        B, N, M, _ = pt_feats.shape
        l = self.enc(torch.cat([pt_feats, self.ring_emb(pt_rings)], -1))  # [B,N,M,D]
        q = self.q(patch_tok).unsqueeze(2)  # [B,N,1,D]
        att = (q * self.k(l)).sum(-1) * self.scale  # [B,N,M]
        # A large finite penalty rather than -inf: an all-masked row would make
        # softmax produce NaNs that poison the backward pass.
        att = att.masked_fill(~pt_mask, -1e4)
        has = pt_mask.any(-1, keepdim=True)
        w = torch.softmax(att, -1) * pt_mask
        g = self.out(torch.einsum("bnm,bnmd->bnd", w, self.v(l)))
        # Empty sets bypass aggregation and get an explicit missing-measurement token.
        g = torch.where(has, g, self.missing.view(1, 1, -1).expand_as(g))
        return g, has.float()


def geometric_bias(
    anchors: torch.Tensor,  # [B,Nq,3]
    anchors_k: torch.Tensor,  # [B,Nk,3]
    conf_q: torch.Tensor,  # [B,Nq]
    conf_k: torch.Tensor,  # [B,Nk]
    eta: float,
    sigma: float,
) -> torch.Tensor:
    """Eq. 6: ``B_ik = -eta * gamma_i * gamma_k * ||x_i - x_k||^2 / (2 sigma^2)``.

    The squared distance is expanded rather than taken via ``cdist``: ``cdist``
    computes a square root whose gradient is infinite at coincident points, and
    coincident anchors are the norm here (every patch starts at the same depth),
    which turns the whole attention gradient into NaN.
    """
    d2 = (
        anchors.square().sum(-1).unsqueeze(-1)
        + anchors_k.square().sum(-1).unsqueeze(-2)
        - 2.0 * anchors @ anchors_k.transpose(-1, -2)
    ).clamp(min=0.0)
    return -eta * conf_q.unsqueeze(-1) * conf_k.unsqueeze(-2) * d2 / (2.0 * sigma * sigma)


class GeoBiasAttention(nn.Module):
    """Eq. 5: ``A = softmax(Q K^T / sqrt(d) + B + V)``.

    ``V`` is a candidate-key mask that depends only on the image grid, never on
    LiDAR availability, so teacher and student attend over the same support.
    """

    def __init__(self, dim: int, heads: int = 6, eta: float = 1.0, sigma: float = 8.0,
                 learn_bias_scale: bool = True, use_bias: bool = True):
        super().__init__()
        self.use_bias = use_bias
        self.h = heads
        self.dh = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.sigma = sigma
        if learn_bias_scale:
            self.log_eta = nn.Parameter(torch.tensor(math.log(eta)))
        else:
            self.register_buffer("log_eta", torch.tensor(math.log(eta)))

    def forward(self, x_q, x_k, anc_q, anc_k, conf_q, conf_k, key_mask=None):
        """-> ``A [B,H,Nq,Nk]`` (softmax-normalised attention weights)."""
        B, Nq, D = x_q.shape
        Nk = x_k.shape[1]
        q = self.q(x_q).view(B, Nq, self.h, self.dh).transpose(1, 2)
        k = self.k(x_k).view(B, Nk, self.h, self.dh).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        if self.use_bias:
            bias = geometric_bias(anc_q, anc_k, conf_q, conf_k, self.log_eta.exp(), self.sigma)
            logits = logits + bias.unsqueeze(1)
        if key_mask is not None:
            logits = logits.masked_fill(~key_mask[:, None, None, :], -1e4)
        return torch.softmax(logits, -1)


class SharedValueAttention(nn.Module):
    """MoAI-style instillation: one attention map, two value streams (Eq. 8).

    ``Z_app = A V_app`` and ``Z_geo = A V_geo`` share ``A`` exactly, so the
    geometry losses shape the same attention the appearance path consumes.
    """

    def __init__(self, dim: int, heads: int = 6, mlp_ratio: float = 2.0):
        super().__init__()
        self.h = heads
        self.dh = dim // heads
        self.v_app = nn.Linear(dim, dim)
        self.v_geo = nn.Linear(dim, dim)
        self.o_app = nn.Linear(dim, dim)
        self.o_geo = nn.Linear(dim, dim)
        self.n_app = nn.LayerNorm(dim)
        self.n_geo = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.ff_app = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
        self.ff_geo = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def _route(self, A, v_src, proj, out, norm, x):
        B, Nk, D = v_src.shape
        v = proj(v_src).view(B, Nk, self.h, self.dh).transpose(1, 2)
        z = (A @ v).transpose(1, 2).reshape(B, -1, D)
        return x + out(norm(z))

    def forward(self, A, app_q, geo_q, app_kv, geo_kv, A_app=None):
        """``A_app`` overrides the shared map for the appearance stream; passing
        it is the ablation that removes the MoAI instillation."""
        app = self._route(A if A_app is None else A_app, app_kv,
                          self.v_app, self.o_app, self.n_app, app_q)
        geo = self._route(A, geo_kv, self.v_geo, self.o_geo, self.n_geo, geo_q)
        app = app + self.ff_app(app)
        geo = geo + self.ff_geo(geo)
        return app, geo


def attention_alignment_loss(
    A_t: torch.Tensor,  # [B,H,Nq,Nk] teacher (will be detached)
    A_s: torch.Tensor,  # [B,H,Nq,Nk] student
    weights: torch.Tensor,  # [B,Nq] detached reliability weights
    n_sample: int = 384,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Eq. 7: confidence-weighted ``KL(sg(A^M) || A^R)``, head-averaged.

    Rows are subsampled to bound memory; rows with no reliable target are
    dropped.  ``weights`` is detached by construction so the student cannot
    dodge supervision by predicting low confidence.
    """
    B, H, Nq, Nk = A_t.shape
    t = A_t.detach().mean(1)  # head-averaged [B,Nq,Nk]
    s = A_s.mean(1)
    w = weights.detach()

    if n_sample < Nq:
        idx = torch.randint(0, Nq, (B, n_sample), device=A_t.device)
        g = idx.unsqueeze(-1).expand(-1, -1, Nk)
        t = torch.gather(t, 1, g)
        s = torch.gather(s, 1, g)
        w = torch.gather(w, 1, idx)

    kl = (t * ((t + eps).log() - (s + eps).clamp(min=eps).log())).sum(-1)  # [B,n]
    return (w * kl).sum() / (w.sum() + 1e-6)
