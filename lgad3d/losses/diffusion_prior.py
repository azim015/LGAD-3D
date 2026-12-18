"""A diffusion model as a second, appearance-side teacher.

The LiDAR teacher supervises geometry where returns exist, which is about 14%
of pixels.  It says nothing about what the other 86% should look like, and that
is where the rendered novel views are weakest.  Following Lyra's principle ---
distil the implicit knowledge of a generative model into an explicit 3DGS
decoder, and drop the generative model at inference --- we add a frozen
diffusion model that supervises appearance during training only.

Two losses are provided.  ``feature_loss`` matches U-Net features between the
render and the real target; it is deterministic, needs one forward pass and is
the low-risk option.  ``sds_loss`` is score distillation, which imposes a
plausible-image prior without a target and is therefore the only one usable
where no ground truth exists.

Nothing here runs at inference.  The deployed model is unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

MODEL_ID = "stabilityai/sd-turbo"
NULL_EMB = "cache/null_prompt_sdturbo.pt"


class DiffusionPrior(nn.Module):
    """Frozen VAE + U-Net used as an appearance critic."""

    def __init__(self, device="cuda", dtype=torch.float16,
                 model_id: str = MODEL_ID, null_emb: str = NULL_EMB):
        super().__init__()
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        self.vae = AutoencoderKL.from_pretrained(
            model_id, subfolder="vae", torch_dtype=dtype).to(device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(
            model_id, subfolder="unet", torch_dtype=dtype).to(device).eval()
        self.sched = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("null", torch.load(null_emb).to(device, dtype))
        self.scale = self.vae.config.scaling_factor
        self.dtype = dtype
        self.ac = self.sched.alphas_cumprod.to(device)

    # ------------------------------------------------------------------ utils
    def encode(self, img):
        """[B,3,H,W] in [0,1] -> latents. Gradients flow back to the render."""
        x = (img.clamp(0, 1) * 2 - 1).to(self.dtype)
        # the VAE wants sides divisible by 8
        h, w = x.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        return self.vae.encode(x).latent_dist.mean * self.scale

    def _unet_feats(self, z, t, emb):
        """Down-block activations of the U-Net, used as a perceptual space."""
        feats = []
        hooks = []
        for blk in self.unet.down_blocks:
            hooks.append(blk.register_forward_hook(
                lambda m, i, o, F_=feats: F_.append(o[0] if isinstance(o, tuple) else o)))
        try:
            self.unet(z, t, encoder_hidden_states=emb)
        finally:
            for h in hooks:
                h.remove()
        return feats

    # ------------------------------------------------------------------ losses
    def feature_loss(self, render, target, t: int = 1):
        """Match U-Net features between a render and its real target view.

        Deterministic: the same low timestep is used for both, so this is a
        perceptual distance in the diffusion model's feature space rather than
        a sampling procedure.
        """
        B = render.shape[0]
        emb = self.null.expand(B, -1, -1)
        zr = self.encode(render)
        with torch.no_grad():
            zt = self.encode(target)
        tt = torch.full((B,), t, device=render.device, dtype=torch.long)
        fr = self._unet_feats(zr, tt, emb)
        with torch.no_grad():
            ft = self._unet_feats(zt, tt, emb)
        loss = 0.0
        for a, b in zip(fr, ft):
            a = a.float()
            b = b.float()
            loss = loss + (1 - F.cosine_similarity(a, b, dim=1)).mean()
        return loss / max(len(fr), 1)

    def sds_loss(self, render, mask=None, t_range=(0.20, 0.60)):
        """Score distillation: push the render toward the model's image prior.

        No target is required, so this is the only term usable where no ground
        truth exists.  ``mask`` ([B,1,H,W] in [0,1]) restricts the gradient to
        chosen pixels, e.g.\\ the region no LiDAR return constrains.
        """
        B = render.shape[0]
        emb = self.null.expand(B, -1, -1)
        z = self.encode(render)
        lo, hi = (int(a * self.sched.config.num_train_timesteps) for a in t_range)
        t = torch.randint(lo, hi, (B,), device=render.device, dtype=torch.long)
        noise = torch.randn_like(z)
        zt = self.sched.add_noise(z, noise, t)
        with torch.no_grad():
            eps = self.unet(zt, t, encoder_hidden_states=emb).sample
        w = (1 - self.ac[t]).view(B, 1, 1, 1).to(z.dtype)
        grad = w * (eps - noise)
        if mask is not None:
            m = F.interpolate(mask.to(z.dtype), size=z.shape[-2:], mode="area")
            grad = grad * m
        grad = torch.nan_to_num(grad).float()
        # SDS surrogate: d(loss)/d(z) == grad, with the critic detached
        return (z.float() * grad.detach()).sum() / z.numel()
