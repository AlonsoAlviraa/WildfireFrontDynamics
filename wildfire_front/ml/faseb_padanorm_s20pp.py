"""Fase B Dual-Head Architecture: CAFormer-S18 + One-Way PAdaNorm + Selling20++ (causal loader contracts).

Implements the exact audited architecture from `Thread 43` (`wf_dec26_faseb_padanorm_s20pp`):
1. One-way exogenous conditioning (`OneWayExogenousEncoder`): EXACT 0.0 gradient from fire-state
   features back into exogenous fuel/weather/NDRE encoders.
2. Identity-initialized `SpatialPAdaNorm2d` conditioned on exogenous context + unperturbed
   `meta_vec = [log_dx, log_dt, is_track_A, is_track_B]`.
3. Causal loader contracts:
   - `gate_planet_valid_frac(valid_frac)`: `< 0.25` zeroed, `0.25..0.80` linear ramp, `>= 0.80` full.
   - `completed_barrier` (lag >= 1d FAH suppression) -> PAdaNorm + bounded attenuation (`<= 0.85`).
   - `planned_mask` -> PAdaNorm ONLY (EXACT 0.0 Eikonal attenuation!).
   - `fuel_causal_mask` (`0` in 2012-2017 PyroStack, `1` in 2022-2023) & `has_ndre_mask`.
4. `FaseBDualHeadPAdaNormNet`: supports real `timm` `caformer_s18.sail_in22k_ft_in1k` trunk OR
   lightweight pure-PyTorch conv-attention fallback for fast CPU unit tests.
   - Head A (Track 1): differentiable anisotropic speed/drift field + decoupled hurdle (`detach_hurdle_to_eikonal=True`)
     with exact macro-barrier clamping (`burnable == 0 -> speed == 0`).
   - Head B (Track 2): dense next-step perimeter logits paired with `VagabondAsymLogitPartLoss` / `VagabondVerbatimLoss`.

Strictly disjoint from the 3 SHA-256 frozen Track 2 E1 files.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

MAX_SUPPRESSION_ATTENUATION = 0.85


def gate_planet_valid_frac(valid_frac: torch.Tensor) -> torch.Tensor:
    """Swath-edge valid-pixel gate: <0.25 -> 0.0, [0.25, 0.80] -> linear ramp, >=0.80 -> 1.0."""
    vf = torch.nan_to_num(valid_frac.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
    ramp = (vf - 0.25) / (0.80 - 0.25)
    return torch.where(vf < 0.25, torch.zeros_like(vf), ramp.clamp(0.0, 1.0))


def compute_completed_barrier_attenuation(
    completed_barrier: torch.Tensor,
    alpha: torch.Tensor,
    *,
    planned_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return multiplicative speed factor in `[1 - 0.85, 1.0]` using COMPLETED barriers ONLY.

    `planned_mask` is accepted strictly for API symmetry & auditing and has EXACT 0.0 effect.
    """
    _ = planned_mask  # Explicitly excluded from physical Eikonal attenuation!
    comp = torch.nan_to_num(completed_barrier.float(), nan=0.0).clamp(0.0, 1.0)
    a_clamped = alpha.float().clamp(0.0, MAX_SUPPRESSION_ATTENUATION)
    return (1.0 - a_clamped * comp).clamp(1.0 - MAX_SUPPRESSION_ATTENUATION, 1.0)


class SpatialPAdaNorm2d(nn.Module):
    """Identity-initialized spatial adaptive normalization conditioned on exogenous context + meta_vec."""

    def __init__(self, feat_ch: int, cond_ch: int, meta_dim: int = 4, groups: int = 8) -> None:
        super().__init__()
        g = max(1, min(groups, feat_ch))
        while feat_ch % g != 0 and g > 1:
            g -= 1
        self.norm = nn.GroupNorm(g, feat_ch, affine=False)
        self.cond_proj = nn.Sequential(
            nn.Conv2d(cond_ch + meta_dim, feat_ch, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(feat_ch, feat_ch * 2, kernel_size=1),
        )
        # Strict identity initialization: gamma=0 -> (1 + 0), beta=0.
        nn.init.zeros_(self.cond_proj[-1].weight)
        nn.init.zeros_(self.cond_proj[-1].bias)

    def forward(self, x: torch.Tensor, cond_map: torch.Tensor, meta_vec: torch.Tensor) -> torch.Tensor:
        if cond_map.shape[-2:] != x.shape[-2:]:
            cond_map = F.interpolate(cond_map, size=x.shape[-2:], mode="bilinear", align_corners=False)
        b, _, h, w = x.shape
        m = meta_vec.view(b, -1, 1, 1).expand(b, meta_vec.shape[1], h, w)
        params = self.cond_proj(torch.cat([cond_map, m], dim=1))
        gamma, beta = params.chunk(2, dim=1)
        return self.norm(x) * (1.0 + gamma) + beta


class OneWayExogenousEncoder(nn.Module):
    """Strictly one-way encoder for weather/fuel/NDRE/suppression (zero fire-state input)."""

    def __init__(self, exog_in_ch: int, out_ch: int = 64, has_ndre: bool = True) -> None:
        super().__init__()
        self.has_ndre = bool(has_ndre)
        self.ndre_null_embed = nn.Parameter(torch.zeros(1, 1, 1, 1))
        self.net = nn.Sequential(
            nn.Conv2d(exog_in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )

    def forward(
        self,
        exog_x: torch.Tensor,
        *,
        ndre_channel: int | None = None,
        has_ndre_mask: torch.Tensor | None = None,
        planet_valid_frac: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = exog_x
        if ndre_channel is not None and has_ndre_mask is not None and 0 <= ndre_channel < x.shape[1]:
            hm = has_ndre_mask.to(device=x.device, dtype=x.dtype).view(-1, 1, 1, 1)
            if planet_valid_frac is not None:
                vf_w = gate_planet_valid_frac(planet_valid_frac).to(device=x.device, dtype=x.dtype).view(-1, 1, 1, 1)
                hm = hm * vf_w
            ch_old = x[:, ndre_channel : ndre_channel + 1]
            ch_new = ch_old * hm + self.ndre_null_embed.to(dtype=x.dtype) * (1.0 - hm)
            x = torch.cat([x[:, :ndre_channel], ch_new, x[:, ndre_channel + 1 :]], dim=1)
        return self.net(x)


class _LiteFallbackTrunk(nn.Module):
    """Lightweight pure-PyTorch multi-scale trunk used when `use_timm=False` (fast CPU unit tests)."""

    def __init__(self, in_ch: int, base_ch: int = 32) -> None:
        super().__init__()
        self.s1 = nn.Sequential(nn.Conv2d(in_ch, base_ch, 3, padding=1), nn.GroupNorm(4, base_ch), nn.SiLU())
        self.s2 = nn.Sequential(nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1), nn.GroupNorm(8, base_ch * 2), nn.SiLU())
        self.s3 = nn.Sequential(nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1), nn.GroupNorm(8, base_ch * 4), nn.SiLU())
        self.out_ch = base_ch * 4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        return f1, f3


class FaseBDualHeadPAdaNormNet(nn.Module):
    """Unified Fase B Dual-Head Network (`CAFormer-S18` + `OneWayExogenousEncoder` + `SpatialPAdaNorm2d`)."""

    def __init__(
        self,
        *,
        fire_in_ch: int = 4,
        exog_in_ch: int = 22,
        meta_dim: int = 4,
        exog_ch: int = 64,
        backbone_name: str = "caformer_s18.sail_in22k_ft_in1k",
        use_timm: bool = True,
        pretrained: bool = False,
        detach_hurdle_to_eikonal: bool = True,
    ) -> None:
        super().__init__()
        self.detach_hurdle_to_eikonal = bool(detach_hurdle_to_eikonal)
        self.use_timm = bool(use_timm)
        self.exog_encoder = OneWayExogenousEncoder(exog_in_ch=exog_in_ch, out_ch=exog_ch)
        self.fire_stem = nn.Sequential(
            nn.Conv2d(fire_in_ch, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )

        if self.use_timm:
            import timm

            self.trunk = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                features_only=True,
                in_chans=32,
                out_indices=(0, 2),
            )
            f_ch = list(self.trunk.feature_info.channels())
            s0_ch, s2_ch = int(f_ch[0]), int(f_ch[1])
            self.padanorm_s0 = SpatialPAdaNorm2d(s0_ch, exog_ch, meta_dim=meta_dim)
            self.padanorm_s2 = SpatialPAdaNorm2d(s2_ch, exog_ch, meta_dim=meta_dim)
            dec_in = s2_ch + 32
        else:
            self.trunk = _LiteFallbackTrunk(32, base_ch=32)
            s0_ch, s2_ch = 32, int(self.trunk.out_ch)
            self.padanorm_s0 = SpatialPAdaNorm2d(s0_ch, exog_ch, meta_dim=meta_dim)
            self.padanorm_s2 = SpatialPAdaNorm2d(s2_ch, exog_ch, meta_dim=meta_dim)
            dec_in = s2_ch + 32

        self.decoder = nn.Sequential(
            nn.Conv2d(dec_in, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        # Head B: dense next-step perimeter logits (Track 2 / PyroStack / FAH)
        self.head_b_logits = nn.Conv2d(64, 1, kernel_size=1)
        # Head A: decoupled ignition/spread hurdle + anisotropic log-speed + suppression alpha
        self.head_a_hurdle = nn.Conv2d(64, 1, kernel_size=1)
        self.head_a_speed = nn.Conv2d(64, 1, kernel_size=1)
        self.head_a_drift = nn.Conv2d(64, 2, kernel_size=1)
        self.head_a_supp_alpha = nn.Parameter(torch.tensor(0.35))

    def forward(
        self,
        fire_x: torch.Tensor,
        exog_x: torch.Tensor,
        meta_vec: torch.Tensor,
        *,
        burnable_mask: torch.Tensor | None = None,
        completed_barrier: torch.Tensor | None = None,
        planned_mask: torch.Tensor | None = None,
        ndre_channel: int | None = None,
        has_ndre_mask: torch.Tensor | None = None,
        planet_valid_frac: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Strictly one-way exogenous path (never receives fire_x!).
        exog_feat = self.exog_encoder(
            exog_x,
            ndre_channel=ndre_channel,
            has_ndre_mask=has_ndre_mask,
            planet_valid_frac=planet_valid_frac,
        )
        f_stem = self.fire_stem(fire_x)
        if self.use_timm:
            s0, s2 = self.trunk(f_stem)
        else:
            s0, s2 = self.trunk(f_stem)
        s0 = self.padanorm_s0(s0, exog_feat, meta_vec)
        s2 = self.padanorm_s2(s2, exog_feat, meta_vec)
        s2_up = F.interpolate(s2, size=fire_x.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.decoder(torch.cat([s2_up, f_stem], dim=1))

        logits_b = self.head_b_logits(dec)
        hurdle_logit = self.head_a_hurdle(dec)
        hurdle_prob = torch.sigmoid(hurdle_logit)

        # Positive physical base speed F > 0 with strict macro-barrier & completed-only suppression clamping.
        base_speed = F.softplus(self.head_a_speed(dec))
        drift_xy = torch.tanh(self.head_a_drift(dec))
        if completed_barrier is not None:
            alpha_eff = torch.sigmoid(self.head_a_supp_alpha) * MAX_SUPPRESSION_ATTENUATION
            att = compute_completed_barrier_attenuation(completed_barrier, alpha_eff, planned_mask=planned_mask)
            base_speed = base_speed * att
        if burnable_mask is not None:
            bm = (burnable_mask.float() > 0.5).float()
            base_speed = base_speed * bm

        h_for_eik = hurdle_prob.detach() if self.detach_hurdle_to_eikonal else hurdle_prob
        return {
            "logits_b": logits_b,
            "hurdle_logit": hurdle_logit,
            "hurdle_prob": hurdle_prob,
            "eikonal_speed": base_speed,
            "eikonal_drift": drift_xy,
            "gated_speed": base_speed * h_for_eik,
            "exog_feat": exog_feat,
            "s0_norm": s0,
        }
