"""Physics-Gated UTAE-AR for native WildfireSpreadTS (43ch) & multi-dataset pretraining.

Synthesizes the top verified Track 2 mechanisms of 2025-Dec 2026:
1. Modality-grouped stems (WildfireSpreadBench, arXiv:2609.22191): isolates crisp
   active-fire boundary dynamics (ch 39) from 43-channel environmental covariates.
2. Pretrained spatial encoder (ResNet-18 or ConvNeXt-Tiny via timm) + self-contained
   Relative Temporal Positional Encoding LTAE (Lahrichi et al., WACV 2026,
   arXiv:2502.12003) — zero external gitignored file dependency!
3. Pre-decoder ConvGRU + autoregressive rollout refinement (UTAE-AR, Guillen et al.,
   Oct 2026, arXiv:2610.38086).
4. Directional WCAB/SCAB wind/slope attention bias + Fire-Conditioned Dual-Stream Gating
   (arXiv:2609.17763) + Shearlet/DCT/WHT skip residual (arXiv:2606.14071), all gated
   by `control_mode in {"none", "constant", "shuffled"}` (OpenReview Sep 2026).
5. Dual heads (logits + Truncated SDF +-3px) + post-hoc scalar temperature &
   area-ratio-constrained threshold calibration resolving the AP vs F1/IoU paradox.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import timm
import torch
from scipy.optimize import minimize_scalar
from torch import nn
from torch.nn import functional as functional

from wildfire_front.ml.physics_attention import (
    DirectionalAttentionBias,
    FireConditionedDualStreamGate,
    ShearletSpectralResidualBlock,
)
from wildfire_front.ml.physics_controls import (
    ControlMode,
    apply_physics_control,
    sincos_pairs_to_xy_vector,
)
from wildfire_front.ml.wsts_res18_utae import alpha_balanced_focal_loss

WSTS_ACTIVE_FIRE_CHANNEL = 39
WSTS_WIND_SPEED_CH = 6
WSTS_WIND_SINE_CH = 7
WSTS_SLOPE_CH = 12
WSTS_ASPECT_SINE_CH = 13
WSTS_FORECAST_WIND_SPEED_CH = 34
WSTS_FORECAST_WIND_SINE_CH = 35
WSTS_WIND_COSINE_CH = 40
WSTS_ASPECT_COSINE_CH = 41
WSTS_FORECAST_WIND_COSINE_CH = 42


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


@dataclass(frozen=True)
class WSTSUTAEARSpec:
    history_steps: int = 5
    input_channels: int = 43
    backbone_name: str = "resnet18"  # e.g. "resnet18" or "convnext_tiny"
    pretrained: bool = True
    allow_offline_init_fallback: bool = True
    attention_heads: int = 8
    decoder_base_channels: int = 32
    rollout_steps: int = 1
    use_shearlet: bool = True
    use_physics_attention: bool = True
    drop_path_rate: float = 0.15
    bottleneck_dropout: float = 0.10
    input_noise_std: float = 0.03
    control_mode: ControlMode = "none"


class RelativeLTAE2d(nn.Module):
    """Self-contained multi-head Lightweight Temporal Attention with relative PE."""

    def __init__(self, channels: int, *, num_heads: int = 8, max_steps: int = 16) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.max_steps = max_steps

        # Sinusoidal relative PE: index 0 = most recent observed frame (t_0), increasing into past
        pos = torch.arange(max_steps, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, channels, 2, dtype=torch.float32) * (-math.log(1000.0) / channels)
        )
        pe = torch.zeros(max_steps, channels)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("rel_pe", pe, persistent=False)

        self.to_q = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.to_k = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.to_v = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate [B, T, C, H, W] -> fused [B, C, H, W] and attention [B, H_heads, T, H, W]."""
        batch, time, channels, height, width = seq.shape
        if time > self.max_steps:
            raise ValueError(f"Sequence length {time} exceeds max_steps={self.max_steps}")

        # Relative lags [T-1, T-2, ..., 0]
        lags = torch.arange(time - 1, -1, -1, device=seq.device)
        pe_buf = self.rel_pe
        assert isinstance(pe_buf, torch.Tensor)
        pe = pe_buf[lags].to(dtype=seq.dtype, device=seq.device).view(1, time, channels, 1, 1)
        x_pe = seq + pe

        q = self.to_q(x_pe[:, -1]).view(batch, self.num_heads, self.head_dim, height, width)
        k = self.to_k(x_pe.reshape(batch * time, channels, height, width)).view(
            batch, time, self.num_heads, self.head_dim, height, width
        )
        v = self.to_v(x_pe.reshape(batch * time, channels, height, width)).view(
            batch, time, self.num_heads, self.head_dim, height, width
        )

        logits = (k * q.unsqueeze(1)).sum(dim=3) / math.sqrt(float(self.head_dim))  # [B, T, Heads, H, W]
        attn = torch.softmax(logits.float(), dim=1).to(dtype=logits.dtype).permute(0, 2, 1, 3, 4)  # [B, Heads, T, H, W]
        fused = (attn.unsqueeze(3) * v.permute(0, 2, 1, 3, 4, 5)).sum(dim=2).reshape(
            batch, channels, height, width
        )
        return self.out(fused), attn


class _ConvGRUCell(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int) -> None:
        super().__init__()
        self.gates = nn.Conv2d(in_ch + hidden_ch, 2 * hidden_ch, kernel_size=3, padding=1)
        self.cand = nn.Conv2d(in_ch + hidden_ch, hidden_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        z, r = torch.sigmoid(self.gates(torch.cat((x, h), dim=1))).chunk(2, dim=1)
        h_tilde = torch.tanh(self.cand(torch.cat((x, r * h), dim=1)))
        return (1.0 - z) * h + z * h_tilde


class _DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, *, use_shearlet: bool = False) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
        self.shearlet: nn.Module = (
            ShearletSpectralResidualBlock(out_ch) if use_shearlet else nn.Identity()
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.shearlet(self.proj(torch.cat((up, skip), dim=1)))


class PhysicsGatedUTAEAR(nn.Module):
    """Modality-grouped Pretrained UTAE-AR with WCAB/SCAB, Shearlets, and TSDF head."""

    def __init__(self, spec: WSTSUTAEARSpec = WSTSUTAEARSpec()) -> None:
        super().__init__()
        self.spec = spec
        c_fire = spec.decoder_base_channels // 2
        # Crisp active-fire modality stem: ch39, temporal deltas, + upwind/upslope advected masks -> C_fire
        self.fire_stem = nn.Sequential(
            nn.Conv2d(5, c_fire, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(c_fire), c_fire),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_fire, c_fire, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(c_fire), c_fire),
            nn.SiLU(inplace=True),
        )
        self.adv_wind_raw = nn.Parameter(torch.tensor(0.5))
        self.adv_slope_raw = nn.Parameter(torch.tensor(0.2))

        encoder_mod, self.pretrained_loaded = self._build_timm_backbone(
            spec.backbone_name,
            in_chans=spec.input_channels,
            pretrained=spec.pretrained,
            allow_offline_fallback=spec.allow_offline_init_fallback,
            drop_path_rate=spec.drop_path_rate,
        )
        self.encoder = encoder_mod
        enc_channels: list[int] = list(encoder_mod.feature_info.channels())
        if len(enc_channels) < 4:
            raise ValueError(f"Expected >=4 feature stages from {spec.backbone_name}, got {enc_channels}")
        self.stage_indices: tuple[int, ...] = (
            (0, 1, 2, 3, 4) if len(enc_channels) >= 5 else (0, 1, 2, 3)
        )
        reductions = list(encoder_mod.feature_info.reduction())
        self.physics_stage = 1 if (len(reductions) > 1 and int(reductions[0]) < 4) else 0

        excluded_noise = set(range(16, 33)) | {7, 13, 35, 38, 39, 40, 41, 42}
        cont_mask = torch.tensor(
            [ch_i not in excluded_noise for ch_i in range(spec.input_channels)],
            dtype=torch.bool,
        ).view(1, 1, spec.input_channels, 1, 1)
        self.register_buffer("cont_noise_mask", cont_mask, persistent=False)

        stage_chs = [enc_channels[i] for i in self.stage_indices]
        deep_ch = stage_chs[-1]
        d_b = min(deep_ch, 256)
        self.bottleneck_in: nn.Module = (
            nn.Conv2d(deep_ch, d_b, kernel_size=1, bias=False) if deep_ch != d_b else nn.Identity()
        )
        ltae_heads = (
            spec.attention_heads
            if d_b % spec.attention_heads == 0
            else _group_count(d_b, spec.attention_heads)
        )
        self.ltae = RelativeLTAE2d(d_b, num_heads=ltae_heads, max_steps=max(16, spec.history_steps))
        self.convgru = _ConvGRUCell(d_b, d_b)
        self.ar_step = nn.Sequential(
            nn.Conv2d(d_b, d_b, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(d_b), d_b),
            nn.SiLU(inplace=True),
        )
        self.bottleneck_drop = nn.Dropout2d(spec.bottleneck_dropout)

        # Physics directional conditioning aligned to stride-4 (32x32 on 128px tiles, +-3 km)
        phys_ch = stage_chs[self.physics_stage]
        self.dual_gate: FireConditionedDualStreamGate | None
        self.wcab: DirectionalAttentionBias | None
        self.scab: DirectionalAttentionBias | None
        if spec.use_physics_attention:
            self.dual_gate = FireConditionedDualStreamGate(phys_ch)
            n_h = 4 if phys_ch % 4 == 0 else _group_count(phys_ch, 4)
            self.wcab = DirectionalAttentionBias(phys_ch, radius=2, num_heads=n_h)
            self.scab = DirectionalAttentionBias(phys_ch, radius=2, num_heads=n_h)
        else:
            self.dual_gate = None
            self.wcab = None
            self.scab = None

        self.dec4: _DecoderStage | None
        if len(stage_chs) == 5:
            s0, s1, s2, s3, _ = stage_chs
            c_dec4 = max(128, d_b // 2)
            c_dec3 = max(64, c_dec4 // 2)
            c_dec2 = max(48, c_dec3 // 2)
            self.dec4 = _DecoderStage(d_b, s3, c_dec4, use_shearlet=spec.use_shearlet)
            self.dec3 = _DecoderStage(c_dec4, s2, c_dec3, use_shearlet=False)
            self.dec2 = _DecoderStage(c_dec3, s1, c_dec2, use_shearlet=False)
            self.dec1 = _DecoderStage(c_dec2, s0, spec.decoder_base_channels, use_shearlet=False)
        else:
            s0, s1, s2, _ = stage_chs
            c_dec3 = max(64, d_b // 2)
            c_dec2 = max(48, c_dec3 // 2)
            self.dec4 = None
            self.dec3 = _DecoderStage(d_b, s2, c_dec3, use_shearlet=spec.use_shearlet)
            self.dec2 = _DecoderStage(c_dec3, s1, c_dec2, use_shearlet=False)
            self.dec1 = _DecoderStage(c_dec2, s0, spec.decoder_base_channels, use_shearlet=False)
        self.full_refine = nn.Sequential(
            nn.Conv2d(spec.decoder_base_channels + c_fire, spec.decoder_base_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(spec.decoder_base_channels), spec.decoder_base_channels),
            nn.SiLU(inplace=True),
        )
        self.logit_head = nn.Conv2d(spec.decoder_base_channels, 1, kernel_size=1)
        self.tsdf_head = nn.Conv2d(spec.decoder_base_channels, 1, kernel_size=1)

    @staticmethod
    def _build_timm_backbone(
        name: str,
        *,
        in_chans: int,
        pretrained: bool,
        allow_offline_fallback: bool,
        drop_path_rate: float = 0.0,
    ) -> tuple[Any, bool]:
        def _create(is_pre: bool) -> Any:
            try:
                return timm.create_model(
                    name,
                    pretrained=is_pre,
                    features_only=True,
                    in_chans=in_chans,
                    drop_path_rate=drop_path_rate,
                )
            except TypeError:
                return timm.create_model(
                    name,
                    pretrained=is_pre,
                    features_only=True,
                    in_chans=in_chans,
                )

        try:
            return _create(pretrained), pretrained
        except Exception as exc:
            if pretrained and allow_offline_fallback:
                logging.getLogger(__name__).warning(
                    "Pretrained timm backbone %s load failed (%s); falling back to random init",
                    name,
                    exc,
                )
                return _create(False), False
            raise

    @staticmethod
    def _temporal_pool_skip(feat_seq: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        """Apply spatially resized LTAE temporal attention [B, Heads, T, Hb, Wb] onto [B, T, C, Hs, Ws]."""
        batch, time, channels, h_s, w_s = feat_seq.shape
        attn_mean = attn.mean(dim=1)  # [B, T, Hb, Wb]
        attn_up = functional.interpolate(
            attn_mean.float(), size=(h_s, w_s), mode="bilinear", align_corners=False
        )
        weights = torch.softmax(torch.log(attn_up.clamp_min(1e-6)), dim=1).to(dtype=feat_seq.dtype).unsqueeze(2)
        return (weights * feat_seq).sum(dim=1)

    @staticmethod
    def _advect_fire(fire_mask: torch.Tensor, disp_px: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable upwind/downslope semi-Lagrangian advection at 1x and 2x pixel displacement."""
        batch, _, height, width = fire_mask.shape
        with torch.amp.autocast(fire_mask.device.type, enabled=False):
            fm_f = fire_mask.float()
            disp_f = disp_px.float()
            xs = torch.linspace(
                -1.0 + 1.0 / float(width),
                1.0 - 1.0 / float(width),
                width,
                device=fire_mask.device,
                dtype=torch.float32,
            )
            ys = torch.linspace(
                -1.0 + 1.0 / float(height),
                1.0 - 1.0 / float(height),
                height,
                device=fire_mask.device,
                dtype=torch.float32,
            )
            base_y, base_x = torch.meshgrid(ys, xs, indexing="ij")
            sx = disp_f[:, 0] * (2.0 / float(width))
            sy = disp_f[:, 1] * (2.0 / float(height))
            base_xb = base_x.unsqueeze(0).expand(batch, -1, -1)
            base_yb = base_y.unsqueeze(0).expand(batch, -1, -1)
            grid1 = torch.stack((base_xb - sx, base_yb - sy), dim=-1)
            grid2 = torch.stack((base_xb - 2.0 * sx, base_yb - 2.0 * sy), dim=-1)
            adv1 = functional.grid_sample(fm_f, grid1, mode="bilinear", padding_mode="zeros", align_corners=False)
            adv2 = functional.grid_sample(fm_f, grid2, mode="bilinear", padding_mode="zeros", align_corners=False)
        return adv1.to(dtype=fire_mask.dtype), adv2.to(dtype=fire_mask.dtype)

    def _encode_single(
        self,
        observations: torch.Tensor,
        *,
        control_seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        batch, steps, channels, height, width = observations.shape
        if self.spec.control_mode != "none":
            dir_chs = [c for c in (7, 40, 13, 41, 35, 42) if c < channels]
            if dir_chs:
                obs_in = observations.clone()
                dir_block = obs_in[:, :, dir_chs].reshape(
                    batch, steps * len(dir_chs), height, width
                )
                ctrl_block = apply_physics_control(
                    dir_block, self.spec.control_mode, seed=control_seed + 7
                ).reshape(batch, steps, len(dir_chs), height, width)
                obs_in[:, :, dir_chs] = ctrl_block
            else:
                obs_in = observations
        else:
            obs_in = observations

        if self.training and self.spec.input_noise_std > 0.0:
            cont_mask = self.cont_noise_mask
            assert isinstance(cont_mask, torch.Tensor)
            noise = torch.randn_like(obs_in) * self.spec.input_noise_std
            obs_in = torch.where(cont_mask, obs_in + noise, obs_in)

        last_frame = obs_in[:, -1]
        fire_cur = last_frame[:, WSTS_ACTIVE_FIRE_CHANNEL : WSTS_ACTIVE_FIRE_CHANNEL + 1]
        fire_prev = (
            obs_in[:, -2, WSTS_ACTIVE_FIRE_CHANNEL : WSTS_ACTIVE_FIRE_CHANNEL + 1]
            if steps >= 2
            else fire_cur
        )
        fire_old = obs_in[:, 0, WSTS_ACTIVE_FIRE_CHANNEL : WSTS_ACTIVE_FIRE_CHANNEL + 1]

        w_obs = -sincos_pairs_to_xy_vector(last_frame, WSTS_WIND_SINE_CH, WSTS_WIND_COSINE_CH)
        w_fc = -sincos_pairs_to_xy_vector(
            last_frame, WSTS_FORECAST_WIND_SINE_CH, WSTS_FORECAST_WIND_COSINE_CH
        )
        slope_up = -sincos_pairs_to_xy_vector(last_frame, WSTS_ASPECT_SINE_CH, WSTS_ASPECT_COSINE_CH)
        w_sp_obs = torch.sigmoid(last_frame[:, WSTS_WIND_SPEED_CH : WSTS_WIND_SPEED_CH + 1])
        w_sp_fc = torch.sigmoid(last_frame[:, WSTS_FORECAST_WIND_SPEED_CH : WSTS_FORECAST_WIND_SPEED_CH + 1])
        s_mag = torch.sigmoid(last_frame[:, WSTS_SLOPE_CH : WSTS_SLOPE_CH + 1])

        wind_vec = apply_physics_control(
            0.5 * (w_obs * w_sp_obs + w_fc * w_sp_fc), self.spec.control_mode, seed=control_seed
        )
        slope_vec = apply_physics_control(slope_up * s_mag, self.spec.control_mode, seed=control_seed + 19)

        if self.spec.use_physics_attention:
            disp_px = 4.0 * torch.tanh(
                functional.softplus(self.adv_wind_raw) * wind_vec
                + functional.softplus(self.adv_slope_raw) * slope_vec
            )
            adv1, adv2 = self._advect_fire(fire_cur, disp_px)
        else:
            adv1 = torch.zeros_like(fire_cur)
            adv2 = adv1

        fire_feats = self.fire_stem(
            torch.cat((fire_cur, fire_cur - fire_prev, fire_cur - fire_old, adv1, adv2), dim=1)
        )

        flat = obs_in.reshape(batch * steps, channels, height, width)
        raw_feats = self.encoder(flat)
        feats = [raw_feats[idx].reshape(batch, steps, *raw_feats[idx].shape[1:]) for idx in self.stage_indices]

        deep_seq = feats[-1]
        b_seq = self.bottleneck_in(deep_seq.reshape(batch * steps, *deep_seq.shape[2:])).reshape(
            batch, steps, -1, *deep_seq.shape[3:]
        )
        fused_b, attn = self.ltae(b_seq)
        h_state = torch.zeros_like(fused_b)
        for t in range(steps):
            h_state = self.convgru(b_seq[:, t], h_state)
        bottleneck = self.bottleneck_drop(fused_b + self.ar_step(h_state))

        skips = [self._temporal_pool_skip(feats[i], attn) for i in range(len(feats) - 1)]

        phys_feat = skips[self.physics_stage]
        if self.spec.use_physics_attention and self.dual_gate is not None:
            assert self.wcab is not None and self.scab is not None
            hp, wp = phys_feat.shape[-2:]
            wind_ds = functional.interpolate(wind_vec, size=(hp, wp), mode="bilinear", align_corners=False)
            slope_ds = functional.interpolate(slope_vec, size=(hp, wp), mode="bilinear", align_corners=False)
            fire_ds = functional.adaptive_max_pool2d(fire_cur, (hp, wp))

            phys_feat = self.dual_gate(phys_feat, fire_ds)
            phys_feat = self.wcab(phys_feat, wind_ds)
            phys_feat = self.scab(phys_feat, slope_ds)
        skips[self.physics_stage] = phys_feat

        d = self.dec4(bottleneck, skips[3]) if self.dec4 is not None else bottleneck
        d3 = self.dec3(d, skips[2])
        d2 = self.dec2(d3, skips[1])
        d1 = self.dec1(d2, skips[0])
        up_full = functional.interpolate(d1, size=(height, width), mode="bilinear", align_corners=False)
        full_feat = self.full_refine(torch.cat((up_full, fire_feats), dim=1))
        logits = self.logit_head(full_feat)
        tsdf = 3.0 * torch.tanh(self.tsdf_head(full_feat))
        return logits, tsdf, [bottleneck, d1]

    def forward(
        self,
        observations: torch.Tensor,
        *,
        rollout_steps: int | None = None,
        control_seed: int = 1337,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Forward pass on [B, T, 43, H, W]; returns [B, 1, H, W] logits (or dict if return_aux=True)."""
        if observations.ndim != 5 or observations.shape[2] != self.spec.input_channels:
            raise ValueError(
                f"Expected [B, T, {self.spec.input_channels}, H, W], got {tuple(observations.shape)}"
            )
        steps_out = self.spec.rollout_steps if rollout_steps is None else int(rollout_steps)
        logits, tsdf, _ = self._encode_single(observations, control_seed=control_seed)
        if not return_aux and steps_out == 1:
            return logits

        out: dict[str, torch.Tensor] = {"logits": logits, "tsdf": tsdf}
        if steps_out > 1:
            seq_logits = [logits]
            cur_seq = observations
            for _ in range(1, steps_out):
                # Autoregressive causal mask feedback: shift window forward and insert predicted probability
                next_frame = cur_seq[:, -1:].clone()
                next_frame[:, 0, WSTS_ACTIVE_FIRE_CHANNEL] = torch.sigmoid(seq_logits[-1][:, 0])
                cur_seq = torch.cat((cur_seq[:, 1:], next_frame), dim=1)
                step_logits, _, _ = self._encode_single(cur_seq, control_seed=control_seed)
                seq_logits.append(step_logits)
            out["rollout_logits"] = torch.stack(seq_logits, dim=1)
        return out


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3))
    return (1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)).mean()


def wsts_bce_tsdf_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pos_weight: float = 10.0,
    tsdf_pred: torch.Tensor | None = None,
    tsdf_target: torch.Tensor | None = None,
    tsdf_weight: float = 0.05,
    dice_weight: float = 0.0,
) -> torch.Tensor:
    """Proper FP32-safe BCE(pos_weight) + optional auxiliary TSDF / Soft-Dice loss."""
    with torch.amp.autocast(logits.device.type, enabled=False):
        lg_f = logits.float()
        tgt_f = targets.float()
        pw_t = torch.tensor([float(pos_weight)], device=lg_f.device, dtype=torch.float32)
        total = functional.binary_cross_entropy_with_logits(lg_f, tgt_f, pos_weight=pw_t)
        if dice_weight > 0.0:
            total = total + float(dice_weight) * soft_dice_loss(lg_f, tgt_f)
        if tsdf_pred is not None and tsdf_target is not None and tsdf_weight > 0.0:
            total = total + float(tsdf_weight) * functional.smooth_l1_loss(
                tsdf_pred.float(), tsdf_target.float()
            )
    return total


def wsts_focal_dice_tsdf_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    positive_class_weight: float,
    tsdf_pred: torch.Tensor | None = None,
    tsdf_target: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combined Focal (gamma=2) + Soft-Dice + optional Truncated-SDF boundary loss (fp32-safe)."""
    with torch.amp.autocast(logits.device.type, enabled=False):
        lg_f = logits.float()
        tgt_f = targets.float()
        focal = alpha_balanced_focal_loss(
            lg_f,
            tgt_f,
            positive_class_weight=positive_class_weight,
            gamma=2.0,
        )
        dice = soft_dice_loss(lg_f, tgt_f)
        total = 0.75 * focal + 0.25 * dice
        if tsdf_pred is not None and tsdf_target is not None:
            total = total + 0.15 * functional.smooth_l1_loss(tsdf_pred.float(), tsdf_target.float())
    return total


def calibrate_temperature_and_area_threshold(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    *,
    area_ratio_bounds: tuple[float, float] = (0.85, 1.15),
) -> dict[str, float]:
    """Fit post-hoc temperature T* and area-ratio-constrained threshold tau* on VAL logits."""
    logits = np.asarray(val_logits, dtype=np.float64).reshape(-1)
    targets = (np.asarray(val_targets, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
    if logits.size == 0 or targets.sum() == 0:
        return {"temperature": 1.0, "threshold": 0.5, "val_f1": 0.0, "val_iou": 0.0, "area_ratio": 1.0}

    def nll(log_temp: float) -> float:
        temp = math.exp(log_temp)
        scaled = logits / temp
        # Numerically stable BCE with logits
        loss = np.maximum(scaled, 0.0) - scaled * targets + np.log1p(np.exp(-np.abs(scaled)))
        return float(loss.mean())

    opt = minimize_scalar(nll, bounds=(math.log(0.1), math.log(10.0)), method="bounded")
    temp_star = float(math.exp(opt.x))
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temp_star, -40.0, 40.0)))

    total_pos = float(targets.sum())
    low_r, high_r = area_ratio_bounds
    best_constrained = (-1.0, 0.5, 0.0, 0.0, 1.0)
    best_fallback = (float("inf"), 0.5, 0.0, 0.0, 1.0)

    for tau in np.linspace(0.05, 0.95, 37):
        pred = probs >= tau
        pred_area = float(pred.sum())
        area_ratio = pred_area / total_pos
        tp = float(np.logical_and(pred, targets > 0.5).sum())
        fp = pred_area - tp
        fn = total_pos - tp
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        iou = tp / max(1.0, tp + fp + fn)
        if low_r <= area_ratio <= high_r and f1 > best_constrained[0]:
            best_constrained = (f1, float(tau), f1, iou, area_ratio)
        ratio_dist = abs(area_ratio - 1.0)
        if ratio_dist < best_fallback[0]:
            best_fallback = (ratio_dist, float(tau), f1, iou, area_ratio)

    if best_constrained[0] >= 0.0:
        _, tau_star, f1_s, iou_s, ratio_s = best_constrained
    else:
        _, tau_star, f1_s, iou_s, ratio_s = best_fallback

    return {
        "temperature": temp_star,
        "threshold": tau_star,
        "val_f1": f1_s,
        "val_iou": iou_s,
        "area_ratio": ratio_s,
    }


class ModelEMA:
    """Exponential moving average tracker for smoother ranking AP & boundary calibration."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if torch.is_floating_point(v):
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())


__all__ = [
    "ModelEMA",
    "PhysicsGatedUTAEAR",
    "RelativeLTAE2d",
    "WSTSUTAEARSpec",
    "calibrate_temperature_and_area_threshold",
    "soft_dice_loss",
    "wsts_bce_tsdf_loss",
    "wsts_focal_dice_tsdf_loss",
]
