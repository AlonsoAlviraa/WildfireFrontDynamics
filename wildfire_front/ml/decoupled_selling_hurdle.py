"""Decoupled Selling20 Hurdle Propagator & Area-Consistent Loss for Track 1 spread.

Integrates the AlphaEvolve `prog-puzzling-beluga` (`exp-encouraging-seahorse`) architecture
with `wildfire_front.ml.physics_eikonal.DifferentiableRandersEikonal(solver_mode="selling20")`
and the repository's anti-fake-physics control contract (`apply_physics_control`).

Key components:
1. Spatial instance z-normalization + learnable sigmoid channel gates (`cov_gates`) with L1
   sparsity over physical covariates to remove fire-ID DC and scale shortcuts.
2. Single-scale full-resolution advection encoder (`_SmallConvBlock`, no downsample blur) +
   N(0, 0.01)-initialized Eikonal parameter head + explicit wind/slope anisotropy & drift priors.
3. Frozen Selling20 Randers-Finsler Eikonal solver with strictly monotone 7-segment piecewise-linear
   horizon warper and resolution-aware log(dx_km / 0.2 + 1e-3) calibration shift.
4. Decoupled dormant/active hurdle pathway strictly detached from arrival times T(x), with
   multi-temperature thresholded + pooled area-ratio loss and upwind drift regularization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from wildfire_front.ml.hourly_randers_hurdle import _group_count, _rotate_vector_b1
from wildfire_front.ml.physics_controls import ControlMode, apply_physics_control
from wildfire_front.ml.physics_eikonal import (
    DifferentiableRandersEikonal,
    RandersEikonalSellingFunction,
    arrival_time_to_tsdf,
)


@dataclass(frozen=True)
class DecoupledSellingHurdleSpec:
    """Architecture specification for DecoupledSellingHurdleNBNet."""

    in_channels: int = 19
    base_channels: int = 24
    dx_m: float = 200.0
    horizons: tuple[float, ...] = (1.0,)
    weather_horizon_dim: int = 4
    physics_feature_channels: tuple[int, ...] = ()
    eikonal_iters: int = 24
    tsdf_tau: float = 3.0
    min_speed_m_per_h: float = 20.0
    max_speed_m_per_h: float = 6000.0
    max_drift_ratio: float = 0.85
    covariate_dropout: float = 0.25
    control_mode: ControlMode = "none"


class _SmallConvBlock(nn.Module):
    """Single-scale GroupNorm + SiLU full-resolution convolutional block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DecoupledSellingHurdleNBNet(nn.Module):
    """Single-scale Selling20 Randers-Eikonal + decoupled hurdle network for sub-daily spread."""

    def __init__(self, spec: DecoupledSellingHurdleSpec = DecoupledSellingHurdleSpec()) -> None:
        super().__init__()
        if not (0.0 <= float(spec.covariate_dropout) < 1.0):
            raise ValueError(
                f"covariate_dropout must be in [0.0, 1.0), got {spec.covariate_dropout!r}"
            )
        self.spec = spec
        c = int(spec.base_channels)
        phys_set = {
            int(i) for i in spec.physics_feature_channels if 0 <= int(i) < int(spec.in_channels)
        }
        self.geom_channels = tuple(i for i in range(int(spec.in_channels)) if i not in phys_set)
        self.physics_feature_channels = tuple(sorted(phys_set))
        n_geom = len(self.geom_channels)
        n_phys = len(self.physics_feature_channels)
        cov_dim = max(1, c // 2) if n_phys > 0 else 0

        self.cov_gate_logits = nn.Parameter(torch.zeros(1, n_phys, 1, 1)) if n_phys > 0 else None
        self.cov_proj = (
            nn.Conv2d(n_phys, cov_dim, kernel_size=1, bias=False) if n_phys > 0 else None
        )

        # Advection inputs: geometry + cur + cand + wind(2) + slope(2) + log_dx_km(1) + gated covs
        adv_in = n_geom + 2 + 4 + 1 + cov_dim
        self.adv_enc = _SmallConvBlock(adv_in, c)
        self.eikonal_param_head = nn.Conv2d(c, 5, kernel_size=1)
        nn.init.normal_(self.eikonal_param_head.weight, mean=0.0, std=0.01)
        assert self.eikonal_param_head.bias is not None
        nn.init.zeros_(self.eikonal_param_head.bias)

        self.wind_drift_scale = nn.Parameter(torch.tensor(0.55))
        self.slope_drift_scale = nn.Parameter(torch.tensor(0.25))
        self.wind_aniso_scale = nn.Parameter(torch.tensor(0.45))
        self.speed_scale_bias = nn.Parameter(torch.tensor(0.0))

        self.eikonal = DifferentiableRandersEikonal(
            dx=1.0,
            t_max=48.0,
            num_iters=int(spec.eikonal_iters),
            min_speed=float(spec.min_speed_m_per_h) / 1000.0,
            max_speed=float(spec.max_speed_m_per_h) / 1000.0,
            max_drift_ratio=float(spec.max_drift_ratio),
            solver_mode="selling20",
        )

        # Strictly monotone piecewise-linear horizon warper over knots [0, 0.5, 1, 2, 3, 4, 8, 16]
        self.register_buffer(
            "dt_knots",
            torch.tensor([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0, 16.0], dtype=torch.float32),
        )
        self.dt_slope_raw = nn.Parameter(torch.zeros(7))
        self.scale_dt_offset = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(-0.95))
        self.front_logit_bias = nn.Parameter(torch.tensor(-0.08))

        hurdle_in = max(0, int(spec.weather_horizon_dim)) + 7
        self.hurdle_net = nn.Sequential(
            nn.LayerNorm(hurdle_in),
            nn.Linear(hurdle_in, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )
        self.hurdle_gate_sharpness = nn.Parameter(torch.tensor(6.0))

    @staticmethod
    def _apply_vector_control(
        vec: torch.Tensor,
        *,
        mode: ControlMode,
        seed: int,
        neutral_constant_ctrl: bool,
    ) -> torch.Tensor:
        if mode == "none":
            return vec
        if mode == "shuffled" and vec.shape[0] == 1 and vec.ndim == 4:
            span = (vec.amax(dim=(-2, -1)) - vec.amin(dim=(-2, -1))).max()
            if bool((span < 1e-6).item()):
                return _rotate_vector_b1(vec, seed)
        return apply_physics_control(vec, mode, seed=seed, neutral_constant=neutral_constant_ctrl)

    @staticmethod
    def _parse_horizons(
        horizons: torch.Tensor | tuple[float, ...] | list[float],
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(horizons, torch.Tensor):
            h_t = horizons.to(device=device, dtype=dtype)
            if h_t.ndim == 1:
                h_t = h_t.unsqueeze(0).expand(batch, -1)
            elif h_t.ndim == 2:
                if h_t.shape[0] == 1 and batch > 1:
                    h_t = h_t.expand(batch, -1)
                elif h_t.shape[0] != batch:
                    raise ValueError(
                        f"horizons batch dim {h_t.shape[0]} does not match input batch {batch}"
                    )
            else:
                raise ValueError(f"horizons tensor must be 1D or 2D, got {tuple(h_t.shape)}")
        else:
            h_t = (
                torch.tensor(list(horizons), device=device, dtype=dtype)
                .unsqueeze(0)
                .expand(batch, -1)
            )
        return h_t.clamp_min(1e-3)

    def forward(
        self,
        features: torch.Tensor,
        current_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        wind_xy: torch.Tensor | None = None,
        slope_xy: torch.Tensor | None = None,
        weather_horizon: torch.Tensor | None = None,
        horizons: torch.Tensor | tuple[float, ...] | list[float] | None = None,
        dx_m: float | None = None,
        control_seed: int = 1337,
        control_mode_override: ControlMode | None = None,
        neutral_constant_ctrl: bool = False,
        num_iters: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning arrival time, TSDF, conditional, hurdle, and marginal maps."""
        if features.ndim != 4:
            raise ValueError(f"Expected features [B, C, H, W], got {tuple(features.shape)}")
        if current_mask.shape != (features.shape[0], 1, features.shape[2], features.shape[3]):
            raise ValueError("current_mask must match [B, 1, H, W]")
        if candidate_mask.shape != current_mask.shape:
            raise ValueError("candidate_mask must match [B, 1, H, W]")

        batch, _, height, width = features.shape
        device, in_dtype = features.device, features.dtype
        eff_ctrl: ControlMode = (
            self.spec.control_mode if control_mode_override is None else control_mode_override
        )
        eff_dx_km = max((self.spec.dx_m if dx_m is None else float(dx_m)) / 1000.0, 1e-3)
        h_spec = self.spec.horizons if horizons is None else horizons

        w_xy = (
            torch.zeros((batch, 2, height, width), device=device, dtype=in_dtype)
            if wind_xy is None
            else wind_xy.to(device=device, dtype=in_dtype)
        )
        s_xy = (
            torch.zeros((batch, 2, height, width), device=device, dtype=in_dtype)
            if slope_xy is None
            else slope_xy.to(device=device, dtype=in_dtype)
        )

        if eff_ctrl != "none":
            w_xy = self._apply_vector_control(
                w_xy, mode=eff_ctrl, seed=control_seed, neutral_constant_ctrl=neutral_constant_ctrl
            )
            s_xy = self._apply_vector_control(
                s_xy,
                mode=eff_ctrl,
                seed=control_seed + 17,
                neutral_constant_ctrl=neutral_constant_ctrl,
            )

        geom_idx = [i for i in self.geom_channels if 0 <= i < features.shape[1]]
        geom_feat = (
            features[:, geom_idx]
            if geom_idx
            else torch.zeros((batch, 0, height, width), device=device, dtype=in_dtype)
        )

        work_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
        aux_reg = features.new_zeros((), dtype=work_dtype)
        scale_ch = torch.full(
            (batch, 1, height, width),
            math.log(eff_dx_km + 1e-3),
            device=device,
            dtype=in_dtype,
        )
        adv_parts = [
            geom_feat,
            current_mask.to(dtype=in_dtype),
            candidate_mask.to(dtype=in_dtype),
            w_xy,
            s_xy,
            scale_ch,
        ]

        phys_idx = [i for i in self.physics_feature_channels if 0 <= i < features.shape[1]]
        if self.cov_proj is not None and self.cov_gate_logits is not None and phys_idx:
            phys_feat = features[:, phys_idx]
            if eff_ctrl != "none":
                phys_feat = apply_physics_control(
                    phys_feat,
                    eff_ctrl,
                    seed=control_seed + 43,
                    neutral_constant=neutral_constant_ctrl,
                )
            if self.training and float(self.spec.covariate_dropout) > 0.0:
                keep = (
                    torch.rand((batch, len(phys_idx), 1, 1), device=device)
                    >= float(self.spec.covariate_dropout)
                ).to(dtype=in_dtype)
                phys_feat = phys_feat * keep
            # Selective spatial z-norm: keep spatially uniform GFS channels (std <= 1e-3)
            # instead of subtracting their mean and collapsing them to ~0.
            phys_mean = phys_feat.mean(dim=(-2, -1), keepdim=True)
            phys_centered = phys_feat - phys_mean
            raw_std = torch.sqrt(phys_centered.square().mean(dim=(-2, -1), keepdim=True))
            phys_std = torch.sqrt(phys_centered.square().mean(dim=(-2, -1), keepdim=True) + 1e-4)
            z_norm = phys_centered / phys_std.clamp_min(0.05)
            is_spatial = raw_std > 1e-3
            phys_norm = torch.where(is_spatial, z_norm, phys_feat.clamp(-5.0, 5.0))
            cov_gates = torch.sigmoid(self.cov_gate_logits)
            aux_reg = aux_reg + 0.015 * cov_gates.to(dtype=work_dtype).mean()
            cov_emb = self.cov_proj(phys_norm * cov_gates.to(dtype=in_dtype))
            adv_parts.append(cov_emb)

        x_adv = torch.cat(adv_parts, dim=1)
        d1 = self.adv_enc(x_adv)
        raw_eik = self.eikonal_param_head(d1)

        if not phys_idx and eff_ctrl != "none":
            ctrl_drift = self._apply_vector_control(
                raw_eik[:, 3:5],
                mode=eff_ctrl,
                seed=control_seed + 31,
                neutral_constant_ctrl=neutral_constant_ctrl,
            )
            raw_eik = torch.cat((raw_eik[:, :3], ctrl_drift), dim=1)

        work_dtype_post = torch.float64 if in_dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device.type, enabled=False):
            raw_f = raw_eik.to(dtype=work_dtype_post)
            w_f = w_xy.to(dtype=work_dtype)
            s_f = s_xy.to(dtype=work_dtype)
            cur_f = current_mask.to(dtype=work_dtype)
            cand_f = candidate_mask.to(dtype=work_dtype)
            h_mat = self._parse_horizons(h_spec, batch, device, work_dtype)
            num_h = h_mat.shape[1]

            v_eff = (
                self.wind_drift_scale.to(dtype=work_dtype).clamp(0.0, 2.5) * w_f
                + self.slope_drift_scale.to(dtype=work_dtype).clamp(-0.5, 2.0) * s_f
            )
            vx, vy = v_eff[:, 0], v_eff[:, 1]
            v_norm = torch.sqrt(vx * vx + vy * vy + 1e-6)
            ux, uy = vx / v_norm, vy / v_norm
            aniso_amp = self.wind_aniso_scale.to(dtype=work_dtype).clamp(0.0, 2.0) * torch.tanh(
                v_norm
            )
            speed_bias = self.speed_scale_bias.to(dtype=work_dtype)
            dm00 = -aniso_amp * (ux * ux - uy * uy) + speed_bias
            dm01 = -aniso_amp * (2.0 * ux * uy)
            dm11 = aniso_amp * (ux * ux - uy * uy) + speed_bias

            raw_params = torch.stack(
                (
                    raw_f[:, 0] + dm00,
                    raw_f[:, 1] + dm01,
                    raw_f[:, 2] + dm11,
                    raw_f[:, 3] - vx,
                    raw_f[:, 4] - vy,
                ),
                dim=1,
            )
            g_tensor, b_vec = self.eikonal.projection(raw_params)
            if work_dtype == torch.float64:
                g_tensor = g_tensor.double()
                b_vec = b_vec.double()

            iters = int(self.spec.eikonal_iters if num_iters is None else num_iters)
            max_dt_val = float(h_mat.detach().max().item())
            t_max_eff = max(float(self.eikonal.t_max), max_dt_val * 2.5 + 4.0)
            arrival_time = RandersEikonalSellingFunction.apply(
                g_tensor, b_vec, cur_f, eff_dx_km, t_max_eff, iters
            )
            assert isinstance(arrival_time, torch.Tensor)
            arrival_time = arrival_time.clamp_min(0.0)

            tsdf = arrival_time_to_tsdf(arrival_time, h_mat, tau=float(self.spec.tsdf_tau))
            knots = self.get_buffer("dt_knots").to(device=device, dtype=work_dtype)
            widths = knots[1:] - knots[:-1]
            slopes = torch.exp((2.5 * self.dt_slope_raw).to(dtype=work_dtype).clamp(-2.5, 2.0))
            seg_frac = ((h_mat.unsqueeze(-1) - knots[:-1]) / widths).clamp(0.0, 1.0)
            dt_warped = (seg_frac * (slopes * widths)).sum(dim=-1)
            dt_view = dt_warped.view(batch, num_h, 1, 1)
            beta_base = torch.exp(self.log_beta.to(dtype=work_dtype)).clamp(0.05, 2.5)
            scale_shift = self.scale_dt_offset.to(dtype=work_dtype) * math.log(
                eff_dx_km / 0.2 + 1e-3
            )
            cond_logits = (
                (dt_view - arrival_time) / beta_base
                + self.front_logit_bias.to(dtype=work_dtype)
                + scale_shift
            )
            cond_logits = 12.0 * torch.tanh(cond_logits / 12.0)
            cond_prob = torch.sigmoid(cond_logits) * cand_f

            # Pathway 2: Decoupled Dormant/Active Hurdle Gate (strictly detached from arrival_time)
            active_ring = cand_f > 0.5
            ring_f = active_ring.to(dtype=work_dtype)
            ring_denom = ring_f.sum(dim=(-2, -1)).clamp_min(1.0)
            w_mag = torch.sqrt((w_f * w_f).sum(dim=1, keepdim=True) + 1e-6)
            s_mag = torch.sqrt((s_f * s_f).sum(dim=1, keepdim=True) + 1e-6)
            w_ring_mean = (w_mag * ring_f).sum(dim=(-2, -1)) / ring_denom
            s_ring_mean = (s_mag * ring_f).sum(dim=(-2, -1)) / ring_denom
            cur_frac = cur_f.mean(dim=(-2, -1))
            log_dx = torch.full(
                (batch, 1), math.log(eff_dx_km + 1e-3), device=device, dtype=work_dtype
            )

            t_det = arrival_time.detach()
            margin_det = (dt_view - t_det) / beta_base.detach()
            margin_nb = torch.where(active_ring, margin_det, torch.full_like(margin_det, -10.0))
            max_ready = margin_nb.amax(dim=(-2, -1))
            mean_ready = (torch.sigmoid(margin_det) * ring_f).sum(dim=(-2, -1)) / ring_denom

            wh_dim = max(0, int(self.spec.weather_horizon_dim))
            if wh_dim > 0:
                if weather_horizon is None:
                    wh_mat = torch.zeros((batch, num_h, wh_dim), device=device, dtype=work_dtype)
                else:
                    wh_in = weather_horizon.to(device=device, dtype=work_dtype)
                    if wh_in.ndim == 2:
                        wh_in = wh_in.view(batch, -1, wh_dim)
                    if wh_in.shape[1] == 1 and num_h > 1:
                        wh_mat = wh_in.expand(batch, num_h, wh_dim)
                    elif wh_in.shape[1] >= num_h:
                        wh_mat = wh_in[:, :num_h, :]
                    else:
                        raise ValueError(
                            f"Expected weather_horizon >= {num_h} steps, got {tuple(wh_in.shape)}"
                        )
                if eff_ctrl != "none":
                    wh_flat = apply_physics_control(
                        wh_mat.reshape(batch, num_h * wh_dim),
                        eff_ctrl,
                        seed=control_seed + 53,
                        neutral_constant=neutral_constant_ctrl,
                    )
                    wh_mat = wh_flat.reshape(batch, num_h, wh_dim)
            else:
                wh_mat = torch.zeros((batch, num_h, 0), device=device, dtype=work_dtype)

            hurdle_feats = torch.cat(
                (
                    wh_mat,
                    w_ring_mean.unsqueeze(1).expand(batch, num_h, 1),
                    s_ring_mean.unsqueeze(1).expand(batch, num_h, 1),
                    cur_frac.unsqueeze(1).expand(batch, num_h, 1),
                    log_dx.unsqueeze(1).expand(batch, num_h, 1),
                    torch.log(h_mat.clamp_min(0.1)).unsqueeze(-1),
                    max_ready.unsqueeze(-1),
                    mean_ready.unsqueeze(-1),
                ),
                dim=-1,
            )
            hurdle_logits = self._eval_hurdle_mlp(hurdle_feats, work_dtype).squeeze(-1)
            if num_h > 1:
                hurdle_logits = torch.cummax(hurdle_logits, dim=1).values
            p_active = torch.sigmoid(hurdle_logits)

            sharp = self.hurdle_gate_sharpness.to(dtype=work_dtype).clamp(2.0, 12.0)
            soft_gate = torch.sigmoid(sharp * hurdle_logits)
            marginal_prob = soft_gate.unsqueeze(-1).unsqueeze(-1) * cond_prob
            burned_prob = torch.maximum(cur_f.clamp(0.0, 1.0), marginal_prob)

        return {
            "arrival_time": arrival_time,
            "tsdf": tsdf,
            "cond_logits": cond_logits,
            "cond_prob": cond_prob,
            "hurdle_logits": hurdle_logits,
            "p_active": p_active,
            "marginal_prob": marginal_prob,
            "burned_prob": burned_prob,
            "g_tensor": g_tensor,
            "b_vec": b_vec,
            "hurdle_gate_sharpness": sharp,
            "aux_reg": aux_reg.to(dtype=work_dtype),
        }

    def _eval_hurdle_mlp(self, hurdle_feats: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        if work_dtype == torch.float64:
            # Preserve exact float64 precision when gradcheck inspects parameters in double mode
            x = hurdle_feats
            for layer in self.hurdle_net:
                if isinstance(layer, nn.LayerNorm):
                    x = F.layer_norm(
                        x,
                        layer.normalized_shape,
                        layer.weight.to(dtype=torch.float64) if layer.weight is not None else None,
                        layer.bias.to(dtype=torch.float64) if layer.bias is not None else None,
                        layer.eps,
                    )
                elif isinstance(layer, nn.Linear):
                    x = F.linear(
                        x,
                        layer.weight.to(dtype=torch.float64),
                        layer.bias.to(dtype=torch.float64) if layer.bias is not None else None,
                    )
                else:
                    x = layer(x)
            return x
        return self.hurdle_net(hurdle_feats)


class DecoupledSellingHurdleLoss(nn.Module):
    """Multi-temperature area-calibrated, dormant-isolated loss for DecoupledSellingHurdleNBNet."""

    def __init__(
        self,
        *,
        tversky_alpha: float = 0.50,
        tversky_beta: float = 0.50,
        w_hurdle: float = 0.50,
        w_cond_overlap: float = 1.0,
        w_cond_bce: float = 0.50,
        w_tsdf: float = 0.25,
        w_area_ratio: float = 0.55,
        w_upwind: float = 0.10,
        w_marginal: float = 0.50,
    ) -> None:
        super().__init__()
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.w_hurdle = float(w_hurdle)
        self.w_cond_overlap = float(w_cond_overlap)
        self.w_cond_bce = float(w_cond_bce)
        self.w_tsdf = float(w_tsdf)
        self.w_area_ratio = float(w_area_ratio)
        self.w_upwind = float(w_upwind)
        self.w_marginal = float(w_marginal)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target_growth_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        target_tsdf: torch.Tensor | None = None,
        wind_xy: torch.Tensor | None = None,
        slope_xy: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and decoupled components strictly isolating dormant Eikonal grads."""
        cond_logits = outputs["cond_logits"]
        if target_growth_mask.shape != cond_logits.shape:
            raise ValueError(
                f"Expected target_growth_mask shape {tuple(cond_logits.shape)}, got {tuple(target_growth_mask.shape)}"
            )

        work_dtype = torch.float64 if cond_logits.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(cond_logits.device.type, enabled=False):
            c_logits = cond_logits.to(dtype=work_dtype)
            c_prob = outputs["cond_prob"].to(dtype=work_dtype)
            h_logits = outputs["hurdle_logits"].to(dtype=work_dtype)
            tsdf = outputs.get("tsdf")
            b_vec = outputs.get("b_vec")
            aux_reg = outputs.get("aux_reg", c_logits.new_zeros(())).to(dtype=work_dtype)
            cand_f = candidate_mask.to(dtype=work_dtype)
            target_pos = (target_growth_mask.to(dtype=work_dtype) * cand_f).clamp(0.0, 1.0)

            true_area = target_pos.sum(dim=(-2, -1))
            is_active = true_area > 0.5
            is_active_f = is_active.to(dtype=work_dtype)
            active_count = is_active_f.sum().clamp_min(1.0)

            # 1. Hurdle BCE loss (trains dormant vs active without touching Eikonal velocity)
            hurdle_bce = F.binary_cross_entropy_with_logits(h_logits, is_active_f, reduction="none")
            if sample_weights is not None:
                hurdle_loss = (hurdle_bce * sample_weights.to(dtype=work_dtype).view(-1, 1)).mean()
            else:
                hurdle_loss = hurdle_bce.mean()

            # 2. Conditional spatial overlap (Tversky) & BCE strictly on ACTIVE slices
            tp = (c_prob * target_pos * cand_f).sum(dim=(-2, -1))
            fp = (c_prob * (1.0 - target_pos) * cand_f).sum(dim=(-2, -1))
            fn = ((1.0 - c_prob) * target_pos * cand_f).sum(dim=(-2, -1))
            overlap = (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
            cond_overlap_loss = ((1.0 - overlap) * is_active_f).sum() / active_count

            active_px = is_active.unsqueeze(-1).unsqueeze(-1) & (cand_f > 0.5)
            active_px_f = active_px.to(dtype=work_dtype)
            bce_map = F.binary_cross_entropy_with_logits(c_logits, target_pos, reduction="none")
            cond_bce_loss = (bce_map * active_px_f).sum() / active_px_f.sum().clamp_min(1.0)

            # 3. Differentiable multi-temperature thresholded + pooled log area-ratio penalty
            pred_area = (c_prob * cand_f).sum(dim=(-2, -1))
            mid_sharp_area = (torch.sigmoid(6.0 * c_logits) * cand_f).sum(dim=(-2, -1))
            hard_sharp_area = (torch.sigmoid(14.0 * c_logits) * cand_f).sum(dim=(-2, -1))
            log_ar_soft = torch.log((pred_area + 0.20) / (true_area + 0.20))
            log_ar_mid = torch.log((mid_sharp_area + 0.20) / (true_area + 0.20))
            log_ar_hard = torch.log((hard_sharp_area + 0.20) / (true_area + 0.20))
            rel_l1_hard = (hard_sharp_area - true_area).abs() / (true_area + 1.0)
            ar_per_pair = (
                0.6
                * F.smooth_l1_loss(
                    log_ar_soft, torch.zeros_like(log_ar_soft), reduction="none", beta=0.015
                )
                + 1.0
                * F.smooth_l1_loss(
                    log_ar_mid, torch.zeros_like(log_ar_mid), reduction="none", beta=0.015
                )
                + 1.4
                * F.smooth_l1_loss(
                    log_ar_hard, torch.zeros_like(log_ar_hard), reduction="none", beta=0.015
                )
                + 0.8 * rel_l1_hard
            )
            pooled_pred = (hard_sharp_area * is_active_f).sum(dim=0)
            pooled_true = (true_area * is_active_f).sum(dim=0)
            pooled_ar_loss = F.smooth_l1_loss(
                torch.log((pooled_pred + 0.5) / (pooled_true + 0.5)),
                torch.zeros_like(pooled_pred),
                beta=0.015,
            )
            area_ratio_loss = (
                ar_per_pair * is_active_f
            ).sum() / active_count + 0.75 * pooled_ar_loss

            # 4. Optional TSDF loss on active pixels
            if tsdf is not None and target_tsdf is not None:
                tsdf_loss = (
                    F.smooth_l1_loss(
                        tsdf.to(dtype=work_dtype),
                        target_tsdf.to(dtype=work_dtype),
                        reduction="none",
                    )
                    * active_px_f
                ).sum() / active_px_f.sum().clamp_min(1.0)
            else:
                tsdf_loss = c_logits.new_zeros(())

            # 5. Directional upwind consistency: align drift b_vec opposite to wind+slope
            if b_vec is not None and wind_xy is not None:
                b_f = b_vec.to(dtype=work_dtype)
                w_f = wind_xy.to(dtype=work_dtype)
                forcing = w_f if slope_xy is None else (w_f + 0.4 * slope_xy.to(dtype=work_dtype))
                f_norm = torch.sqrt((forcing * forcing).sum(dim=1, keepdim=True) + 1e-6)
                b_norm = torch.sqrt((b_f * b_f).sum(dim=1, keepdim=True) + 1e-6)
                cos_align = ((-b_f * forcing).sum(dim=1, keepdim=True)) / (b_norm * f_norm + 1e-6)
                active_any = (is_active.any(dim=1)).view(-1, 1, 1, 1).to(dtype=work_dtype)
                has_force = (f_norm > 0.1).to(dtype=work_dtype) * cand_f * active_any
                upwind_loss = (
                    F.relu(0.15 - cos_align) * has_force
                ).sum() / has_force.sum().clamp_min(1.0)
            else:
                upwind_loss = c_logits.new_zeros(())

            # 6. Dormant-isolated marginal loss (detach cond_prob on dormant frames)
            cond_detached_dorm = torch.where(
                is_active.unsqueeze(-1).unsqueeze(-1), c_prob, c_prob.detach()
            )
            sharp_t = outputs.get("hurdle_gate_sharpness")
            if isinstance(sharp_t, torch.Tensor):
                sharp_val = sharp_t.to(device=h_logits.device, dtype=work_dtype).clamp(2.0, 12.0)
            else:
                sharp_val = h_logits.new_tensor(6.0)
            marg_safe = (
                torch.sigmoid(sharp_val * h_logits).unsqueeze(-1).unsqueeze(-1) * cond_detached_dorm
            ).clamp(1e-6, 1.0 - 1e-6)
            m_tp = (marg_safe * target_pos * cand_f).sum(dim=(-2, -1))
            m_fp = (marg_safe * (1.0 - target_pos) * cand_f).sum(dim=(-2, -1))
            m_fn = ((1.0 - marg_safe) * target_pos * cand_f).sum(dim=(-2, -1))
            m_dice = (2.0 * m_tp + 1.0) / (2.0 * m_tp + m_fp + m_fn + 1.0)
            m_act = ((1.0 - m_dice) * is_active_f).sum() / active_count
            dorm_px = ((~is_active).unsqueeze(-1).unsqueeze(-1) & (cand_f > 0.5)).to(
                dtype=work_dtype
            )
            m_dorm_fp = (marg_safe.pow(2.0) * dorm_px).sum() / dorm_px.sum().clamp_min(1.0)
            marginal_loss = m_act + 0.5 * m_dorm_fp

            total = (
                self.w_hurdle * hurdle_loss
                + self.w_cond_overlap * cond_overlap_loss
                + self.w_cond_bce * cond_bce_loss
                + self.w_tsdf * tsdf_loss
                + self.w_area_ratio * area_ratio_loss
                + self.w_upwind * upwind_loss
                + self.w_marginal * marginal_loss
                + aux_reg
            )

        return {
            "total": total,
            "hurdle_loss": hurdle_loss,
            "cond_overlap": cond_overlap_loss,
            "cond_bce": cond_bce_loss,
            "area_ratio_loss": area_ratio_loss,
            "upwind_loss": upwind_loss,
            "marginal_loss": marginal_loss,
        }


DecoupledSellingHurdlePropagator = DecoupledSellingHurdleNBNet

__all__ = [
    "DecoupledSellingHurdleLoss",
    "DecoupledSellingHurdleNBNet",
    "DecoupledSellingHurdlePropagator",
    "DecoupledSellingHurdleSpec",
]
