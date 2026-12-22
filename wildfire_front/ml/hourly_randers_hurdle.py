"""RH-NBNet: Randers-Hurdle Narrow-Band Network for sub-daily wildfire growth (+1/+2/+3h).

Breaks the hourly stationary-collapse bottleneck (603 zero-area ListNet predictions)
by coupling:
1. A narrow-band candidate zone (Omega_nb ahead of active perimeter dOmega_t) +
   Fire-Conditioned Dual-Stream Gating.
2. Directional WCAB/SCAB attention bias + Shearlet/DCT/WHT residual encoder blocks.
3. A Differentiable Randers-Finsler Eikonal PDE core (physics_eikonal.py) producing
   one single-valued arrival-time field T(x) -> monotone Truncated SDF level sets
   across +1/+2/+3h (guaranteeing Omega_{t+1} subseteq Omega_{t+2} subseteq Omega_{t+3}).
4. A decoupled Joint End-to-End Soft Hurdle Head (p_act * q_cond) whose dormant
   frames train only the reactivation hurdle p_act (with zero gradient back into
   the conditional Eikonal velocity tensor (G, b)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as functional

from wildfire_front.ml.huygens_hj_levelset import (
    DifferentiableHuygensLevelSet,
    propagate_huygens_levelset,
    seed_mask_to_sdf,
)
from wildfire_front.ml.physics_attention import (
    DirectionalAttentionBias,
    FireConditionedDualStreamGate,
    ShearletSpectralResidualBlock,
)
from wildfire_front.ml.physics_controls import ControlMode, apply_physics_control
from wildfire_front.ml.physics_eikonal import (
    DifferentiableRandersEikonal,
    arrival_time_to_tsdf,
)


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


@dataclass(frozen=True)
class RHNBNetSpec:
    """Architecture specification for Track 1 Randers-Hurdle Narrow-Band Net."""

    in_channels: int = 11  # Matches wildfire_front.ml.hourly_front.FEATURES[:-1] (+ optional covs)
    base_channels: int = 32
    horizons: tuple[float, ...] = (1.0, 2.0, 3.0)
    tsdf_tau: float = 3.0
    eikonal_iters: int = 36
    eikonal_dx: float = 1.0
    eikonal_t_max: float = 20.0
    max_spot_logit: float = 2.0
    hurdle_dropout: float = 0.20
    bottleneck_dropout: float = 0.10
    covariate_dropout: float = 0.0
    control_mode: ControlMode = "none"
    weather_horizon_dim: int = 0
    physics_feature_channels: tuple[int, ...] = ()
    eikonal_solver_mode: str = "compass8"
    hurdle_weather_residual_gate: bool = False


def _rotate_vector_b1(vec: torch.Tensor, seed: int) -> torch.Tensor:
    """Deterministically rotate a spatially constant [1, 2, H, W] vector field."""
    theta = ((int(seed) % 240) + 60) * (math.pi / 180.0)
    c_t = math.cos(theta)
    s_t = math.sin(theta)
    vx = vec[:, 0:1]
    vy = vec[:, 1:2]
    return torch.cat((c_t * vx - s_t * vy, s_t * vx + c_t * vy), dim=1)


class _ConvBlock(nn.Module):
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


class RandersHurdleNBNet(nn.Module):
    """Joint differentiable multi-horizon (+1/+2/+3h) Randers-Finsler Hurdle network."""

    # Randers b = -G^{-1} v points upwind, whereas Huygens drift u points downwind (+1.0)
    _drift_prior_sign: float = -1.0

    def __init__(self, spec: RHNBNetSpec = RHNBNetSpec()) -> None:
        super().__init__()
        if not (0.0 <= float(spec.covariate_dropout) < 1.0):
            raise ValueError(
                f"covariate_dropout must be in [0.0, 1.0), got {spec.covariate_dropout!r}"
            )
        self.spec = spec
        c = spec.base_channels
        self.stem = _ConvBlock(spec.in_channels + 2, c)  # + current_mask + candidate_mask
        self.dual_gate = FireConditionedDualStreamGate(c)
        self.wind_attn = DirectionalAttentionBias(c, radius=2, num_heads=4)
        self.slope_attn = DirectionalAttentionBias(c, radius=2, num_heads=4)

        self.enc2 = _ConvBlock(c, c * 2)
        self.shearlet = ShearletSpectralResidualBlock(
            c * 2, num_orientations=8, shearlet_kernel_size=7
        )
        self.bottleneck = _ConvBlock(c * 2, c * 4)
        self.bottleneck_drop = nn.Dropout2d(spec.bottleneck_dropout)

        self.up2 = _ConvBlock(c * 4 + c * 2, c * 2)
        self.up1 = _ConvBlock(c * 2 + c, c)

        # 5 channels -> (l00, l10, l11, ux, uy)
        self.eikonal_param_head = nn.Conv2d(c, 5, kernel_size=1)
        self.vel_prior_scale = nn.Parameter(torch.tensor(0.35))
        self.slope_prior_scale = nn.Parameter(torch.tensor(0.0))
        self.eikonal = DifferentiableRandersEikonal(
            dx=spec.eikonal_dx,
            t_max=spec.eikonal_t_max,
            num_iters=spec.eikonal_iters,
            solver_mode=spec.eikonal_solver_mode,
        )

        # Monotone TSDF -> conditional logit scale & bounded spotting residual per horizon
        num_h = len(spec.horizons)
        self.log_beta = nn.Parameter(torch.full((1, num_h, 1, 1), -0.7))
        self.spot_head = nn.Conv2d(c, num_h, kernel_size=1)
        nn.init.zeros_(self.spot_head.weight)
        if self.spot_head.bias is not None:
            nn.init.zeros_(self.spot_head.bias)

        # Reactivation hurdle gate p_act(dt) conditioned on pooled bottleneck + narrowband TSDF + weather
        wh_dim = num_h * max(0, int(spec.weather_horizon_dim))
        self.hurdle_mlp = nn.Sequential(
            nn.Linear(c * 4 + num_h * 2 + wh_dim, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(spec.hurdle_dropout),
            nn.Linear(64, num_h),
        )
        n_phys = len(
            [i for i in spec.physics_feature_channels if 0 <= int(i) < int(spec.in_channels)]
        )
        if spec.hurdle_weather_residual_gate:
            self.wh_gate: nn.Parameter | None = (
                nn.Parameter(torch.tensor(0.15)) if spec.weather_horizon_dim > 0 else None
            )
            self.cov_gate_logits: nn.Parameter | None = (
                nn.Parameter(torch.zeros(1, n_phys, 1, 1)) if n_phys > 0 else None
            )
        else:
            self.wh_gate = None
            self.cov_gate_logits = None

    def _apply_vector_control(
        self,
        vec: torch.Tensor,
        *,
        seed: int,
        control_mode: ControlMode | None = None,
        neutral_constant_ctrl: bool = False,
    ) -> torch.Tensor:
        mode = self.spec.control_mode if control_mode is None else control_mode
        if mode == "none":
            return vec
        if mode == "shuffled" and vec.shape[0] == 1 and vec.ndim == 4:
            span = (vec.amax(dim=(-2, -1)) - vec.amin(dim=(-2, -1))).max()
            if bool((span < 1e-6).item()):
                return _rotate_vector_b1(vec, seed)
        return apply_physics_control(vec, mode, seed=seed, neutral_constant=neutral_constant_ctrl)

    def _derive_dir_vectors(
        self,
        features: torch.Tensor,
        wind_xy: torch.Tensor | None,
        slope_xy: torch.Tensor | None,
        seed: int,
        *,
        control_mode: ControlMode | None = None,
        neutral_constant_ctrl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = features.shape
        device, dtype = features.device, features.dtype
        if wind_xy is None:
            # Fall back to outward perimeter normal (channels 5, 6 in hourly_front.FEATURES)
            w_xy = (
                features[:, 5:7]
                if features.shape[1] >= 7
                else torch.zeros((batch, 2, height, width), device=device, dtype=dtype)
            )
        else:
            w_xy = wind_xy
        if slope_xy is None:
            s_xy = torch.zeros((batch, 2, height, width), device=device, dtype=dtype)
        else:
            s_xy = slope_xy
        w_xy = self._apply_vector_control(
            w_xy, seed=seed, control_mode=control_mode, neutral_constant_ctrl=neutral_constant_ctrl
        )
        s_xy = self._apply_vector_control(
            s_xy,
            seed=seed + 17,
            control_mode=control_mode,
            neutral_constant_ctrl=neutral_constant_ctrl,
        )
        return w_xy, s_xy

    def _propagate_pde(
        self,
        raw_params: torch.Tensor,
        current_mask: torch.Tensor,
        horizons: tuple[float, ...] | torch.Tensor,
        *,
        burnable_fraction: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del burnable_fraction
        arrival_time, g_tensor, b_vec = self.eikonal(raw_params, current_mask)
        tsdf = arrival_time_to_tsdf(arrival_time, horizons, tau=self.spec.tsdf_tau)
        return tsdf, {
            "arrival_time": arrival_time,
            "g_tensor": g_tensor,
            "b_vec": b_vec,
        }

    def forward(
        self,
        features: torch.Tensor,
        current_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        wind_xy: torch.Tensor | None = None,
        slope_xy: torch.Tensor | None = None,
        weather_horizon: torch.Tensor | None = None,
        horizons: tuple[float, ...] | list[float] | torch.Tensor | None = None,
        control_seed: int = 1337,
        control_mode_override: ControlMode | None = None,
        neutral_constant_ctrl: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compute arrival time, monotone multi-horizon TSDF, conditional q, hurdle p_act, and marginal p."""
        if features.ndim != 4:
            raise ValueError(f"Expected features [B, C, H, W], got {tuple(features.shape)}")
        if current_mask.shape != (features.shape[0], 1, features.shape[2], features.shape[3]):
            raise ValueError("current_mask must match [B, 1, H, W]")
        if candidate_mask.shape != current_mask.shape:
            raise ValueError("candidate_mask must match [B, 1, H, W]")

        if isinstance(horizons, torch.Tensor):
            h_spec: tuple[float, ...] | torch.Tensor = horizons
            n_h_in = int(horizons.shape[1] if horizons.ndim == 2 else horizons.shape[0])
        else:
            h_spec = tuple(self.spec.horizons if horizons is None else horizons)
            n_h_in = len(h_spec)
        if n_h_in != len(self.spec.horizons):
            raise ValueError(f"Expected {len(self.spec.horizons)} horizons, got {n_h_in}")

        eff_ctrl: ControlMode = (
            self.spec.control_mode if control_mode_override is None else control_mode_override
        )
        w_xy, s_xy = self._derive_dir_vectors(
            features,
            wind_xy,
            slope_xy,
            control_seed,
            control_mode=eff_ctrl,
            neutral_constant_ctrl=neutral_constant_ctrl,
        )

        feat_in = features
        phys_idx = [i for i in self.spec.physics_feature_channels if 0 <= i < features.shape[1]]
        if phys_idx:
            if eff_ctrl != "none":
                feat_in = features.clone()
                feat_in[:, phys_idx] = apply_physics_control(
                    feat_in[:, phys_idx],
                    eff_ctrl,
                    seed=control_seed + 43,
                    neutral_constant=neutral_constant_ctrl,
                )
        elif eff_ctrl != "none" and features.shape[1] >= 7:
            feat_in = features.clone()
            feat_in[:, 5:7] = apply_physics_control(
                feat_in[:, 5:7],
                eff_ctrl,
                seed=control_seed + 43,
                neutral_constant=neutral_constant_ctrl,
            )

        keep_sample: torch.Tensor | None = None
        if self.training and float(self.spec.covariate_dropout) > 0.0 and phys_idx:
            p_drop = float(self.spec.covariate_dropout)
            batch = feat_in.shape[0]
            if feat_in is features:
                feat_in = features.clone()
            keep_sample = (torch.rand((batch, 1, 1, 1), device=feat_in.device) >= p_drop).to(
                dtype=feat_in.dtype
            )
            ch_keep = (
                torch.rand((batch, len(phys_idx), 1, 1), device=feat_in.device) >= (0.5 * p_drop)
            ).to(dtype=feat_in.dtype)
            # Zero-mask covariates jointly without 1/(1-p) rescaling so physical wind/slope scales stay calibrated.
            feat_in[:, phys_idx] = feat_in[:, phys_idx] * keep_sample * ch_keep
            w_xy = w_xy * keep_sample.to(dtype=w_xy.dtype)
            s_xy = s_xy * keep_sample.to(dtype=s_xy.dtype)

        aux_reg = features.new_zeros(())
        if self.cov_gate_logits is not None and phys_idx:
            if feat_in is features:
                feat_in = features.clone()
            cov_gates = torch.sigmoid(self.cov_gate_logits).to(
                dtype=feat_in.dtype, device=feat_in.device
            )
            feat_in[:, phys_idx] = feat_in[:, phys_idx] * cov_gates
            aux_reg = aux_reg + 0.015 * cov_gates.float().mean().to(dtype=aux_reg.dtype)

        x_in = torch.cat((feat_in, current_mask, candidate_mask), dim=1)
        e1 = self.stem(x_in)
        e1 = self.dual_gate(e1, current_mask)
        e1 = self.wind_attn(e1, w_xy)
        e1 = self.slope_attn(e1, s_xy)

        e2 = self.enc2(functional.max_pool2d(e1, kernel_size=2))
        e2 = self.shearlet(e2)
        b = self.bottleneck_drop(self.bottleneck(functional.max_pool2d(e2, kernel_size=2)))

        u2 = functional.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.up2(torch.cat((u2, e2), dim=1))
        u1 = functional.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.up1(torch.cat((u1, e1), dim=1))

        raw_eik = self.eikonal_param_head(d1)
        if not self.spec.physics_feature_channels and eff_ctrl != "none":
            ctrl_drift = apply_physics_control(
                raw_eik[:, 3:5],
                eff_ctrl,
                seed=control_seed + 31,
                neutral_constant=neutral_constant_ctrl,
            )
        else:
            ctrl_drift = raw_eik[:, 3:5]
        drift = ctrl_drift + self._drift_prior_sign * (
            self.vel_prior_scale.clamp(0.0, 2.0) * w_xy
            + self.slope_prior_scale.clamp(-0.5, 2.0) * s_xy
        )
        raw_eik = torch.cat((raw_eik[:, :3], drift), dim=1)

        tsdf, pde_aux = self._propagate_pde(raw_eik, current_mask, h_spec)

        beta = torch.exp(self.log_beta).clamp(0.15, 6.0).to(dtype=tsdf.dtype, device=tsdf.device)
        spot_res = self.spec.max_spot_logit * torch.tanh(self.spot_head(d1))
        cond_logits = (-tsdf / beta) + spot_res
        cond_prob = torch.sigmoid(cond_logits) * candidate_mask

        # Couple spatial readiness and masked detached drift from active band so padding & dormant frames stay isolated
        neg_tsdf_nb = torch.where(
            candidate_mask > 0.5,
            -tsdf.detach(),
            torch.full_like(tsdf, -self.spec.tsdf_tau),
        )
        max_readiness = neg_tsdf_nb.amax(dim=(-2, -1))
        mean_readiness = (neg_tsdf_nb * candidate_mask).sum(dim=(-2, -1)) / candidate_mask.sum(
            dim=(-2, -1)
        ).clamp_min(1.0)
        active_band = ((current_mask > 0.5) | (candidate_mask > 0.5)).to(dtype=b.dtype)
        band_b = functional.adaptive_max_pool2d(active_band, b.shape[-2:])
        b_pool = (b.detach() * band_b).sum(dim=(-2, -1)) / band_b.sum(dim=(-2, -1)).clamp_min(1.0)
        hurdle_parts = [b_pool, max_readiness, mean_readiness]
        if self.spec.weather_horizon_dim > 0:
            exp_wh = n_h_in * int(self.spec.weather_horizon_dim)
            if weather_horizon is None:
                wh = torch.zeros((features.shape[0], exp_wh), device=b.device, dtype=b.dtype)
            else:
                wh = weather_horizon.reshape(features.shape[0], -1).to(
                    device=b.device, dtype=b.dtype
                )
                if wh.shape[1] != exp_wh:
                    raise ValueError(
                        f"Expected weather_horizon flattened dim {exp_wh}, got {wh.shape[1]}"
                    )
            if eff_ctrl == "constant":
                wh = apply_physics_control(
                    wh, "constant", seed=control_seed + 53, neutral_constant=neutral_constant_ctrl
                )
            elif eff_ctrl == "shuffled":
                if wh.shape[0] > 1:
                    wh = apply_physics_control(wh, "shuffled", seed=control_seed + 53)
                else:
                    wh = torch.zeros_like(wh)
            if keep_sample is not None:
                wh = wh * keep_sample.view(features.shape[0], 1).to(dtype=wh.dtype)
            if self.wh_gate is not None:
                wh = wh * torch.tanh(self.wh_gate).to(dtype=wh.dtype, device=wh.device)
            hurdle_parts.append(wh)
        hurdle_logits = self.hurdle_mlp(torch.cat(hurdle_parts, dim=1))
        p_active = torch.sigmoid(hurdle_logits)
        marginal_prob = p_active.unsqueeze(-1).unsqueeze(-1) * cond_prob

        out: dict[str, torch.Tensor] = {
            "tsdf": tsdf,
            "cond_logits": cond_logits,
            "cond_prob": cond_prob,
            "hurdle_logits": hurdle_logits,
            "p_active": p_active,
            "marginal_prob": marginal_prob,
            "aux_reg": aux_reg,
        }
        out.update(pde_aux)
        return out


class HJNarrowBandNet(RandersHurdleNBNet):
    """Randers-Hurdle NBNet powered by DifferentiableHuygensLevelSet (up to 80:1 anisotropy)."""

    _drift_prior_sign: float = 1.0

    def __init__(
        self,
        spec: RHNBNetSpec = RHNBNetSpec(),
        *,
        max_speed: float = 6.0,
        init_speed: float = 2.0,
        min_back_ratio: float = 0.0125,
        max_lb_ratio: float = 5.0,
        cfl: float = 0.48,
        max_substeps_per_interval: int = 16,
    ) -> None:
        super().__init__(spec)
        del self.eikonal
        self.huygens = DifferentiableHuygensLevelSet(
            dx=spec.eikonal_dx,
            max_speed=max_speed,
            init_speed=init_speed,
            min_back_ratio=min_back_ratio,
            max_lb_ratio=max_lb_ratio,
            cfl=cfl,
            max_substeps_per_interval=max_substeps_per_interval,
            tsdf_tau=spec.tsdf_tau,
        )

    def _propagate_pde(
        self,
        raw_params: torch.Tensor,
        current_mask: torch.Tensor,
        horizons: tuple[float, ...] | torch.Tensor,
        *,
        burnable_fraction: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not isinstance(horizons, torch.Tensor):
            hj_out = self.huygens(
                raw_params,
                current_mask,
                horizons=horizons,
                burnable_fraction=burnable_fraction,
            )
            return hj_out["tsdf"], {
                "r_head": hj_out["r_head"],
                "r_back": hj_out["r_back"],
                "r_flank": hj_out["r_flank"],
            }

        # Support per-sample irregular continuous leads [B, 1] without collapsing batch to dt_h[0]
        r_head, r_back, r_flank, ex, ey = self.huygens.projection(
            raw_params, burnable_fraction=burnable_fraction
        )
        phi_0 = seed_mask_to_sdf(
            current_mask, dx=self.huygens.dx, band_iters=32, inner_band_iters=8
        ).to(dtype=r_head.dtype)
        h_2d = horizons.reshape(raw_params.shape[0], -1)
        if h_2d.shape[1] != 1:
            return self.huygens(
                raw_params,
                current_mask,
                horizons=tuple(float(v) for v in h_2d[0].tolist()),
                burnable_fraction=burnable_fraction,
            )["tsdf"], {"r_head": r_head, "r_back": r_back, "r_flank": r_flank}

        tsdf_rows: list[torch.Tensor] = [
            torch.empty(0, device=raw_params.device)
        ] * raw_params.shape[0]
        dt_vals = [round(float(v), 5) for v in h_2d[:, 0].tolist()]
        groups: dict[float, list[int]] = {}
        for idx, dt_v in enumerate(dt_vals):
            groups.setdefault(dt_v, []).append(idx)
        for dt_v, idxs in groups.items():
            tsdf_g = propagate_huygens_levelset(
                phi_0[idxs],
                r_head[idxs],
                r_back[idxs],
                r_flank[idxs],
                ex[idxs],
                ey[idxs],
                horizons=(max(0.05, float(dt_v)),),
                dx=self.huygens.dx,
                cfl=self.huygens.cfl,
                max_substeps_per_interval=self.huygens.max_substeps_per_interval,
                tau=self.huygens.tsdf_tau,
            )
            for pos, orig_i in enumerate(idxs):
                tsdf_rows[orig_i] = tsdf_g[pos]
        return torch.stack(tsdf_rows, dim=0), {
            "r_head": r_head,
            "r_back": r_back,
            "r_flank": r_flank,
        }


def soft_lovasz_hinge(
    logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Lovasz-hinge binary IoU surrogate on valid narrow-band pixels per batch slice."""
    flat_logits = logits[mask]
    flat_labels = labels[mask]
    if flat_logits.numel() == 0:
        return logits.sum() * 0.0
    signs = 2.0 * flat_labels - 1.0
    errors = 1.0 - flat_logits * signs
    errors_sorted, perm = torch.sort(errors, descending=True)
    gt_sorted = flat_labels[perm]
    total_pos = gt_sorted.sum()
    inter = total_pos - gt_sorted.cumsum(0)
    union = total_pos + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - inter / union.clamp_min(1.0)
    if jaccard.numel() > 1:
        jaccard = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
    return torch.dot(functional.relu(errors_sorted), jaccard)


class DecoupledRandersHurdleLoss(nn.Module):
    """End-to-end decoupled hurdle + conditional Focal-Tversky + TSDF + Lovasz loss.

    Guarantees that dormant frames (target_growth_area == 0) ONLY supervise the
    reactivation hurdle p_act and detached marginal probabilities, never sending
    velocity-crushing gradients into the Randers-Finsler Eikonal solver (G, b).
    """

    def __init__(
        self,
        *,
        tversky_alpha: float = 0.40,
        tversky_beta: float = 0.60,
        tversky_gamma: float = 1.5,
        w_hurdle: float = 0.35,
        w_tversky: float = 1.0,
        w_tsdf: float = 0.25,
        w_lovasz: float = 0.25,
        w_marginal_bce: float = 0.65,
        hurdle_pos_weight: float = 1.4,
        w_upwind: float = 0.0,
    ) -> None:
        super().__init__()
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.tversky_gamma = tversky_gamma
        self.w_hurdle = w_hurdle
        self.w_tversky = w_tversky
        self.w_tsdf = w_tsdf
        self.w_lovasz = w_lovasz
        self.w_marginal_bce = w_marginal_bce
        self.hurdle_pos_weight = float(hurdle_pos_weight)
        self.w_upwind = float(w_upwind)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target_growth_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        target_tsdf: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        wind_xy: torch.Tensor | None = None,
        slope_xy: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and decoupled components."""
        cond_logits = outputs["cond_logits"]
        cond_prob = outputs["cond_prob"]
        tsdf = outputs.get("tsdf")
        hurdle_logits = outputs["hurdle_logits"]
        p_active = outputs["p_active"]

        if target_growth_mask.shape != cond_logits.shape:
            raise ValueError(
                f"Expected target_growth_mask shape {tuple(cond_logits.shape)}, got {tuple(target_growth_mask.shape)}"
            )

        target_pos = (target_growth_mask * candidate_mask).clamp(0.0, 1.0)
        area_per_horizon = target_pos.sum(dim=(-2, -1))  # [B, K]
        is_active = area_per_horizon > 0.0  # [B, K]
        is_active_f = is_active.to(dtype=hurdle_logits.dtype)

        # 1. Focal loss on origin-horizon reactivation gate (pos-weighted to prevent zero collapse)
        pos_w = torch.tensor(
            self.hurdle_pos_weight,
            device=hurdle_logits.device,
            dtype=hurdle_logits.dtype,
        )
        h_bce = functional.binary_cross_entropy_with_logits(
            hurdle_logits, is_active_f, reduction="none", pos_weight=pos_w
        )
        pt = torch.where(is_active, p_active, 1.0 - p_active)
        hurdle_loss_map = ((1.0 - pt).pow(2.0)) * h_bce
        if sample_weights is not None:
            w_view = sample_weights.view(-1, 1).to(dtype=hurdle_loss_map.dtype)
            hurdle_loss = (hurdle_loss_map * w_view).mean()
        else:
            hurdle_loss = hurdle_loss_map.mean()

        # 2. Conditional spatial loss restricted strictly to ACTIVE origin-horizon pairs
        active_mask_4d = is_active.unsqueeze(-1).unsqueeze(-1) & (candidate_mask > 0.5)
        active_count = is_active_f.sum().clamp_min(1.0)

        tp = (cond_prob * target_pos * candidate_mask).sum(dim=(-2, -1))
        fp = (cond_prob * (1.0 - target_pos) * candidate_mask).sum(dim=(-2, -1))
        fn = ((1.0 - cond_prob) * target_pos * candidate_mask).sum(dim=(-2, -1))
        tversky = (tp + 1e-4) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1e-4)
        ftversky_map = torch.pow(1.0 - tversky, self.tversky_gamma)
        tversky_loss = (ftversky_map * is_active_f).sum() / active_count

        if tsdf is not None and target_tsdf is not None:
            act_f = active_mask_4d.to(dtype=tsdf.dtype)
            tsdf_loss = (
                functional.smooth_l1_loss(tsdf, target_tsdf, reduction="none") * act_f
            ).sum() / act_f.sum().clamp_min(1.0)
        else:
            tsdf_loss = cond_logits.sum() * 0.0

        num_h = cond_logits.shape[1]
        lovasz_terms = [
            soft_lovasz_hinge(cond_logits[:, h], target_pos[:, h], active_mask_4d[:, h])
            for h in range(num_h)
        ]
        lovasz_loss = torch.stack(lovasz_terms).mean()

        # 3. Marginal calibration: pooled Focal-Tversky (active) + quadratic FP penalty (dormant)
        #    Detaches cond_prob on dormant slices so velocity tensors (G, b) stay isolated.
        cond_for_marginal = torch.where(
            is_active.unsqueeze(-1).unsqueeze(-1),
            cond_prob,
            cond_prob.detach(),
        )
        marginal = (p_active.unsqueeze(-1).unsqueeze(-1) * cond_for_marginal).clamp(
            1e-6, 1.0 - 1e-6
        )
        # Decouple p_active from pooled active Focal-Tversky so weak 1-5 px active fires
        # never suffer gradient sign reversal pushing them toward dormant (dL/dh > 0).
        marginal_act = (p_active.detach().unsqueeze(-1).unsqueeze(-1) * cond_for_marginal).clamp(
            1e-6, 1.0 - 1e-6
        )
        cand_bool = candidate_mask[:, 0] > 0.5
        with torch.amp.autocast(marginal.device.type, enabled=False):
            marg_f = marginal.float()
            marg_act_f = marginal_act.float()
            tgt_f = target_pos.float()
            is_act_float = is_active.float()
            m_act_losses = []
            has_act_terms = []
            for h in range(num_h):
                act_h = (is_active[:, h].unsqueeze(-1).unsqueeze(-1) & cand_bool).float()
                m_h = marg_act_f[:, h]
                t_h = tgt_f[:, h]
                tp_h = (m_h * t_h * act_h).sum()
                fp_h = (m_h * (1.0 - t_h) * act_h).sum()
                fn_h = ((1.0 - m_h) * t_h * act_h).sum()
                m_tv_h = (tp_h + 1e-4) / (
                    tp_h + self.tversky_alpha * fp_h + self.tversky_beta * fn_h + 1e-4
                )
                has_act_h = is_act_float[:, h].sum().clamp_max(1.0)
                m_act_losses.append(torch.pow(1.0 - m_tv_h, self.tversky_gamma) * has_act_h)
                has_act_terms.append(has_act_h)
            has_act_sum = torch.stack(has_act_terms).sum().clamp_min(1.0)
            m_act_loss = torch.stack(m_act_losses).sum() / has_act_sum

            dorm_f = ((~is_active).unsqueeze(-1).unsqueeze(-1) & (candidate_mask > 0.5)).float()
            dorm_fp = (marg_f.pow(2.0) * dorm_f).sum() / dorm_f.sum().clamp_min(1.0)
            m_bce = m_act_loss + 0.5 * dorm_fp

            b_vec = outputs.get("b_vec")
            if self.w_upwind > 0.0 and b_vec is not None and wind_xy is not None:
                b_f = b_vec.float()
                w_f = wind_xy.float()
                forcing = w_f if slope_xy is None else (w_f + 0.4 * slope_xy.float())
                f_norm = torch.sqrt((forcing * forcing).sum(dim=1, keepdim=True) + 1e-6)
                b_norm = torch.sqrt((b_f * b_f).sum(dim=1, keepdim=True) + 1e-6)
                cos_align = ((-b_f * forcing).sum(dim=1, keepdim=True)) / (b_norm * f_norm + 1e-6)
                active_any = (is_active.any(dim=1)).view(-1, 1, 1, 1).float()
                has_force = (f_norm > 0.1).float() * candidate_mask.float() * active_any
                upwind_loss = (
                    functional.relu(0.15 - cos_align) * has_force
                ).sum() / has_force.sum().clamp_min(1.0)
            else:
                upwind_loss = m_bce.new_zeros(())

        aux_reg = outputs.get("aux_reg", cond_logits.new_zeros(()))
        total = (
            self.w_hurdle * hurdle_loss
            + self.w_tversky * tversky_loss
            + self.w_tsdf * tsdf_loss
            + self.w_lovasz * lovasz_loss
            + self.w_marginal_bce * m_bce
            + self.w_upwind * upwind_loss
            + aux_reg.to(dtype=cond_logits.dtype)
        )
        return {
            "total": total,
            "hurdle_focal": hurdle_loss,
            "cond_tversky": tversky_loss,
            "cond_tsdf": tsdf_loss,
            "cond_lovasz": lovasz_loss,
            "marginal_bce": m_bce,
            "upwind_loss": upwind_loss,
        }


__all__ = [
    "DecoupledRandersHurdleLoss",
    "HJNarrowBandNet",
    "RHNBNetSpec",
    "RandersHurdleNBNet",
    "soft_lovasz_hinge",
]
