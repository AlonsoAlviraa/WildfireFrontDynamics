"""Pure PyTorch FireGraphNet: directed narrow-band GNN for sub-daily wildfire spread.

Inspired by Kanmani, Esparza & Mostafavi (Oct 2026, arXiv:2610.19191) without
requiring external PyTorch Geometric C++/CUDA wheel compilation on Colab.
Constructs an 8-neighbor directed graph over candidate cells in the active
narrow-band horizon Omega_nb with edge attributes explicitly encoding:
    (wind_dot_edge, signed_uphill_slope_along_edge, fuel_continuity, distance_inv)
and performs edge-conditioned message passing (GINE-style) to classify which
narrow-band candidate cells burn in the next forecast interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as functional

from wildfire_front.ml.physics_controls import ControlMode, apply_physics_control

_DIR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass(frozen=True)
class FireGraphNetSpec:
    in_channels: int = 11
    hidden_dim: int = 64
    num_layers: int = 3
    horizons: tuple[float, ...] = (1.0, 2.0, 3.0)
    control_mode: ControlMode = "none"


class _DirectedEdgeConvLayer(nn.Module):
    """Dense grid-graph edge-conditioned directed message passing over 8 compass neighbors."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update_mlp = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, hidden_dim), hidden_dim),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_attr: torch.Tensor,
        active_graph_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Propagate directed messages from neighbor u -> node v along 8 edges.

        Args:
            node_feat: [B, D, H, W]
            edge_attr: [B, 8, E, H, W] directed edge features along each incoming ray.
            active_graph_mask: [B, 1, H, W] boolean/float mask for seed + narrow-band nodes.
        """
        batch, dim, height, width = node_feat.shape
        padded = functional.pad(node_feat, (1, 1, 1, 1))
        padded_mask = functional.pad(active_graph_mask, (1, 1, 1, 1))

        # Edge weights per neighbor offset: [B, 8, H, W, D] -> [B, 8, D, H, W]
        gate = torch.sigmoid(self.edge_mlp(edge_attr.permute(0, 1, 3, 4, 2))).permute(0, 1, 4, 2, 3)

        agg = torch.zeros_like(node_feat)
        deg = torch.zeros((batch, 1, height, width), dtype=node_feat.dtype, device=node_feat.device)
        for edge_idx, (dy, dx) in enumerate(_DIR_OFFSETS):
            # Neighbor u located at (y - dy, x - dx) sends message TO v at (y, x) along +(dx, dy)
            y0 = 1 - dy
            x0 = 1 - dx
            neigh = padded[:, :, y0 : y0 + height, x0 : x0 + width]
            neigh_valid = padded_mask[:, :, y0 : y0 + height, x0 : x0 + width]
            msg = torch.relu(neigh + gate[:, edge_idx]) * neigh_valid
            agg = agg + msg
            deg = deg + neigh_valid

        agg = self.msg_proj((agg / deg.clamp_min(1.0)).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        updated = self.update_mlp(torch.cat((node_feat, agg), dim=1))
        return (node_feat + updated) * active_graph_mask


class FireGraphNet(nn.Module):
    """Directed lattice-graph GNN operating strictly over active seed + narrow band."""

    def __init__(self, spec: FireGraphNetSpec = FireGraphNetSpec()) -> None:
        super().__init__()
        self.spec = spec
        d = spec.hidden_dim
        self.node_encoder = nn.Sequential(
            nn.Conv2d(spec.in_channels + 2, d, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, d), d),
            nn.SiLU(inplace=True),
        )
        # Edge features (5): wind_dot_edge, slope_dot_edge, edge_len_inv, src_burning, src_fuel_proxy
        self.layers = nn.ModuleList(
            _DirectedEdgeConvLayer(d, edge_dim=5) for _ in range(spec.num_layers)
        )
        num_h = len(spec.horizons)
        self.node_head = nn.Conv2d(d, num_h, kernel_size=1)
        self.hurdle_head = nn.Sequential(
            nn.Linear(d, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, num_h),
        )

    def _build_edge_attributes(
        self,
        features: torch.Tensor,
        current_mask: torch.Tensor,
        wind_xy: torch.Tensor | None,
        slope_xy: torch.Tensor | None,
        seed: int,
    ) -> torch.Tensor:
        batch, _, height, width = features.shape
        device, dtype = features.device, features.dtype
        w_xy = (
            features[:, 5:7]
            if wind_xy is None and features.shape[1] >= 7
            else (
                torch.zeros((batch, 2, height, width), device=device, dtype=dtype)
                if wind_xy is None
                else wind_xy
            )
        )
        s_xy = (
            torch.zeros((batch, 2, height, width), device=device, dtype=dtype)
            if slope_xy is None
            else slope_xy
        )
        w_xy = apply_physics_control(w_xy, self.spec.control_mode, seed=seed)
        s_xy = apply_physics_control(s_xy, self.spec.control_mode, seed=seed + 19)

        padded_src_fire = functional.pad(current_mask, (1, 1, 1, 1))
        fuel_ch = (
            features[:, 0:1]
            if features.shape[1] >= 1
            else torch.ones((batch, 1, height, width), device=device, dtype=dtype)
        )
        padded_fuel = functional.pad(fuel_ch, (1, 1, 1, 1))

        edges = []
        for dy, dx in _DIR_OFFSETS:
            length = (dx * dx + dy * dy) ** 0.5
            ux, uy = float(dx) / length, float(dy) / length
            wind_dot = w_xy[:, 0:1] * ux + w_xy[:, 1:2] * uy
            slope_dot = s_xy[:, 0:1] * ux + s_xy[:, 1:2] * uy
            inv_len = torch.full((batch, 1, height, width), 1.0 / length, device=device, dtype=dtype)
            y0, x0 = 1 - dy, 1 - dx
            src_fire = padded_src_fire[:, :, y0 : y0 + height, x0 : x0 + width]
            src_fuel = padded_fuel[:, :, y0 : y0 + height, x0 : x0 + width]
            edges.append(torch.cat((wind_dot, slope_dot, inv_len, src_fire, src_fuel), dim=1))
        return torch.stack(edges, dim=1)  # [B, 8, 5, H, W]

    def forward(
        self,
        features: torch.Tensor,
        current_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        wind_xy: torch.Tensor | None = None,
        slope_xy: torch.Tensor | None = None,
        control_seed: int = 1337,
    ) -> dict[str, torch.Tensor]:
        active_graph = ((current_mask > 0.5) | (candidate_mask > 0.5)).to(dtype=features.dtype)
        node_h = self.node_encoder(torch.cat((features, current_mask, candidate_mask), dim=1))
        node_h = node_h * active_graph
        edge_attr = self._build_edge_attributes(features, current_mask, wind_xy, slope_xy, control_seed)

        for layer in self.layers:
            node_h = layer(node_h, edge_attr, active_graph)

        cond_logits = self.node_head(node_h)
        cond_prob = torch.sigmoid(cond_logits) * candidate_mask
        # Detach node_h before hurdle pooling so dormant frames cannot suppress directed graph weights
        pooled = (node_h.detach() * active_graph).sum(dim=(-2, -1)) / active_graph.sum(
            dim=(-2, -1)
        ).clamp_min(1.0)
        hurdle_logits = self.hurdle_head(pooled)
        p_active = torch.sigmoid(hurdle_logits)
        marginal_prob = p_active.unsqueeze(-1).unsqueeze(-1) * cond_prob
        return {
            "cond_logits": cond_logits,
            "cond_prob": cond_prob,
            "hurdle_logits": hurdle_logits,
            "p_active": p_active,
            "marginal_prob": marginal_prob,
        }


__all__ = ["FireGraphNet", "FireGraphNetSpec"]
