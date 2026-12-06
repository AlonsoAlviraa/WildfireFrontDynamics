"""Vector-synchronized D4 dihedral symmetry augmentation and test-time augmentation.

Rotates/reflects spatial wildfire grids (4D [B, C, H, W] or 5D [B, T, C, H, W])
AND synchronously transforms paired (sin, cos) directional channels (wind direction,
terrain aspect, forecast wind) under the exact 2D orthogonal Jacobian R_k in O(2)
using the project image-coordinate vector convention:

    vx = sin(theta),   vy = -cos(theta)

Matching `wildfire_front/ml/wsts_terrain_wind_transport.py` and
`wildfire_front/ml/wsts_circular.py` (`WSTS_VECTOR_CHANNEL_PAIRS`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

# Native WSTS 43-channel (sine_channel, cosine_channel) pairs:
# (7, 40) = observed wind direction, (13, 41) = terrain aspect, (35, 42) = forecast wind
WSTS_VECTOR_CHANNEL_PAIRS: tuple[tuple[int, int], ...] = (
    (7, 40),
    (13, 41),
    (35, 42),
)


def _apply_spatial_d4(tensor: torch.Tensor, op_idx: int) -> torch.Tensor:
    """Apply dihedral group element op_idx in 0..7 along last two dimensions (H, W).

    Elements:
        0..3: k = op_idx * 90 deg counter-clockwise rotation (torch.rot90(..., k, (-2, -1)))
        4..7: horizontal flip (dim=-1) FOLLOWED by (op_idx - 4) * 90 deg CCW rotation.
    """
    if not 0 <= op_idx < 8:
        raise ValueError(f"op_idx must be in 0..7, got {op_idx}")
    work = torch.flip(tensor, dims=(-1,)) if op_idx >= 4 else tensor
    rot_k = op_idx % 4
    if rot_k:
        work = torch.rot90(work, k=rot_k, dims=(-2, -1))
    return work


def _invert_spatial_d4(tensor: torch.Tensor, op_idx: int) -> torch.Tensor:
    """Exact inverse of `_apply_spatial_d4`."""
    if not 0 <= op_idx < 8:
        raise ValueError(f"op_idx must be in 0..7, got {op_idx}")
    rot_k = op_idx % 4
    work = torch.rot90(tensor, k=(4 - rot_k) % 4, dims=(-2, -1)) if rot_k else tensor
    if op_idx >= 4:
        work = torch.flip(work, dims=(-1,))
    return work


def _d4_vector_matrix_xy(op_idx: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return 2x2 orthogonal Jacobian R_k mapping (vx, vy) -> (vx', vy') for op_idx in 0..7.

    Derivation in image coordinates (+x right, +y down, rot90 CCW in matrix coords
    maps old (y, x) to new (W-1-x, y)):
        dx_new = dy_old,  dy_new = -dx_old   =>  R_rot90 = [[0, 1], [-1, 0]]
        horizontal flip: dx_new = -dx_old, dy_new = dy_old  =>  F_x = [[-1, 0], [0, 1]].
    """
    if not 0 <= op_idx < 8:
        raise ValueError(f"op_idx must be in 0..7, got {op_idx}")
    mat = (
        torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=dtype, device=device)
        if op_idx >= 4
        else torch.eye(2, dtype=dtype, device=device)
    )
    rot = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=dtype, device=device)
    for _ in range(op_idx % 4):
        mat = rot @ mat
    return mat


def transform_sincos_channels_d4(
    tensor: torch.Tensor,
    vector_pairs: Sequence[tuple[int, int]],
    op_idx: int,
    *,
    channel_dim: int = -3,
) -> torch.Tensor:
    """Apply D4 spatial transform AND exact O(2) vector transform to (sin, cos) channel pairs."""
    if tensor.ndim not in (4, 5):
        raise ValueError(f"Expected 4D [B,C,H,W] or 5D [B,T,C,H,W] tensor, got {tuple(tensor.shape)}")
    norm_cdim = channel_dim if channel_dim >= 0 else tensor.ndim + channel_dim
    num_channels = tensor.shape[norm_cdim]
    for s_ch, c_ch in vector_pairs:
        if not (0 <= s_ch < num_channels and 0 <= c_ch < num_channels) or s_ch == c_ch:
            raise ValueError(f"Invalid (sin, cos) pair ({s_ch}, {c_ch}) for {num_channels} channels")

    if op_idx == 0 and not vector_pairs:
        return tensor
    if op_idx == 0:
        return tensor
    out = _apply_spatial_d4(tensor, op_idx).clone()

    rmat = _d4_vector_matrix_xy(op_idx, dtype=out.dtype, device=out.device)
    for s_ch, c_ch in vector_pairs:
        sin_part = out.select(norm_cdim, s_ch)
        cos_part = out.select(norm_cdim, c_ch)
        # Image-coord vector: vx = sin, vy = -cos
        vx_new = rmat[0, 0] * sin_part + rmat[0, 1] * (-cos_part)
        vy_new = rmat[1, 0] * sin_part + rmat[1, 1] * (-cos_part)
        # Invert vx = sin', vy = -cos' -> sin' = vx_new, cos' = -vy_new
        out.select(norm_cdim, s_ch).copy_(vx_new)
        out.select(norm_cdim, c_ch).copy_(-vy_new)
    return out


def invert_spatial_d4(tensor: torch.Tensor, op_idx: int) -> torch.Tensor:
    """Invert spatial D4 symmetry on output logits/probabilities [..., H, W]."""
    return _invert_spatial_d4(tensor, op_idx)


def predict_with_d4_tta(
    predict_fn: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    vector_pairs: Sequence[tuple[int, int]],
    *,
    num_views: int = 8,
    channel_dim: int = -3,
) -> torch.Tensor:
    """Average spatial predictions over `num_views` (1, 2, 4, or 8) vector-consistent D4 symmetries."""
    ops_by_views: dict[int, tuple[int, ...]] = {
        1: (0,),
        2: (0, 4),
        4: (0, 1, 2, 3),
        8: tuple(range(8)),
    }
    if num_views not in ops_by_views:
        raise ValueError(f"num_views must be in {{1, 2, 4, 8}}, got {num_views}")
    acc: torch.Tensor | None = None
    for op_idx in ops_by_views[num_views]:
        aug_x = transform_sincos_channels_d4(inputs, vector_pairs, op_idx, channel_dim=channel_dim)
        pred = invert_spatial_d4(predict_fn(aug_x), op_idx)
        acc = pred if acc is None else (acc + pred)
    assert acc is not None
    return acc / float(num_views)


__all__ = [
    "WSTS_VECTOR_CHANNEL_PAIRS",
    "invert_spatial_d4",
    "predict_with_d4_tta",
    "transform_sincos_channels_d4",
]
