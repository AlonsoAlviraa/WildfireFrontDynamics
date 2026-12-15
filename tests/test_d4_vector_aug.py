"""Equivariance tests for vector-synchronized D4 dihedral augmentation and TTA."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from wildfire_front.ml.d4_vector_aug import (
    WSTS_VECTOR_CHANNEL_PAIRS,
    invert_spatial_d4,
    predict_with_d4_tta,
    transform_sincos_channels_d4,
)
from wildfire_front.ml.physics_attention import ShearletSpectralResidualBlock
from wildfire_front.ml.physics_controls import apply_physics_control


def test_d4_vector_dot_product_invariance_4d_and_5d() -> None:
    y, x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 16, dtype=torch.float64),
        torch.linspace(-1.0, 1.0, 16, dtype=torch.float64),
        indexing="ij",
    )
    img = torch.zeros(2, 43, 16, 16, dtype=torch.float64)
    img[:, 39] = torch.exp(-((x - 0.25) ** 2 * 3.0 + (y + 0.15) ** 2 * 5.0))
    img[:, 7], img[:, 40] = torch.sin(torch.tensor(0.7)), torch.cos(torch.tensor(0.7))
    img[:, 13], img[:, 41] = torch.sin(torch.tensor(2.1)), torch.cos(torch.tensor(2.1))
    img[:, 35], img[:, 42] = torch.sin(torch.tensor(-1.3)), torch.cos(torch.tensor(-1.3))

    gy0, gx0 = torch.gradient(img[0, 39], dim=(-2, -1))
    dot0 = img[0, 7] * gx0 - img[0, 40] * gy0

    for op_idx in range(8):
        rot = transform_sincos_channels_d4(img, WSTS_VECTOR_CHANNEL_PAIRS, op_idx)
        gy, gx = torch.gradient(rot[0, 39], dim=(-2, -1))
        dot_k = rot[0, 7] * gx - rot[0, 40] * gy
        dot_inv = invert_spatial_d4(dot_k.unsqueeze(0).unsqueeze(0), op_idx)[0, 0]
        assert float((dot_inv[4:-4, 4:-4] - dot0[4:-4, 4:-4]).abs().max()) < 1e-11

    seq = img.unsqueeze(1).repeat(1, 5, 1, 1, 1)
    for op_idx in range(8):
        rot_seq = transform_sincos_channels_d4(seq, WSTS_VECTOR_CHANNEL_PAIRS, op_idx)
        assert rot_seq.shape == (2, 5, 43, 16, 16)
        restored = invert_spatial_d4(rot_seq[:, :, 39:40], op_idx)
        assert float((restored - seq[:, :, 39:40]).abs().max()) < 1e-12


def test_predict_with_d4_tta_equivariant_operator() -> None:
    x = torch.randn(1, 5, 43, 16, 16)
    out = predict_with_d4_tta(
        lambda t: t[:, -1, 39:40],
        x,
        WSTS_VECTOR_CHANNEL_PAIRS,
        num_views=8,
    )
    assert torch.allclose(out, x[:, -1, 39:40], atol=1e-6)

    # num_views=2 uses (identity, hflip) and must preserve non-square spatial dimensions
    rect = torch.randn(1, 5, 43, 16, 24)
    out_rect = predict_with_d4_tta(
        lambda t: t[:, -1, 39:40],
        rect,
        WSTS_VECTOR_CHANNEL_PAIRS,
        num_views=2,
    )
    assert out_rect.shape == (1, 1, 16, 24)
    assert torch.allclose(out_rect, rect[:, -1, 39:40], atol=1e-6)


def test_shearlet_block_and_b1_physics_controls() -> None:
    blk = ShearletSpectralResidualBlock(8)
    # Non-power-of-two shape tests lossless padded WHT + spatial inverse 2D DCT
    z = torch.randn(2, 8, 24, 30, requires_grad=True)
    y = blk(z)
    assert y.shape == z.shape
    y.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    v1 = torch.randn(1, 2, 12, 12)
    c1 = apply_physics_control(v1, "constant", seed=7)
    assert float(c1.abs().max()) == 0.0
    s1 = apply_physics_control(v1, "shuffled", seed=7)
    assert float((s1 - v1).abs().max()) > 0.0
    # Spatial permutation at B=1 preserves pixel-wise vector norms set
    n0 = torch.sort(torch.linalg.vector_norm(v1[0], dim=0).reshape(-1)).values
    n1 = torch.sort(torch.linalg.vector_norm(s1[0], dim=0).reshape(-1)).values
    assert torch.allclose(n0, n1, atol=1e-5)
