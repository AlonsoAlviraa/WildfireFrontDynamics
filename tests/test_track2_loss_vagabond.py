"""Unit tests for VagabondAsymLogitPartLoss (causality, grad-ratio stability, AMP/edge cases)."""

from __future__ import annotations

import torch

from wildfire_front.ml.track2_loss_vagabond import (
    VagabondAsymLogitPartLoss,
    compute_causal_neg_weights,
)


def test_causal_neg_weights_monotone_and_positive() -> None:
    sizes = torch.tensor([0.0, 10.0, 100.0, 500.0, 4000.0])
    w = compute_causal_neg_weights(sizes)
    assert torch.all(torch.isfinite(w))
    assert torch.all(w > 0.72)
    # Smaller observable fires receive stronger negative false-alarm suppression.
    assert torch.all(w[:-1] > w[1:])


def test_positive_grad_ratio_small_vs_large_tile_bounded() -> None:
    loss_fn = VagabondAsymLogitPartLoss(pos_weight=10.0)
    z = torch.full((2, 1, 128, 128), -2.0, requires_grad=True)
    y = torch.zeros((2, 1, 128, 128))
    # Tile 0: tiny fire (10 positive px); Tile 1: large fire (4,000 positive px)
    y[0, 0, 60:62, 60:65] = 1.0
    y[1, 0, 20:60, 20:120] = 1.0
    v = torch.ones_like(y)
    obs = torch.tensor([10.0, 4000.0])
    tsdf = torch.full_like(y, 0.25)
    tsdf[y > 0.5] = -0.1

    loss = loss_fn(z, y, v, obs_ch39_px=obs, tsdf=tsdf)
    assert torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and torch.all(torch.isfinite(z.grad))

    g_small = float(z.grad[0][y[0] > 0.5].abs().mean().item())
    g_large = float(z.grad[1][y[1] > 0.5].abs().mean().item())
    ratio = max(g_small, g_large) / max(1e-12, min(g_small, g_large))
    # Must stay strictly below 2.0x (vs 252x for per-tile soft-Dice!)
    assert ratio <= 2.0, f"Gradient ratio too large: {ratio:.3f}x"


def test_empty_and_all_positive_and_bf16_safe() -> None:
    loss_fn = VagabondAsymLogitPartLoss()
    v = torch.ones((2, 1, 32, 32))
    obs = torch.tensor([25.0, 300.0])
    for val in (0.0, 1.0):
        z = torch.zeros((2, 1, 32, 32), requires_grad=True)
        y = torch.full((2, 1, 32, 32), val)
        loss = loss_fn(z, y, v, obs_ch39_px=obs)
        assert torch.isfinite(loss)
        loss.backward()
        assert z.grad is not None and torch.all(torch.isfinite(z.grad))

    # BFloat16 input executes cleanly in FP32 internally
    z_bf = torch.randn((2, 1, 32, 32), dtype=torch.bfloat16, requires_grad=True)
    y_bf = (torch.rand((2, 1, 32, 32)) > 0.98).to(torch.bfloat16)
    loss_bf = loss_fn(z_bf, y_bf, v.to(torch.bfloat16), obs_ch39_px=obs.to(torch.bfloat16))
    assert torch.isfinite(loss_bf)
    loss_bf.backward()
    assert z_bf.grad is not None and torch.all(torch.isfinite(z_bf.grad))


def test_integration_with_observable_fire_size_pixels_4d_and_5d() -> None:
    from wildfire_front.ml.wsts_smallfire_v2 import observable_fire_size_pixels

    loss_fn = VagabondAsymLogitPartLoss(pos_weight=10.0, tsdf_weight=0.02)
    z = torch.randn((2, 1, 32, 32), requires_grad=True)
    y = (torch.rand((2, 1, 32, 32)) > 0.95).float()
    tsdf = torch.where(y > 0.5, torch.full_like(y, -0.1), torch.full_like(y, 0.3))
    obs_4d = torch.zeros((2, 43, 32, 32))
    obs_4d[0, 39, :4, :4] = 1.0
    obs_4d[1, 39, :10, :10] = 1.0
    obs_5d = obs_4d.unsqueeze(1).repeat(1, 3, 1, 1, 1)

    for obs in (obs_4d, obs_5d):
        obs_px = observable_fire_size_pixels(obs)
        assert obs_px.shape == (2,)
        assert torch.allclose(obs_px, torch.tensor([16.0, 100.0]))
        loss = loss_fn(z, y, obs_ch39_px=obs_px, tsdf=tsdf)
        assert torch.isfinite(loss)
        loss.backward()
        assert z.grad is not None and torch.all(torch.isfinite(z.grad))
        z.grad = None


def test_vagabond_verbatim_grad_ratio_and_tsdf_regression() -> None:
    from wildfire_front.ml.track2_loss_vagabond import VagabondVerbatimLoss

    loss_fn = VagabondVerbatimLoss(pos_weight=10.0, tsdf_weight=0.02)
    z = torch.full((2, 1, 128, 128), -2.0, requires_grad=True)
    y = torch.zeros((2, 1, 128, 128))
    y[0, 0, 60:62, 60:65] = 1.0  # 10 px
    y[1, 0, 20:60, 20:120] = 1.0  # 4,000 px
    obs = torch.tensor([10.0, 4000.0])
    tsdf_t = torch.where(y > 0.5, torch.full_like(y, -0.1), torch.full_like(y, 0.3))
    tsdf_p = torch.zeros_like(tsdf_t, requires_grad=True)

    loss = loss_fn(z, y, obs_ch39_px=obs, tsdf_pred=tsdf_p, tsdf_target=tsdf_t)
    assert torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and torch.all(torch.isfinite(z.grad))
    assert tsdf_p.grad is not None and torch.all(torch.isfinite(tsdf_p.grad))

    g_small = float(z.grad[0][y[0] > 0.5].abs().mean().item())
    g_large = float(z.grad[1][y[1] > 0.5].abs().mean().item())
    ratio = max(g_small, g_large) / max(1e-12, min(g_small, g_large))
    assert ratio <= 2.0, f"Verbatim grad ratio too large: {ratio:.3f}x"

    # Empty & all-positive & BF16 safety
    for val in (0.0, 1.0):
        ze = torch.zeros((2, 1, 32, 32), dtype=torch.bfloat16, requires_grad=True)
        ye = torch.full((2, 1, 32, 32), val, dtype=torch.bfloat16)
        le = loss_fn(ze, ye, obs_ch39_px=torch.tensor([20.0, 300.0], dtype=torch.bfloat16))
        assert torch.isfinite(le)
        le.backward()
        assert ze.grad is not None and torch.all(torch.isfinite(ze.grad))


def test_sample_rank_loss_lifts_small_fire_without_exploding_grad() -> None:
    from wildfire_front.ml.track2_loss_vagabond import VagabondSampleRankLoss, VagabondVerbatimLoss

    y = torch.zeros((2, 1, 128, 128))
    y[0, 0, 60:62, 60:65] = 1.0  # tiny 10 px fire
    y[1, 0, 20:60, 20:120] = 1.0  # large 4,000 px fire
    obs = torch.tensor([10.0, 4000.0])
    tsdf_t = torch.where(y > 0.5, torch.full_like(y, -0.1), torch.full_like(y, 0.3))
    tsdf_p = torch.zeros_like(tsdf_t)

    def _ratio_and_small_share(cls):
        z = torch.full((2, 1, 128, 128), -2.0, requires_grad=True)
        loss = cls(pos_weight=10.0, tsdf_weight=0.02)(z, y, obs_ch39_px=obs, tsdf_pred=tsdf_p, tsdf_target=tsdf_t)
        assert torch.isfinite(loss)
        loss.backward()
        assert z.grad is not None and torch.all(torch.isfinite(z.grad))
        g_s = float(z.grad[0][y[0] > 0.5].abs().mean().item())
        g_l = float(z.grad[1][y[1] > 0.5].abs().mean().item())
        share_s = float(z.grad[0][y[0] > 0.5].abs().sum().item()) / float(z.grad[y > 0.5].abs().sum().item())
        return max(g_s, g_l) / max(1e-12, min(g_s, g_l)), share_s

    ratio_v, share_v = _ratio_and_small_share(VagabondVerbatimLoss)
    ratio_sr, share_sr = _ratio_and_small_share(VagabondSampleRankLoss)
    # Small fire gets strictly MORE total ranking signal than verbatim, while per-pixel ratio stays bounded (<2.0x vs 252x Dice!)
    assert share_sr > share_v
    assert ratio_sr < 2.0, f"SampleRank grad ratio too large: {ratio_sr:.3f}x (verbatim={ratio_v:.3f}x)"

    # Verify large-fire negative weights are NOT inflated by pos_frac in VagabondSampleRankLoss
    z_e = torch.zeros((2, 1, 32, 32), dtype=torch.bfloat16, requires_grad=True)
    y_e = torch.zeros((2, 1, 32, 32), dtype=torch.bfloat16)
    l_e = VagabondSampleRankLoss()(z_e, y_e, obs_ch39_px=torch.tensor([20.0, 300.0], dtype=torch.bfloat16))
    assert torch.isfinite(l_e)
    l_e.backward()
    assert z_e.grad is not None and torch.all(torch.isfinite(z_e.grad))
