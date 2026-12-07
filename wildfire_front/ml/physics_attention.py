"""Auditable directional physics modules: WCAB/SCAB, dual-stream fire gating, and Shearlet residuals.

Implements:
- DirectionalAttentionBias (WCAB / SCAB from Esparza et al., Sep 2026, arXiv:2609.17763):
  injects additive pre-softmax attention logits b_ij = a_i . [r(j) - r(i)] aligned with
  wind and terrain upslope vectors using exact image-coordinate projection (vx=sin, vy=-cos).
- FireConditionedDualStreamGate (arXiv:2609.17763): cleanly separates active-front
  dynamics from static background features.
- ShearletSpectralResidualBlock (Meco et al., Sep 2026, arXiv:2606.14071): compact
  3-branch orthogonal/directional transform block combining 2D fast Walsh-Hadamard (WHT),
  2D DCT spectral gating, and cone-adapted directional Shearlet kernels.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as functional

_DCT_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_FREQ_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _haar_wht_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Normalized 1D Walsh-Hadamard transform along power-of-two dimension `dim`."""
    length = x.shape[dim]
    if length & (length - 1) != 0:
        raise ValueError(f"WHT requires power-of-two length, got {length}")
    work = x.movedim(dim, -1)
    h = 1
    out = work
    while h < length:
        pairs = out.reshape(*out.shape[:-1], length // (2 * h), 2, h)
        a = pairs[..., 0, :]
        b = pairs[..., 1, :]
        out = torch.cat((a + b, a - b), dim=-1).reshape_as(work)
        h *= 2
    out = out / math.sqrt(float(length))
    return out.movedim(-1, dim)


def fast_wht_2d(x: torch.Tensor) -> torch.Tensor:
    """2D orthogonal Fast Walsh-Hadamard Transform, padding spatial dims to next power of 2."""
    _, _, height, width = x.shape
    pad_h = (1 << (height - 1).bit_length()) - height if height > 0 else 0
    pad_w = (1 << (width - 1).bit_length()) - width if width > 0 else 0
    work = functional.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x
    out = _haar_wht_1d(_haar_wht_1d(work, dim=-1), dim=-2)
    return out[:, :, :height, :width]


def fast_wht_2d_padded(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad to next power-of-two before 2D WHT and return original `(H, W)` for lossless inverse."""
    _, _, height, width = x.shape
    pad_h = (1 << (height - 1).bit_length()) - height if height > 0 else 0
    pad_w = (1 << (width - 1).bit_length()) - width if width > 0 else 0
    work = functional.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x
    return _haar_wht_1d(_haar_wht_1d(work, dim=-1), dim=-2), (height, width)


def _dct_ortho_matrix(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (size, str(device), dtype)
    cached = _DCT_CACHE.get(key)
    if cached is not None:
        return cached
    k = torch.arange(size, device=device, dtype=dtype).unsqueeze(1)
    n = torch.arange(size, device=device, dtype=dtype).unsqueeze(0)
    mat = torch.cos(math.pi * (n + 0.5) * k / float(size))
    mat[0, :] *= math.sqrt(1.0 / float(size))
    if size > 1:
        mat[1:, :] *= math.sqrt(2.0 / float(size))
    if len(_DCT_CACHE) >= 64:
        _DCT_CACHE.clear()
    _DCT_CACHE[key] = mat.detach()
    return _DCT_CACHE[key]


def fast_dct_2d(x: torch.Tensor) -> torch.Tensor:
    """Normalized 2D Type-II Discrete Cosine Transform along (H, W)."""
    _, _, height, width = x.shape
    ch = _dct_ortho_matrix(height, x.device, x.dtype)
    cw = _dct_ortho_matrix(width, x.device, x.dtype)
    return torch.einsum("ih,bchw,jw->bcij", ch, x, cw)


def fast_idct_2d(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal inverse 2D Discrete Cosine Transform returning spatial domain [B, C, H, W]."""
    _, _, height, width = x.shape
    ch = _dct_ortho_matrix(height, x.device, x.dtype)
    cw = _dct_ortho_matrix(width, x.device, x.dtype)
    return torch.einsum("ih,bcij,jw->bchw", ch.t(), x, cw.t())


def build_cone_shearlet_bank(
    num_orientations: int = 8,
    kernel_size: int = 7,
) -> torch.Tensor:
    """Construct zero-mean cone-adapted oriented Gabor-Shearlet bandpass kernels [K, 1, k, k]."""
    if kernel_size % 2 == 0 or kernel_size < 3:
        raise ValueError("kernel_size must be an odd integer >= 3")
    half = kernel_size // 2
    coords = torch.linspace(-float(half), float(half), kernel_size)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")

    kernels = []
    sigma_long = max(1.5, float(kernel_size) / 3.0)
    sigma_short = max(0.75, float(kernel_size) / 7.0)
    freq = math.pi / max(2.0, float(kernel_size) / 3.0)
    for idx in range(num_orientations):
        theta = math.pi * float(idx) / float(num_orientations)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        u = gx * cos_t + gy * sin_t
        v = -gx * sin_t + gy * cos_t
        envelope = torch.exp(-0.5 * ((u / sigma_long) ** 2 + (v / sigma_short) ** 2))
        carrier = torch.sin(freq * v)
        kern = envelope * carrier
        kern = kern - kern.mean()
        norm = kern.abs().sum().clamp_min(1e-6)
        kernels.append((kern / norm).unsqueeze(0))
    return torch.stack(kernels, dim=0)


class DirectionalAttentionBias(nn.Module):
    """Wind/Slope-Conditioned Local Attention Bias (WCAB / SCAB).

    For every pixel i and local window neighbor j in (2R+1)x(2R+1), computes
    directional affinity a_i . (r(j) - r(i)) where a_i is the normalized (vx, vy)
    field derived from (sin, cos) channels via (vx = sin, vy = -cos), modulates
    value vectors via softmax attention over the local displacement neighborhood,
    and adds the zero-initialized residual back to the feature map.
    """

    def __init__(
        self,
        channels: int,
        *,
        radius: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        if radius < 1:
            raise ValueError("radius must be >= 1")
        self.channels = channels
        self.radius = radius
        self.kernel_size = 2 * radius + 1
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        # Learnable head-wise physics bias strength, non-zero init so directional gradients flow to out_proj from step 0
        self.dir_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), 0.5))

        offs = torch.arange(-radius, radius + 1, dtype=torch.float32)
        dy, dx = torch.meshgrid(offs, offs, indexing="ij")
        # Relative displacement r(j) - r(i) in (x, y) coordinates: [K*K, 2]
        rel = torch.stack((dx.reshape(-1), dy.reshape(-1)), dim=-1)
        rel_norm = torch.linalg.vector_norm(rel, dim=-1, keepdim=True).clamp_min(1.0)
        self.register_buffer("rel_unit", (rel / rel_norm).t().contiguous(), persistent=False)

    def forward(self, features: torch.Tensor, dir_vec_xy: torch.Tensor) -> torch.Tensor:
        """Apply directional wind/slope attention bias over local windows.

        Args:
            features: [B, C, H, W] feature map.
            dir_vec_xy: [B, 2, H, W] image-space (vx, vy) direction vector field.
        """
        batch, channels, height, width = features.shape
        kk = self.kernel_size * self.kernel_size
        q = self.q_proj(features).reshape(batch, self.num_heads, self.head_dim, height * width)
        k = self.k_proj(features)
        v = self.v_proj(features)

        k_win = functional.unfold(k, kernel_size=self.kernel_size, padding=self.radius)
        v_win = functional.unfold(v, kernel_size=self.kernel_size, padding=self.radius)
        k_win = k_win.reshape(batch, self.num_heads, self.head_dim, kk, height * width)
        v_win = v_win.reshape(batch, self.num_heads, self.head_dim, kk, height * width)

        with torch.amp.autocast(features.device.type, enabled=False):
            q_f = q.float()
            k_f = k_win.float()
            qk = torch.einsum("bhdn,bhdkn->bhkn", q_f, k_f) / math.sqrt(float(self.head_dim))
            dir_flat = dir_vec_xy.reshape(batch, 2, height * width).float()
            rel_unit = self.rel_unit.float()  # [2, K*K]
            assert isinstance(rel_unit, torch.Tensor)
            align = torch.einsum("bdn,dk->bkn", dir_flat, rel_unit).unsqueeze(1)
            logits = qk + self.dir_scale.float() * align
            attn = torch.softmax(logits, dim=2).to(dtype=v_win.dtype)

        agg = torch.einsum("bhkn,bhdkn->bhdn", attn, v_win).reshape(batch, channels, height, width)
        return features + self.out_proj(agg)


class FireConditionedDualStreamGate(nn.Module):
    """Dual-stream gating isolating active-front propagation pixels from static background."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.front_conv = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )
        self.bg_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )
        self.gate = nn.Conv2d(channels * 2 + 1, channels, kernel_size=1)
        if self.gate.bias is not None:
            nn.init.zeros_(self.gate.bias)

    def forward(self, features: torch.Tensor, active_fire_mask: torch.Tensor) -> torch.Tensor:
        if active_fire_mask.ndim != 4 or active_fire_mask.shape[1] != 1:
            raise ValueError("active_fire_mask must have shape [B, 1, H, W]")
        front = self.front_conv(torch.cat((features, active_fire_mask), dim=1))
        bg = self.bg_conv(features)
        alpha = torch.sigmoid(self.gate(torch.cat((front, bg, active_fire_mask), dim=1)))
        return alpha * front + (1.0 - alpha) * bg


class ShearletSpectralResidualBlock(nn.Module):
    """Lightweight 3-branch spectral + cone-Shearlet directional residual block (~250k params)."""

    def __init__(
        self,
        channels: int,
        *,
        num_orientations: int = 8,
        shearlet_kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )
        # Isotropic radial/frequency gains (2D: low- vs high-frequency modulation preserving D4 invariance)
        self.wht_band_gain = nn.Parameter(torch.ones(1, channels, 2))  # [low, high]
        self.dct_band_gain = nn.Parameter(torch.ones(1, channels, 2))  # [low, high]
        self.register_buffer(
            "shearlet_bank",
            build_cone_shearlet_bank(num_orientations=num_orientations, kernel_size=shearlet_kernel_size),
            persistent=False,
        )
        self.shear_pad = shearlet_kernel_size // 2
        self.num_orientations = num_orientations
        self.spectral_fuse = nn.Sequential(
            nn.Conv2d(channels * (2 + num_orientations), channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        # Zero-init residual projection so initial network remains well-conditioned
        self.out_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def _frequency_mask(
        height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Radial frequency coordinate r in [0, 1] invariant under spatial axis swaps & flips."""
        key = (height, width, str(device), dtype)
        cached = _FREQ_CACHE.get(key)
        if cached is not None:
            return cached
        fh = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
        fw = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
        r2 = fh[:, None] ** 2 + fw[None, :] ** 2
        mask = torch.clamp(r2 / 2.0, 0.0, 1.0).unsqueeze(0).unsqueeze(0).detach()  # [1, 1, H, W]
        if len(_FREQ_CACHE) >= 64:
            _FREQ_CACHE.clear()
        _FREQ_CACHE[key] = mask
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_feat = self.local(x)
        batch, channels, height, width = local_feat.shape
        with torch.amp.autocast(x.device.type, enabled=False):
            x_f = local_feat.float()
            # Lossless padded WHT bandpass -> inverse WHT -> crop back to spatial (H, W)
            wht_spec, (h0, w0) = fast_wht_2d_padded(x_f)
            wht_r = self._frequency_mask(wht_spec.shape[-2], wht_spec.shape[-1], x.device, torch.float32)
            w_gain = (1.0 - wht_r) * self.wht_band_gain[:, :, :1].unsqueeze(-1) + wht_r * self.wht_band_gain[:, :, 1:].unsqueeze(-1)
            wht_back = _haar_wht_1d(_haar_wht_1d(wht_spec * w_gain, dim=-1), dim=-2)[:, :, :h0, :w0]

            # Spectral DCT bandpass -> inverse 2D DCT back to spatial coordinates (translation/D4 safe)
            dct_spec = fast_dct_2d(x_f)
            dct_r = self._frequency_mask(height, width, x.device, torch.float32)
            d_gain = (1.0 - dct_r) * self.dct_band_gain[:, :, :1].unsqueeze(-1) + dct_r * self.dct_band_gain[:, :, 1:].unsqueeze(-1)
            dct_spatial = fast_idct_2d(dct_spec * d_gain)

            bank = self.shearlet_bank.to(device=x.device, dtype=torch.float32)
            assert isinstance(bank, torch.Tensor)
            weights = bank.repeat(channels, 1, 1, 1)
            shear_resp = functional.conv2d(
                x_f,
                weights,
                padding=self.shear_pad,
                groups=channels,
            ).reshape(batch, channels * self.num_orientations, height, width)

        fused = self.spectral_fuse(
            torch.cat((wht_back, dct_spatial, shear_resp), dim=1).to(dtype=x.dtype)
        )
        return x + self.out_scale.to(dtype=x.dtype) * fused


__all__ = [
    "DirectionalAttentionBias",
    "FireConditionedDualStreamGate",
    "ShearletSpectralResidualBlock",
    "build_cone_shearlet_bank",
    "fast_dct_2d",
    "fast_idct_2d",
    "fast_wht_2d",
    "fast_wht_2d_padded",
]
