"""Causal residual temporal-attention U-Net for native WildfireSpreadTS.

This is an independently implemented, same-domain candidate inspired by the
published ResNet-encoder temporal-attention family.  It uses no external model
weights: every parameter is initialized from the approved WSTS training split.
Each of the five causally available daily observations is encoded separately;
per-pixel attention aggregates only those five encodings before a circular
decoder predicts the next-day active-fire map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as functional


def _group_count(channels: int, maximum: int = 8) -> int:
    """Choose a valid compact GroupNorm partition for an arbitrary width."""

    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    raise RuntimeError("positive channel counts always have a valid GroupNorm partition")


def class_weighted_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    positive_class_weight: float | torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Compute causal dense focal loss with a TRAIN-only positive-class weight.

    The WSTS active-fire target is extremely sparse.  This is the binary focal
    objective used by the separately staged Res18-UTAE follow-up: the positive
    factor is the inverse active-fire frequency computed from the official
    TRAIN-year statistics, while the focal term downweights already-correct
    pixels.  It deliberately accepts logits and does not perform thresholding,
    calibration, or any validation/test-dependent adjustment.
    """

    if logits.shape != targets.shape:
        raise ValueError("focal loss requires logits and targets with the same shape")
    if gamma < 0.0:
        raise ValueError("focal gamma must be non-negative")
    if not torch.is_floating_point(targets):
        targets = targets.float()
    if not torch.isfinite(targets).all() or torch.any((targets < 0.0) | (targets > 1.0)):
        raise ValueError("focal targets must be finite binary probabilities")

    positive_weight = torch.as_tensor(
        positive_class_weight, dtype=logits.dtype, device=logits.device
    )
    if positive_weight.ndim != 0 or not torch.isfinite(positive_weight) or positive_weight <= 0.0:
        raise ValueError("positive_class_weight must be a finite positive scalar")

    base_loss = functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = torch.sigmoid(logits)
    probability_of_target = probability * targets + (1.0 - probability) * (1.0 - targets)
    class_weight = torch.where(targets > 0.5, positive_weight, torch.ones_like(targets))
    return (class_weight * (1.0 - probability_of_target).pow(gamma) * base_loss).mean()


def alpha_balanced_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    positive_class_weight: float | torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Compute focal BCE with a normalized TRAIN-only positive alpha.

    The inverse-frequency weight ``w`` is converted to ``w / (1 + w)``.
    Unlike ``class_weighted_focal_loss``, this is a bounded focal class factor,
    rather than an unbounded multiplier inside weighted BCE.  It is a separate
    objective for a separately frozen validation worker, never a replacement
    for an already staged experiment.
    """

    if logits.shape != targets.shape:
        raise ValueError("alpha focal loss requires logits and targets with the same shape")
    if gamma < 0.0:
        raise ValueError("focal gamma must be non-negative")
    if not torch.is_floating_point(targets):
        targets = targets.float()
    if not torch.isfinite(targets).all() or torch.any((targets < 0.0) | (targets > 1.0)):
        raise ValueError("alpha focal targets must be finite binary probabilities")
    positive_weight = torch.as_tensor(
        positive_class_weight, dtype=logits.dtype, device=logits.device
    )
    if positive_weight.ndim != 0 or not torch.isfinite(positive_weight) or positive_weight <= 0.0:
        raise ValueError("positive_class_weight must be a finite positive scalar")

    alpha = positive_weight / (1.0 + positive_weight)
    base_loss = functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = torch.sigmoid(logits)
    probability_of_target = probability * targets + (1.0 - probability) * (1.0 - targets)
    alpha_of_target = torch.where(targets > 0.5, alpha, 1.0 - alpha)
    return (alpha_of_target * (1.0 - probability_of_target).pow(gamma) * base_loss).mean()


class CircularResidualBlock(nn.Module):
    """Two circular convolutions with a residual path and optional downsampling."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.norm1 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.activation = nn.SiLU(inplace=True)
        self.skip: nn.Module
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_group_count(out_channels), out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.skip(inputs)
        outputs = self.activation(self.norm1(self.conv1(inputs)))
        outputs = self.norm2(self.conv2(outputs))
        return self.activation(outputs + residual)


class CausalSeasonalAttentionBias(nn.Module):
    """Learn a circular seasonal bias for each observed attention position.

    The WSTS UTAE reference consumes a day-of-year value for every source
    raster.  A source day near New Year's Day must be close to late December,
    so a scalar day index is not an appropriate representation.  This branch
    converts only the five *observed* days into a compact Fourier basis and
    returns one additive logit per temporal-attention head.  Its last layer is
    zero-initialized: supplying calendar metadata cannot impose a hand-coded
    seasonal preference at initialization.
    """

    def __init__(self, history_steps: int, heads: int, harmonics: int = 4) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.heads = heads
        self.harmonics = harmonics
        hidden_channels = max(32, heads * 4)
        self.predictor = nn.Sequential(
            nn.Linear(2 * harmonics, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, heads),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def forward(self, observed_doys: torch.Tensor) -> torch.Tensor:
        if observed_doys.ndim != 2 or observed_doys.shape[1] != self.history_steps:
            raise ValueError("seasonal attention bias requires [batch, five] observed day-of-year values")
        if not torch.isfinite(observed_doys).all():
            raise ValueError("seasonal attention bias requires finite observed day-of-year values")
        if torch.any(observed_doys < 1.0) or torch.any(observed_doys > 366.0):
            raise ValueError("seasonal attention bias accepts only day-of-year values in [1, 366]")
        frequencies = torch.arange(
            1, self.harmonics + 1, device=observed_doys.device, dtype=observed_doys.dtype
        )
        phase = observed_doys.unsqueeze(-1) * frequencies * (2.0 * math.pi / 366.0)
        seasonal_features = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        return self.predictor(seasonal_features)


class PixelTemporalAttention(nn.Module):
    """Attend across causal history independently at every bottleneck pixel."""

    def __init__(self, channels: int, history_steps: int, heads: int) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError("temporal-attention channels must be divisible by the number of heads")
        self.channels = channels
        self.history_steps = history_steps
        self.heads = heads
        self.head_channels = channels // heads
        self.query = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.key = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.value = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.output = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )
        # A learned relative position bias distinguishes the five history days
        # without encoding calendar time or any information after the forecast
        # origin.  It is initialized neutral.
        self.relative_day_bias = nn.Parameter(torch.zeros(history_steps))
        self.seasonal_day_bias = CausalSeasonalAttentionBias(history_steps, heads)

    def forward(
        self, sequence: torch.Tensor, observed_doys: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sequence.ndim != 5 or sequence.shape[1] != self.history_steps or sequence.shape[2] != self.channels:
            raise ValueError("temporal attention requires [batch, five history steps, channels, height, width]")
        batch, time, channels, height, width = sequence.shape
        flattened = sequence.reshape(batch * time, channels, height, width)
        keys = self.key(flattened).reshape(
            batch, time, self.heads, self.head_channels, height, width
        )
        values = self.value(flattened).reshape(
            batch, time, self.heads, self.head_channels, height, width
        )
        query = self.query(sequence[:, -1]).reshape(
            batch, self.heads, self.head_channels, height, width
        )
        logits = (keys * query.unsqueeze(1)).sum(dim=3) / math.sqrt(self.head_channels)
        logits = logits + self.relative_day_bias.view(1, time, 1, 1, 1)
        if observed_doys is not None:
            seasonal_bias = self.seasonal_day_bias(observed_doys)
            logits = logits + seasonal_bias.permute(0, 1, 2).unsqueeze(-1).unsqueeze(-1)
        attention = torch.softmax(logits, dim=1)
        fused = (attention.unsqueeze(3) * values).sum(dim=1).reshape(batch, channels, height, width)
        return self.output(fused), attention


class CircularDecoderStage(nn.Module):
    """Upsample, combine one temporally fused skip, then refine circularly."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )
        self.refine = CircularResidualBlock(out_channels, out_channels)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = functional.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.reduce(torch.cat((upsampled, skip), dim=1)))


class CausalFeatureReliabilityGate(nn.Module):
    """Learn a per-event, all-causal reliability weight for every input feature.

    WSTS combines active fire at a fine native resolution with environmental
    and forecast observations that were resampled from considerably coarser
    grids.  This gate never removes a feature from the contract: it uses the
    mean and standard deviation of all five already-observed days to weight
    each of the 43 channels continuously in ``(0, 2)`` before the encoder.
    The final layer is initialized neutral, so the candidate initially behaves
    exactly like the ungated all-feature input rather than silently preferring
    a feature subset.
    """

    def __init__(self, history_steps: int, input_channels: int) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.input_channels = input_channels
        summary_channels = 2 * history_steps * input_channels
        hidden_channels = max(64, 2 * input_channels)
        self.predictor = nn.Sequential(
            nn.Linear(summary_channels, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, input_channels),
        )
        # ``2 * sigmoid(0) == 1`` makes the entire new branch an exact
        # identity at initialization while retaining a non-zero gradient.
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            observations.ndim != 5
            or observations.shape[1] != self.history_steps
            or observations.shape[2] != self.input_channels
        ):
            raise ValueError("reliability gate requires [batch, five, 43, height, width] observations")
        spatial_mean = observations.mean(dim=(-2, -1))
        spatial_std = observations.var(dim=(-2, -1), unbiased=False).sqrt()
        summary = torch.cat((spatial_mean, spatial_std), dim=2).flatten(start_dim=1)
        reliability = 2.0 * torch.sigmoid(self.predictor(summary))
        gated = observations * reliability[:, None, :, None, None]
        return gated, reliability


class CausalCalendarFeatureModulator(nn.Module):
    """Inject observed seasonal phase without using any future calendar value.

    The original WSTS UTAE family accepts the day of year associated with each
    observed raster.  This compact FiLM branch keeps that causal metadata
    separate from the 43 raster variables and learns a small channel-wise
    adjustment for each of the five already-observed days.  Its final layer is
    zero-initialized, therefore the wrapper starts as the exact ungated native
    Res18-UTAE rather than imposing a calendar heuristic at initialization.
    """

    def __init__(self, history_steps: int, input_channels: int) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.input_channels = input_channels
        hidden_channels = max(32, input_channels)
        self.predictor = nn.Sequential(
            nn.Linear(2, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, 2 * input_channels),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def forward(self, observations: torch.Tensor, observed_doys: torch.Tensor) -> torch.Tensor:
        if (
            observations.ndim != 5
            or observations.shape[1] != self.history_steps
            or observations.shape[2] != self.input_channels
        ):
            raise ValueError("calendar modulator requires [batch, five, 43, height, width] observations")
        if observed_doys.shape != observations.shape[:2] or not torch.isfinite(observed_doys).all():
            raise ValueError("calendar modulator requires one finite day-of-year value per causal observation")
        if torch.any(observed_doys < 1.0) or torch.any(observed_doys > 366.0):
            raise ValueError("calendar modulator accepts only day-of-year values in [1, 366]")
        phase = observed_doys.to(dtype=observations.dtype) * (2.0 * math.pi / 366.0)
        calendar = torch.stack((torch.sin(phase), torch.cos(phase)), dim=-1)
        scale, bias = self.predictor(calendar).chunk(2, dim=-1)
        scale = scale.unsqueeze(-1).unsqueeze(-1)
        bias = bias.unsqueeze(-1).unsqueeze(-1)
        return observations * (1.0 + scale) + bias


@dataclass(frozen=True)
class WSTSRes18UTAESpec:
    """Immutable native tensor and architecture contract for this candidate."""

    history_steps: int = 5
    input_channels: int = 43
    tile_size: int = 128
    base_channels: int = 32
    attention_heads: int = 8

    def validate(self) -> None:
        if self.history_steps != 5 or self.input_channels != 43 or self.tile_size != 128:
            raise ValueError("WSTS Res18-UTAE requires the native [5, 43, 128, 128] causal contract")
        if self.base_channels < 8 or self.base_channels % 2:
            raise ValueError("WSTS Res18-UTAE base_channels must be an even integer of at least eight")
        if self.attention_heads < 1 or (self.base_channels * 8) % self.attention_heads:
            raise ValueError("WSTS Res18-UTAE attention heads must partition the bottleneck channels")


class WSTSCausalRes18UTAE(nn.Module):
    """Per-day residual encoder plus pixelwise temporal attention and U-Net decoder."""

    def __init__(self, spec: WSTSRes18UTAESpec = WSTSRes18UTAESpec()) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        width = spec.base_channels
        self.stem = nn.Sequential(
            nn.Conv2d(
                spec.input_channels,
                width,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
                bias=False,
            ),
            nn.GroupNorm(_group_count(width), width),
            nn.SiLU(inplace=True),
        )
        # The [2, 2, 2, 2] residual-block pattern mirrors a ResNet-18 depth
        # while retaining circular spatial semantics required by this project.
        self.encoder0 = nn.Sequential(CircularResidualBlock(width, width), CircularResidualBlock(width, width))
        self.encoder1 = nn.Sequential(
            CircularResidualBlock(width, width * 2, stride=2), CircularResidualBlock(width * 2, width * 2)
        )
        self.encoder2 = nn.Sequential(
            CircularResidualBlock(width * 2, width * 4, stride=2),
            CircularResidualBlock(width * 4, width * 4),
        )
        self.encoder3 = nn.Sequential(
            CircularResidualBlock(width * 4, width * 8, stride=2),
            CircularResidualBlock(width * 8, width * 8),
        )
        self.temporal_attention = PixelTemporalAttention(
            width * 8, spec.history_steps, spec.attention_heads
        )
        self.decoder2 = CircularDecoderStage(width * 8, width * 4, width * 4)
        self.decoder1 = CircularDecoderStage(width * 4, width * 2, width * 2)
        self.decoder0 = CircularDecoderStage(width * 2, width, width)
        self.head = nn.Conv2d(width, 1, kernel_size=1)

    def _encode_days(self, observations: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch, time, channels, height, width = observations.shape
        flat = observations.reshape(batch * time, channels, height, width)
        feature0 = self.encoder0(self.stem(flat))
        feature1 = self.encoder1(feature0)
        feature2 = self.encoder2(feature1)
        feature3 = self.encoder3(feature2)
        return tuple(
            features.reshape(batch, time, *features.shape[1:])
            for features in (feature0, feature1, feature2, feature3)
        )

    @staticmethod
    def _fuse_skip(sequence: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        """Resize bottleneck attention to a skip scale and preserve temporal normalization."""

        batch, time, channels, height, width = sequence.shape
        weights = attention.mean(dim=2).reshape(batch * time, 1, *attention.shape[-2:])
        weights = functional.interpolate(weights, size=(height, width), mode="bilinear", align_corners=False)
        weights = weights.reshape(batch, time, 1, height, width)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(torch.finfo(weights.dtype).eps)
        return (sequence * weights).sum(dim=1)

    def forward(
        self,
        observations: torch.Tensor,
        *,
        observed_doys: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            observations.ndim != 5
            or tuple(observations.shape[1:3])
            != (self.spec.history_steps, self.spec.input_channels)
            or min(observations.shape[-2:]) < 8
            or any(dimension % 8 for dimension in observations.shape[-2:])
        ):
            raise ValueError(
                "WSTS Res18-UTAE requires [batch, 5, 43, height, width] with spatial sides divisible by eight, got "
                f"{tuple(observations.shape)}"
            )
        feature0, feature1, feature2, feature3 = self._encode_days(observations)
        bottleneck, attention = self.temporal_attention(feature3, observed_doys=observed_doys)
        outputs = self.decoder2(bottleneck, self._fuse_skip(feature2, attention))
        outputs = self.decoder1(outputs, self._fuse_skip(feature1, attention))
        outputs = self.decoder0(outputs, self._fuse_skip(feature0, attention))
        logits = self.head(outputs)
        if return_attention:
            return logits, attention
        return logits


class WSTSReliabilityGatedRes18UTAE(nn.Module):
    """All-feature causal Res18-UTAE with an event-conditioned reliability gate."""

    def __init__(self, spec: WSTSRes18UTAESpec = WSTSRes18UTAESpec()) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        self.reliability_gate = CausalFeatureReliabilityGate(spec.history_steps, spec.input_channels)
        self.backbone = WSTSCausalRes18UTAE(spec)

    def forward(
        self,
        observations: torch.Tensor,
        *,
        return_attention: bool = False,
        return_reliability: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gated, reliability = self.reliability_gate(observations)
        outputs = self.backbone(gated, return_attention=return_attention)
        if return_attention:
            logits, attention = outputs
            if return_reliability:
                return logits, attention, reliability
            return logits, attention
        if return_reliability:
            return outputs, reliability
        return outputs


class WSTSCalendarRes18UTAE(nn.Module):
    """Native all-feature Res18-UTAE with a causal observed-calendar branch."""

    def __init__(self, spec: WSTSRes18UTAESpec = WSTSRes18UTAESpec()) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        # Build the shared backbone first.  With an identical random seed this
        # preserves its initial weights relative to WSTSCausalRes18UTAE; the
        # neutral calendar branch cannot silently perturb that baseline.
        self.backbone = WSTSCausalRes18UTAE(spec)
        self.calendar_modulator = CausalCalendarFeatureModulator(
            spec.history_steps, spec.input_channels
        )

    def forward(
        self,
        observations: torch.Tensor,
        observed_doys: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        modulated = self.calendar_modulator(observations, observed_doys)
        return self.backbone(
            modulated, observed_doys=observed_doys, return_attention=return_attention
        )
