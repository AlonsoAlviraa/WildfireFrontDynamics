"""Circular covariate semantics for the native WildfireSpreadTS benchmark.

The pinned upstream loader maps three degree-valued variables only through
``sin(angle)``.  That aliases, for example, 90 and 270 degrees.  This module
keeps the original sine channels and appends their cosine companions, so the
encoding remains continuous at 0/360 degrees without losing orientation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

WSTS_DEGREE_SOURCE_CHANNELS: tuple[int, ...] = (7, 13, 19)
"""Zero-based raw WSTS channels: wind direction, aspect, forecast wind direction."""

# These positions apply after WSTS replaces land-cover channel 16 with 17
# one-hot channels and adds the binary active-fire mask at channel 39.
WSTS_COSINE_CHANNEL_BY_FINAL_SINE_CHANNEL: dict[int, int] = {7: 40, 13: 41, 35: 42}


def sine_encode_and_cosines(
    inputs: torch.Tensor,
    degree_channels: Sequence[int] = WSTS_DEGREE_SOURCE_CHANNELS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sine-replaced inputs and matching cosine channels.

    ``inputs`` is a ``[time, channel, height, width]`` tensor before WSTS
    normalization.  Cosines are returned separately so normalization can still
    operate on exactly the original 23-channel statistics contract.
    """

    if inputs.ndim != 4:
        raise ValueError("WSTS circular encoding requires [time, channel, height, width] inputs")
    channels = tuple(int(index) for index in degree_channels)
    if not channels:
        raise ValueError("WSTS circular encoding requires at least one degree channel")
    if len(set(channels)) != len(channels) or min(channels) < 0 or max(channels) >= inputs.shape[1]:
        raise ValueError("WSTS degree channels must be unique valid channel indices")

    radians = torch.deg2rad(inputs[:, channels, ...].clone())
    sine_inputs = inputs.clone()
    sine_inputs[:, channels, ...] = torch.sin(radians)
    return sine_inputs, torch.cos(radians)


def expanded_final_feature_indices(feature_indices: Sequence[int] | None) -> list[int] | None:
    """Select cosine companions whenever their final sine channel is selected."""

    if feature_indices is None:
        return None
    selected = {int(index) for index in feature_indices}
    if min(selected, default=0) < 0:
        raise ValueError("WSTS feature indices must be non-negative")
    for sine_channel, cosine_channel in WSTS_COSINE_CHANNEL_BY_FINAL_SINE_CHANNEL.items():
        if sine_channel in selected:
            selected.add(cosine_channel)
    return sorted(selected)


STAGED_WSTS_CIRCULAR_MODULE_SOURCE = '''"""Project-side circular feature correction for the pinned WSTS source tree."""
from __future__ import annotations

import torch


def sine_encode_and_cosines(inputs: torch.Tensor, degree_channels: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    if inputs.ndim != 4:
        raise ValueError("WSTS circular encoding requires [time, channel, height, width] inputs")
    if not degree_channels:
        raise ValueError("WSTS circular encoding requires at least one degree channel")
    if len(set(degree_channels)) != len(degree_channels) or min(degree_channels) < 0 or max(degree_channels) >= inputs.shape[1]:
        raise ValueError("WSTS degree channels must be unique valid channel indices")
    radians = torch.deg2rad(inputs[:, degree_channels, ...].clone())
    sine_inputs = inputs.clone()
    sine_inputs[:, degree_channels, ...] = torch.sin(radians)
    return sine_inputs, torch.cos(radians)
'''
