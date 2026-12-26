"""Blur unnormalized RGB tensors after composition. Preserve device and dtype."""

import math
import random

import torch
import torch.nn.functional as F


def _check_rgb(x: torch.Tensor) -> None:
    if x.ndim not in (3, 4) or x.shape[-3] != 3 or not x.is_floating_point():
        raise ValueError("Expected floating RGB [3,H,W] or [B,3,H,W]")


def _filter(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    radius = kernel.size(0) // 2
    if min(x.shape[-2:]) <= radius:
        raise ValueError("Image too small for reflection padding")
    batch = x.reshape(-1, 3, *x.shape[-2:])
    padded = F.pad(batch, (radius,) * 4, mode="reflect")
    weights = kernel.expand(3, 1, -1, -1)
    return F.conv2d(padded, weights, groups=3).reshape_as(x)


def gaussian_blur(x: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Fixed 5x5 kernel for comparison with the original blur diagnostic."""
    _check_rgb(x)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    offsets = torch.arange(-2, 3, dtype=torch.float32, device=x.device)
    weights = torch.softmax(-0.5 * (offsets / sigma).square(), dim=0)
    return _filter(x, torch.outer(weights, weights).to(x.dtype))


def motion_blur(x: torch.Tensor, length: int = 5, angle: int = 0) -> torch.Tensor:
    """Average along a line. Angle is clockwise from the horizontal in degrees."""
    _check_rgb(x)
    if length not in (3, 5) or angle not in (0, 45, 90, 135):
        raise ValueError("Use length 3 or 5 and angle 0, 45, 90 or 135")
    kernel = x.new_zeros(length, length)
    if angle == 0:
        kernel[length // 2, :] = 1
    elif angle == 90:
        kernel[:, length // 2] = 1
    else:
        kernel.fill_diagonal_(1)
        if angle == 135:
            kernel = kernel.flip(1)
    return _filter(x, kernel / length)


def random_blur(x: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Pass a seeded RNG per sample for repeatable severity and direction."""
    if rng.random() < 0.5:
        return gaussian_blur(x, rng.uniform(0.4, 1.2))
    return motion_blur(x, rng.choice((3, 5)), rng.choice((0, 45, 90, 135)))
