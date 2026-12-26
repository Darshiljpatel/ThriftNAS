"""Repeatable two-class CIFAR-10 composites before blur and normalization."""

from functools import lru_cache

import torch
from torchvision.transforms.functional import resize


@lru_cache(maxsize=16)
def _mask(height, width):
    """Synthetic center ellipse. CIFAR-10 does not supply segmentation masks."""
    y = (torch.arange(height) + 0.5) * (2 / height) - 1
    x = (torch.arange(width) + 0.5) * (2 / width) - 1
    return y[:, None].square() + x.square() <= 1


def compose(a, b, *, mode, rng):
    """Return one RGB tensor. Both source images are kept as positive labels.

    For opaque composites, shift the rear image away from the foreground.
    Center the front image inside its mask so a background-only corner crop
    cannot stand in for an entire class. Coverage is measured in image pixels.
    """
    if a.shape != (3, 32, 32) or b.shape != a.shape:
        raise ValueError("Expected two 32x32 RGB images")
    if not a.is_floating_point() or a.dtype != b.dtype or a.device != b.device:
        raise ValueError("Inputs must share floating dtype and device")
    if mode == "transparent":
        return torch.lerp(a, b, rng.uniform(0.35, 0.65))
    if mode != "solid":
        raise ValueError(f"Unknown overlap mode: {mode}")
    if rng.random() < 0.5:
        a, b = b, a
    height = rng.choice((17, 19, 21, 23))
    width = rng.choice((17, 19, 21, 23))
    top = rng.randrange(33 - height)
    left = rng.choice((0, 32 - width))
    rear = resize(a, [26, 26], antialias=True)
    # Extend edge pixels on the foreground side, keeping the rear object visible.
    pad = (6, 0) if left == 0 else (0, 6)
    result = torch.nn.functional.pad(rear, (*pad, 3, 3), mode="reflect")
    region = result[:, top:top + height, left:left + width]
    front = resize(b, [height, width], antialias=True)
    region.copy_(torch.where(_mask(height, width).to(a.device), front, region))
    return result.clamp_(0, 1)
