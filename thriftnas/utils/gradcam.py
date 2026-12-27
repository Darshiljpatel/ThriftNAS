"""Per-class Grad-CAM for the presence head, computed apart from prediction."""

import time

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image, ImageOps

from thriftnas.utils.inference import CLASSES, INFERENCE_TRANSFORM


def class_maps(model, inputs, classes):
    """Return signed maps [len(classes), H, W] and presence logits for one image.

    Uses the last cell's output before pooling. Only the head needs gradients,
    so no hooks are registered on a model that other requests may be using.
    """
    if model.training or inputs.shape[0] != 1:
        raise ValueError("Expected one image and a model in eval mode")
    backbone = model.backbone
    with torch.no_grad():
        s0 = s1 = backbone.stem(inputs)
        for cell in backbone.cells:
            s0, s1 = s1, cell(s0, s1, 0.0)
    with torch.enable_grad():
        features = s1.detach().requires_grad_(True)
        logits = model.presence_head(backbone.global_pool(features).flatten(1))
        maps = []
        for index in classes:
            gradient, = torch.autograd.grad(logits[0, index], features, retain_graph=True)
            weights = gradient.mean((2, 3), keepdim=True)
            maps.append((weights * features).sum(1)[0].detach())
    return torch.stack(maps), logits[0].detach()


def overlay(image, heat, strength=.45):
    """Blend positive evidence over the image. Each map is scaled by its own peak."""
    heat = np.maximum(np.asarray(heat, dtype=np.float32), 0)
    if heat.max() > 0:
        heat = heat / heat.max()
    mask = Image.fromarray((heat * 255).astype(np.uint8)).resize(
        image.size, Image.Resampling.BILINEAR)
    values = np.asarray(mask, dtype=np.float32) / 255
    color = colormaps["inferno"](values)[..., :3] * 255
    alpha = (strength * (.35 + .65 * values))[..., None]
    base = np.asarray(image, dtype=np.float32)
    return Image.fromarray((base * (1 - alpha) + color * alpha).round().astype(np.uint8))


def explain(model, image, labels, min_side=224):
    """Heatmaps for the named classes on the full-image pass, plus elapsed ms."""
    start = time.perf_counter()
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    maps, _ = class_maps(model, INFERENCE_TRANSFORM(rgb).unsqueeze(0),
                         [CLASSES.index(label) for label in labels])
    # Keep small CIFAR images readable and avoid colouring huge uploads.
    scale = min(min_side / min(rgb.size), 1024 / max(rgb.size))
    canvas = rgb.resize([max(1, round(side * scale)) for side in rgb.size],
                        Image.Resampling.BICUBIC)
    figures = [(overlay(canvas, heat.numpy()), label) for heat, label in zip(maps, labels)]
    return figures, (time.perf_counter() - start) * 1000
