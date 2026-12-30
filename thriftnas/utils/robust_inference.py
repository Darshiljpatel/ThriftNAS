"""Single-image policies shared by the benchmark and the local demo."""

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import ImageOps

from thriftnas.models.robust_net import ROOT, load_robust_model
from thriftnas.utils.inference import CLASSES, INFERENCE_TRANSFORM


REPORT = ROOT / "results/robust_v1/benchmark/report.json"
POLICIES = ("single", "always", "adaptive")


def crop_views(image):
    """Two overlapping 75% crops along the longer axis, before resizing."""
    w, h = image.size
    x = w // 4 if w >= h else 0
    y = h // 4 if w < h else 0
    return image.crop((0, 0, w - x, h - y)), image.crop((x, y, w, h))


def retry(scores, settings):
    """Works on a single score vector or an entire calibration matrix."""
    top = np.sort(scores, axis=-1)
    threshold = settings["threshold"]
    return ((top[..., -1] < settings["low"])
            | (np.abs(top[..., -2] - threshold) <= settings["band"])
            | (top[..., -3] >= threshold))


def fuse(full, first, second):
    return .6 * full + .4 * np.maximum(first, second)


def accept(scores, threshold, keep_top=False):
    """Boolean labels for one score vector or a matrix.

    By default every class at or above the threshold is accepted. With keep_top,
    the strongest class is always accepted and only the runner-up is thresholded.
    """
    chosen = scores >= threshold
    if keep_top:
        rank = np.argsort(np.argsort(-scores, axis=-1), axis=-1)
        chosen = (rank == 0) | ((rank == 1) & chosen)
    return chosen


def interpret(scores, threshold, keep_top=False):
    ranked = np.argsort(-scores)
    chosen = accept(scores, threshold, keep_top)
    labels = [CLASSES[i] for i in ranked if chosen[i]]
    status = "uncertain" if not labels else "ambiguous" if len(labels) > 2 else "accepted"
    if keep_top and scores.max() < threshold:
        status = "low_confidence"
    return {
        "labels": labels if status in ("accepted", "low_confidence") else [],
        "scores": {CLASSES[i]: float(scores[i]) for i in ranked},
        "status": status,
    }


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Predictor:
    def __init__(self, model, policies, default="single"):
        self.model = model.eval()
        self.policies = policies
        self.default = default

    @torch.inference_mode()
    def predict(self, image, policy=None):
        policy = policy or self.default
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy}")
        settings = self.policies[policy]
        start = time.perf_counter()
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        logits, _ = self.model(INFERENCE_TRANSFORM(rgb).unsqueeze(0))
        scores = logits[0].sigmoid().numpy()
        use_crops = policy == "always" or (policy == "adaptive" and retry(scores, settings))
        if use_crops:
            views = torch.stack([INFERENCE_TRANSFORM(view) for view in crop_views(rgb)])
            crops, _ = self.model(views)
            scores = fuse(scores, *crops.sigmoid().numpy())
        result = interpret(scores, settings["threshold"], settings.get("keep_top", False))
        result.update(policy=policy, views=3 if use_crops else 1,
                      latency_ms=(time.perf_counter() - start) * 1000)
        return result


@lru_cache(maxsize=2)
def load_predictor(report_path=REPORT):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    checkpoint = ROOT / report["checkpoint"]
    if checksum(checkpoint) != report["sha256"]:
        raise ValueError("The checkpoint changed. Recalibrate before using this report.")
    torch.set_num_threads(1)
    return Predictor(load_robust_model(checkpoint), report["policies"], report["default"])


def predict_robust(image, policy=None, *, report_path=REPORT):
    """Return independent scores, accepted labels, status, views and CPU time."""
    return load_predictor(report_path).predict(image, policy)
