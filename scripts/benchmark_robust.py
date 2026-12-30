"""Calibrate on 4,000 development IDs, compare on 1,000 others, time on CPU."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms.functional import to_pil_image

from thriftnas.data.cifar10 import _MEAN, _STD
from thriftnas.data.robustness import RobustDataset, load_config, split_ids
from thriftnas.models.robust_net import ROOT, WEIGHTS, initialize, load_robust_model
from thriftnas.utils.inference import INFERENCE_TRANSFORM
from thriftnas.utils.robust_inference import (
    POLICIES, REPORT, Predictor, accept, checksum, crop_views, fuse, retry,
)


def examples():
    cfg = load_config()
    source = CIFAR10(cfg["data_root"], train=True, download=False)
    ids = split_ids(source.targets, cfg["seed"])["dev"]
    counts = [0] * 10
    calibration, comparison = [], []
    for idx in ids:
        label = source.targets[idx]
        (comparison if counts[label] < 100 else calibration).append(idx)
        counts[label] += 1
    mean = torch.tensor(_MEAN)[:, None, None]
    std = torch.tensor(_STD)[:, None, None]
    for subset in (calibration, comparison):
        dataset = RobustDataset(source, subset, cfg, split="dev")
        images, labels, groups = [], [], []
        for item in dataset:
            pixels = ((item["image"] * std + mean) * 255).round().clamp(0, 255).byte()
            images.append(to_pil_image(pixels))
            labels.append(item["target"].numpy())
            groups.append(item["condition"])
        yield images, np.stack(labels).astype(bool), np.array(groups)


@torch.inference_mode()
def score_views(model, original, images, device):
    full, combined, reference = [], [], []
    for offset in range(0, len(images), 32):
        batch = images[offset:offset + 32]
        inputs = torch.stack([INFERENCE_TRANSFORM(v) for im in batch
                              for v in (im, *crop_views(im))]).to(device)
        scores = model(inputs)[0].sigmoid().cpu().numpy().reshape(-1, 3, 10)
        full.append(scores[:, 0])
        combined.append(fuse(scores[:, 0], scores[:, 1], scores[:, 2]))
        reference.append(original(inputs[::3]).softmax(1).cpu().numpy())
    return tuple(np.concatenate(part) for part in (full, combined, reference))


def metrics(scores, target, groups, threshold, keep_top=False):
    pred = accept(scores, threshold, keep_top)
    correct = (pred == target).all(1)
    singles = target.sum(1) == 1
    clean = groups == "clean"
    counts = pred.sum(1)
    result = {str(group): float(correct[groups == group].mean()) for group in np.unique(groups)}
    result.update(pair=float(correct[~singles].mean()), exact=float(correct.mean()),
                  extra=float((counts[singles] > 1).mean()),
                  clean_top1=float((scores[clean].argmax(1) == target[clean].argmax(1)).mean()),
                  abstain=float(((counts == 0) | (counts > 2)).mean()))
    return result


def eligible(row, baseline):
    return row["extra"] <= .05 and row["clean_top1"] >= baseline - .02


def calibrate(full, combined, reference, target, groups, keep_top=False):
    clean = groups == "clean"
    baseline = (reference[clean].argmax(1) == target[clean].argmax(1)).mean()
    policies = {}
    for name in POLICIES:
        best_key = None
        for t in range(25, 81, 5):
            grid = (product((.15, .3, .45, .6, .75), (.025, .05, .1, .15))
                    if name == "adaptive" else [(0., 0.)])
            for low, band in grid:
                settings = {"threshold": t / 100, "low": low, "band": band}
                if keep_top:
                    settings["keep_top"] = True
                scores = combined if name == "always" else full
                rate = 0.
                if name == "adaptive":
                    use = retry(full, settings)
                    rate = float(use.mean())
                    scores = np.where(use[:, None], combined, full)
                row = metrics(scores, target, groups, settings["threshold"], keep_top)
                quality = np.mean([row[k] for k in ("blur", "transparent", "solid", "blurred_pair")])
                # If clean top-1 is below target at every threshold, still
                # constrain false second labels and the extra-view budget.
                key = (row["extra"] <= .05, rate <= .25, eligible(row, baseline),
                       quality, -rate)
                if best_key is None or key > best_key:
                    best_key = key
                    policies[name] = settings
    return policies


def benchmark_cpu(predictor, images):
    """Recompute decoded-image predictions, rotating policy order to reduce drift."""
    samples = {name: [] for name in POLICIES}
    for i, image in enumerate(images):
        shift = i % len(POLICIES)
        for name in POLICIES[shift:] + POLICIES[:shift]:
            samples[name].append(predictor.predict(image, name)["latency_ms"])
        if (i + 1) % 100 == 0:
            print(f"Timed {i + 1}/{len(images)} CPU images", flush=True)
    return {name: {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
                   "p95_ms": float(np.percentile(values, 95))}
            for name, values in samples.items()}


def choose_default(rows, baseline):
    a, s = rows["adaptive"], rows["single"]
    if (eligible(a, baseline) and a["pair"] >= s["pair"] + .02
            and a["mean_ms"] <= 1.5 * s["mean_ms"]):
        return "adaptive"
    return "single"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("results/robust_v1/blur_a/balanced.pt"))
    parser.add_argument("--out", type=Path, default=REPORT.parent)
    parser.add_argument("--timed", type=int, default=500, choices=range(500, 1001),
                        metavar="500..1000")
    parser.add_argument("--keep-top", action="store_true",
                        help="Always accept the top class and threshold only the second")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Calibration on {device}, timing on single-thread CPU", flush=True)
    digest = checksum(args.checkpoint)
    model = load_robust_model(args.checkpoint, device)
    if checksum(args.checkpoint) != digest:
        raise RuntimeError("Checkpoint changed during loading. Rerun with a stable copy.")
    original = initialize().backbone.to(device)
    data = examples()
    images, y, groups = next(data)
    print("Scoring calibration images", flush=True)
    policies = calibrate(*score_views(model, original, images, device), y, groups,
                         args.keep_top)
    warmup = images[:20]
    images, y, groups = next(data)
    full, combined, ref = score_views(model, original, images, device)
    clean = groups == "clean"
    baseline = float((ref[clean].argmax(1) == y[clean].argmax(1)).mean())
    rows = {}
    for name, settings in policies.items():
        use = retry(full, settings) if name == "adaptive" else np.full(len(y), name == "always")
        row = metrics(np.where(use[:, None], combined, full), y, groups,
                      settings["threshold"], args.keep_top)
        row["retry_rate"] = float(use.mean())
        rows[name] = row
    del original
    predictor = Predictor(model.cpu(), policies)
    if device == "cuda":
        torch.cuda.empty_cache()
    for name in POLICIES:
        for image in warmup:
            predictor.predict(image, name)
    timing = benchmark_cpu(predictor, images[:args.timed])
    for name, row in rows.items():
        row.update(timing[name])
        row["savings_vs_always"] = 1 - row["mean_ms"] / timing["always"]["mean_ms"]
    report = {"checkpoint": str(args.checkpoint.resolve().relative_to(ROOT).as_posix()),
              "sha256": digest, "baseline_weights_sha256": checksum(WEIGHTS),
              "policies": policies, "results": rows, "default": choose_default(rows, baseline),
              "original_clean_top1": baseline, "timed": args.timed,
              "meets_guardrails": {name: eligible(row, baseline) for name, row in rows.items()},
              "calibration_count": 4000, "comparison_count": len(y)}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "latency.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["policy", *rows["single"]])
        writer.writeheader()
        for name, row in rows.items():
            writer.writerow({"policy": name, **row})
    tmp = args.out / "report.tmp"
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(args.out / "report.json")
    from thriftnas.utils.robust_dashboard import performance_plot
    performance_plot(report).savefig(args.out / "accuracy_latency.png", dpi=160)
    print(f"Default: {report['default']}. Results in {args.out}")


if __name__ == "__main__":
    main()
