"""Compare robustness candidates in single-pass mode on identical inputs.

Development (safe to repeat): thresholds are fitted on 4,000 development IDs and
every candidate is compared on the other 1,000.
    python -m scripts.evaluate_robust
Package the agreed candidate, then evaluate it ONCE on the official test split.
    python -m scripts.evaluate_robust --release overlap_b/balanced
    python -m scripts.evaluate_robust --split test
Score real photos listed in <folder>/labels.csv with columns file,first,second.
Leave second empty for single-object photos.
    python -m scripts.evaluate_robust --photos data/real_photos
"""

import argparse
import csv
import json
import random
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms import functional as TF

from thriftnas.data.blur import gaussian_blur, motion_blur, random_blur
from thriftnas.data.cifar10 import _MEAN, _STD
from thriftnas.data.overlap import compose
from thriftnas.data.robustness import load_config, split_ids
from thriftnas.models.robust_net import ROOT, WEIGHTS, initialize, load_robust_model
from thriftnas.utils.inference import CLASSES, INFERENCE_TRANSFORM
from thriftnas.utils.robust_inference import checksum


RUNS = ROOT / "results/robust_v1"
RELEASE = RUNS / "release"
CANDIDATES = ("blur_a/specialized", "blur_a/balanced",
              "overlap_b/specialized", "overlap_b/balanced")
# Trained with a longer schedule, so it is reported but not part of the A/B choice.
REFERENCE = ("blur_a_refine/best",)
QUALITY = ("blur", "transparent", "solid", "blurred_pair")
THRESHOLDS = np.arange(25, 81) / 100
MAX_EXTRA = .05
MAX_TOP1_DROP = .02


def comparison_split(targets, seed):
    """Same 4,000 / 1,000 development division as scripts.benchmark_robust."""
    counts = [0] * 10
    calibration, comparison = [], []
    for idx in split_ids(targets, seed)["dev"]:
        label = targets[idx]
        (comparison if counts[label] < 100 else calibration).append(idx)
        counts[label] += 1
    return calibration, comparison


def build_set(source, ids, seed, per_pair=20):
    """Clean and matched blurred singles, plus balanced pairs for each condition.

    Every class pair gets per_pair examples per condition. Source images are
    reused across pairs. Pixels are rounded to 8 bits, as in an uploaded file.
    """
    rng = random.Random(f"{seed}:evaluate")
    by_class = [[] for _ in range(10)]
    for idx in ids:
        by_class[source.targets[idx]].append(idx)
    images, targets, groups, kinds = [], [], [], []

    def add(image, labels, group, kind):
        target = np.zeros(10, dtype=bool)
        target[labels] = True
        images.append(TF.normalize((image * 255).round().clamp(0, 255) / 255, _MEAN, _STD))
        targets.append(target)
        groups.append(group)
        kinds.append(kind)

    def load(idx):
        return TF.to_tensor(source[idx][0])

    for n, idx in enumerate(ids):
        image, label = load(idx), [source.targets[idx]]
        add(image, label, "clean", "clean")
        if n % 2:
            add(gaussian_blur(image, 1.0), label, "blur", "gaussian")
        else:
            add(motion_blur(image, 5, rng.choice((0, 45, 90, 135))), label, "blur", "motion")
    for group in ("transparent", "solid", "blurred_pair"):
        for first, second in combinations(range(10), 2):
            for n in range(per_pair):
                mode = ("transparent", "solid")[n % 2] if group == "blurred_pair" else group
                image = compose(load(rng.choice(by_class[first])),
                                load(rng.choice(by_class[second])), mode=mode, rng=rng)
                if group == "blurred_pair":
                    image = random_blur(image, rng)
                add(image, [first, second], group,
                    f"blurred_{mode}" if group == "blurred_pair" else mode)
    return torch.stack(images), np.stack(targets), np.array(groups), np.array(kinds)


@torch.inference_mode()
def score(forward, images, device, batch=256):
    return np.concatenate([forward(images[i:i + batch].to(device)).float().cpu().numpy()
                           for i in range(0, len(images), batch)])


def select(scores, threshold, softmax=False):
    """Presence scores are independent. Softmax keeps top-1 and thresholds the second."""
    if not softmax:
        return scores >= threshold
    order = np.argsort(-scores, axis=1)
    rows = np.arange(len(scores))
    chosen = np.zeros(scores.shape, dtype=bool)
    chosen[rows, order[:, 0]] = True
    chosen[rows, order[:, 1]] = scores[rows, order[:, 1]] >= threshold
    return chosen


def metrics(scores, chosen, target, groups, kinds):
    correct = (chosen == target).all(1)
    pairs = target.sum(1) == 2
    hits = (chosen & target).sum(1)
    count = chosen.sum(1)
    clean = groups == "clean"
    row = {g: float(correct[groups == g].mean()) for g in np.unique(groups)}
    row.update({f"exact_{k}": float(correct[kinds == k].mean()) for k in np.unique(kinds)})
    row.update(
        quality=float(np.mean([row[g] for g in QUALITY])),
        worst=min(row[g] for g in QUALITY),
        clean_top1=float((scores.argmax(1) == target.argmax(1))[clean].mean()),
        extra=float((count[~pairs] > 1).mean()),
        missed_second=float((hits[pairs] == 1).mean()),
        false_positive=float((chosen & ~target).any(1).mean()),
        abstain=float(((count == 0) | (count > 2)).mean()),
        micro_f1=float(2 * hits.sum() / (count.sum() + target.sum())),
    )
    return row


def calibrate(scores, target, groups, kinds, softmax=False):
    """Best mean quality among thresholds that respect the extra-label limit."""
    best = None
    for threshold in THRESHOLDS:
        row = metrics(scores, select(scores, threshold, softmax), target, groups, kinds)
        key = (row["extra"] <= MAX_EXTRA, row["quality"])
        if best is None or key > best[0]:
            best = key, float(threshold)
    return best[1]


def choose(rows, baseline_top1):
    """Plan rule: guardrails, then quality, then worst condition within one point."""
    passed = [name for name in CANDIDATES if name in rows
              and rows[name]["extra"] <= MAX_EXTRA
              and rows[name]["clean_top1"] >= baseline_top1 - MAX_TOP1_DROP]
    if not passed:
        return None, passed
    top = max(rows[name]["quality"] for name in passed)
    close = [name for name in passed if top - rows[name]["quality"] < .01]
    return max(close, key=lambda name: rows[name]["worst"]), passed


def write_report(folder, report, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows.values() for key in row))
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", *fields])
        writer.writeheader()
        writer.writerows({"model": name, **row} for name, row in rows.items())


def show(rows):
    keys = ("threshold", "clean", *QUALITY, "quality", "clean_top1", "extra", "abstain")
    print(f"{'model':<24}" + "".join(f"{key[:12]:>13}" for key in keys))
    for name, row in rows.items():
        print(f"{name:<24}" + "".join(
            f"{row[k]:>13.2f}" if k == "threshold" else f"{row[k]:>13.1%}" for k in keys))


def top_two(scores, target):
    """Diagnostic only: exact recovery if told that every input is a pair."""
    pairs = target.sum(1) == 2
    chosen = select(scores[pairs], 0., softmax=True)
    return float((chosen == target[pairs]).all(1).mean())


def evaluate_dev(device, out):
    config = load_config(ROOT / "configs/robust_overlap.yaml")
    source = CIFAR10(ROOT / config["data_root"], train=True, download=False)
    fit_ids, compare_ids = comparison_split(source.targets, config["seed"])
    fit = build_set(source, fit_ids, config["seed"])
    held = build_set(source, compare_ids, config["seed"] + 1)
    original = initialize().backbone.to(device)
    rows, thresholds, digests = {}, {}, {}

    def add(name, forward, softmax=False):
        threshold = calibrate(score(forward, fit[0], device), *fit[1:], softmax)
        scores = score(forward, held[0], device)
        rows[name] = {"threshold": threshold,
                      **metrics(scores, select(scores, threshold, softmax), *held[1:])}
        thresholds[name] = threshold
        return scores

    baseline = add("original", lambda x: original(x).softmax(1), softmax=True)
    for name in CANDIDATES + REFERENCE:
        path = RUNS / f"{name}.pt"
        if not path.is_file():
            print(f"Skipped {name}: {path} not found")
            continue
        model = load_robust_model(path, device)
        add(name, lambda x: model(x)[0].sigmoid())
        digests[name] = checksum(path)
    winner, passed = choose(rows, rows["original"]["clean_top1"])
    report = {
        "split": "dev", "calibration_ids": len(fit_ids), "comparison_ids": len(compare_ids),
        "comparison_counts": {str(g): int((held[2] == g).sum()) for g in np.unique(held[2])},
        "note": "Source images are reused across pairs. Opaque pairs use synthetic ellipses. "
                "Checkpoints were monitored on these development IDs during training. "
                "The original backbone was trained on all 50,000 training images, including "
                "these, so clean scores are optimistic, most of all for the original model.",
        "original_forced_top_two": top_two(baseline, held[1]),
        "thresholds": thresholds, "sha256": digests, "passed_guardrails": passed,
        "recommended": winner, "results": rows,
    }
    write_report(out, report, rows)
    show(rows)
    print(f"Original forced top-two on known pairs: {report['original_forced_top_two']:.1%}")
    print(f"Passed guardrails: {passed or 'none'}\nRecommended: {winner or 'keep the original'}")
    print(f"Saved to {out}")


def package(name, dev_report):
    """Freeze one evaluated candidate with everything needed to reproduce it."""
    report = json.loads((dev_report / "report.json").read_text(encoding="utf-8"))
    if name not in report["sha256"]:
        raise SystemExit(f"{name} is not in the development report")
    if name not in report["passed_guardrails"]:
        raise SystemExit(f"{name} missed the development guardrails. Release blocked.")
    source = RUNS / f"{name}.pt"
    if checksum(source) != report["sha256"][name]:
        raise SystemExit("Checkpoint changed since evaluation. Rerun the development report.")
    if RELEASE.exists():
        raise SystemExit(f"{RELEASE} already exists. Settings are frozen.")
    RELEASE.mkdir(parents=True)
    shutil.copy2(source, RELEASE / "model.pt")
    settings = {"source_run": name, "sha256": report["sha256"][name],
                "threshold": report["thresholds"][name],
                "baseline_threshold": report["thresholds"]["original"],
                "classes": list(CLASSES), "input_size": 32,
                "mean": list(_MEAN), "std": list(_STD),
                "passed_guardrails": name in report["passed_guardrails"]}
    (RELEASE / "release.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Packaged {name} in {RELEASE}")


def released(device):
    path = RELEASE / "release.json"
    if not path.is_file():
        raise SystemExit("No release yet. Agree on a model, then run --release <run>/<snapshot>.")
    settings = json.loads(path.read_text(encoding="utf-8"))
    if settings.get("passed_guardrails") is not True:
        raise SystemExit("The packaged model missed the development guardrails.")
    if checksum(RELEASE / "model.pt") != settings["sha256"]:
        raise SystemExit("The released model does not match its recorded checksum")
    return load_robust_model(RELEASE / "model.pt", device), settings


def evaluate_test(device):
    out = RELEASE / "test"
    if out.exists():
        raise SystemExit(f"{out} exists. The official test split is evaluated only once.")
    model, settings = released(device)
    config = load_config(ROOT / "configs/robust_overlap.yaml")
    source = CIFAR10(ROOT / config["data_root"], train=False, download=False)
    data = build_set(source, range(len(source)), config["seed"])
    original = initialize().backbone.to(device)
    rows = {}
    for name, forward, threshold, softmax in (
            ("original", lambda x: original(x).softmax(1), settings["baseline_threshold"], True),
            (settings["source_run"], lambda x: model(x)[0].sigmoid(), settings["threshold"], False)):
        scores = score(forward, data[0], device)
        rows[name] = {"threshold": threshold,
                      **metrics(scores, select(scores, threshold, softmax), *data[1:])}
    write_report(out, {"split": "test", "release": settings, "results": rows,
                       "baseline_weights_sha256": checksum(WEIGHTS)}, rows)
    show(rows)
    print(f"Saved to {out}")


def read_photo_labels(folder):
    """Validate every row before scoring, so a typo cannot count as a model miss."""
    with (folder / "labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        entries = list(csv.DictReader(stream))
    parsed = []
    for line, entry in enumerate(entries, start=2):
        labels = [entry[key].strip().lower() for key in ("first", "second")
                  if (entry.get(key) or "").strip()]
        if not labels or len(set(labels)) != len(labels) or not set(labels) <= set(CLASSES):
            raise SystemExit(f"labels.csv line {line}: use one or two distinct names from "
                             + ", ".join(CLASSES))
        if not (folder / entry["file"]).is_file():
            raise SystemExit(f"labels.csv line {line}: {entry['file']} not found")
        parsed.append((entry["file"], labels))
    if not parsed:
        raise SystemExit("labels.csv has no rows")
    return parsed


def evaluate_photos(folder, device):
    from PIL import Image, ImageOps

    entries = read_photo_labels(folder)
    model, settings = released(device)
    totals = {"single": [0, 0], "pair": [0, 0]}
    rows = []
    for name, labels in entries:
        with Image.open(folder / name) as photo:
            image = ImageOps.exif_transpose(photo).convert("RGB")
        scores = score(lambda x: model(x)[0].sigmoid(),
                       INFERENCE_TRANSFORM(image).unsqueeze(0), device)[0]
        found = [CLASSES[i] for i in np.flatnonzero(scores >= settings["threshold"])]
        correct = set(found) == set(labels)
        group = totals["pair" if len(labels) == 2 else "single"]
        group[0] += correct
        group[1] += 1
        rows.append({"file": name, "expected": "+".join(labels),
                     "predicted": "+".join(found) or "uncertain", "correct": correct})
        print(f"{'ok  ' if correct else 'MISS'} {name}: {rows[-1]['predicted']}")
    with (RELEASE / "real_photos.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, (hit, total) in totals.items():
        print(f"{name}: {hit}/{total} exact")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--split", choices=("dev", "test"), default="dev")
    action.add_argument("--release", metavar="RUN/SNAPSHOT")
    action.add_argument("--photos", type=Path)
    parser.add_argument("--out", type=Path, default=RUNS / "evaluation",
                        help="Development report directory")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_num_threads(1)  # Thread startup dominates 32x32 image operations.
    if args.release:
        package(args.release, args.out)
    elif args.photos:
        evaluate_photos(args.photos, device)
    elif args.split == "test":
        evaluate_test(device)
    else:
        evaluate_dev(device, args.out)


if __name__ == "__main__":
    main()
