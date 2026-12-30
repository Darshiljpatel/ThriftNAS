"""Shared CUDA training CLI. Use --check to inspect readiness without training."""

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from thriftnas.data.robustness import build_loaders, load_config
from thriftnas.trainers.robust_trainer import fit


def validate(config):
    settings = config["training"]
    if settings["optimizer"] != "AdamW" or settings["device"] != "cuda":
        raise ValueError("The shared recipe requires AdamW and CUDA")
    for key in ("head_epochs", "balanced_epochs"):
        if type(settings[key]) is not int or settings[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("specialized_epochs", "accumulation_steps", "unfreeze_last_cells"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < config["dev_threshold"] < 1:
        raise ValueError("dev_threshold must be between zero and one")
    if config["batch_size"] < 1 or config["num_workers"] < 0:
        raise ValueError("Invalid batch_size or num_workers")
    if config["compositor"] not in ("tile_proxy", "external"):
        raise ValueError("Unknown compositor")
    name = config["run_name"]
    root = Path("results/robust_v1").resolve()
    output = Path(config["output_dir"]).resolve()
    if output.parent != root or output.name != name or name in ("shared", "release"):
        raise ValueError("Use a dedicated results/robust_v1/<run_name> directory")
    return output


def dependencies(config, allow_proxy):
    """Keep the CLI and data tests usable before both branches are integrated."""
    issues = []
    loader = compositor = None
    if not torch.cuda.is_available():
        issues.append("CUDA unavailable. CPU training is disabled.")
    else:
        print("GPU:", torch.cuda.get_device_name())
    if not Path(config["initial_checkpoint"]).is_file():
        issues.append("Missing shared initial checkpoint: " + config["initial_checkpoint"])
    try:
        from thriftnas.models.robust_net import load_robust_model
        loader = load_robust_model
    except ImportError as exc:
        issues.append(f"Model loader unavailable: {exc}")
    if config["compositor"] == "external":
        try:
            from thriftnas.data.overlap import compose
            compositor = compose
        except ImportError as exc:
            issues.append(f"Overlap compositor unavailable: {exc}")
    elif not allow_proxy:
        issues.append("Tile proxy selected. Set compositor: external after integration, "
                      "or explicitly pass --allow-tile-proxy for a proxy experiment.")
    return loader, compositor, issues


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/robust_blur.yaml")
    parser.add_argument("--check", action="store_true",
                        help="Check configuration and prerequisites only. No training.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the last completed epoch in output_dir")
    parser.add_argument("--allow-tile-proxy", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    output = validate(config)
    load_model, compositor, issues = dependencies(config, args.allow_tile_proxy)
    settings = config["training"]
    print(f"Run {config['run_name']} | effective batch "
          f"{config['batch_size'] * settings['accumulation_steps']} | "
          f"AMP {settings['amp']} | compositor {config['compositor']}")
    if args.resume and not (output / "checkpoint.pt").is_file():
        issues.append("No completed epoch to resume in " + str(output))
    if not args.resume and output.exists() and any(output.iterdir()):
        issues.append("Output is not empty. Use --resume or a new run directory.")
    if issues:
        parser.exit(1, "\n".join(f"Pending: {issue}" for issue in issues) + "\n")
    if args.check:
        print("Prerequisites present. No data loaded or model started.")
        return

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train, dev = build_loaders(config, compositor=compositor)
    identity = {"initial_sha256": digest(config["initial_checkpoint"]),
                "split_sha256": digest(config["split_path"]),
                "classes": list(train.dataset.source.classes)}
    model = load_model(config["initial_checkpoint"], device="cuda").cuda()
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        with (output / "config.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream)
        with (output / "identity.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump(identity, stream)
    teacher = None
    if settings.get("distill_weight"):
        from thriftnas.models.robust_net import initialize
        teacher = initialize().backbone.cuda().requires_grad_(False)
    fit(model, train, dev, config, output, identity, resume=args.resume, teacher=teacher)


if __name__ == "__main__":
    main()
