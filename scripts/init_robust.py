"""Create a shared initial checkpoint from the archived backbone. No training."""

import argparse
from pathlib import Path

import torch

from thriftnas.models.robust_net import initialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/robust_v1/shared/initial.pt"))
    args = parser.parse_args()
    model = initialize(seed=42)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save({"model_state": model.state_dict(), "seed": 42, "epoch": 0}, stream)
    print(f"Saved initial weights to {args.out}")


if __name__ == "__main__":
    main()
