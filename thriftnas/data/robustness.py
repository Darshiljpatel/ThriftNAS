"""Shared CIFAR-10 source IDs and presence labels for both robustness runs."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import functional as TF

from .blur import random_blur
from .cifar10 import _MEAN, _STD
from .overlap import compose


CONDITIONS = ("clean", "blur", "transparent", "solid", "blurred_pair")


def load_config(path="configs/robust_blur.yaml"):
    """Resolve the shared file relative to the candidate YAML."""
    path = Path(path)
    candidate = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.parent / candidate.pop("base")
    config = yaml.safe_load(base.read_text(encoding="utf-8"))
    config.update(candidate)
    for key in ("specialized_mix", "balanced_mix", "dev_mix"):
        _schedule(100, config[key])
    return config


def _schedule(size, mix):
    """Allocate an exact epoch mix, using largest remainders for small samples."""
    if (set(mix) != set(CONDITIONS)
            or any(type(p) is not int or p < 0 for p in mix.values())
            or sum(mix.values()) != 100):
        raise ValueError("Expected five nonnegative integer percentages summing to 100")
    counts = {k: size * mix[k] // 100 for k in CONDITIONS}
    order = sorted(CONDITIONS, key=lambda k: size * mix[k] % 100, reverse=True)
    for key in order[:size - sum(counts.values())]:
        counts[key] += 1
    return [k for k in CONDITIONS for _ in range(counts[k])]


def split_ids(targets, seed: int = 42) -> dict:
    """Stratify the original 50k training rows before any pairing or transforms."""
    labels = np.asarray(targets)
    if labels.shape != (50_000,):
        raise ValueError("Expected the full CIFAR-10 training split")
    rng = np.random.Generator(np.random.PCG64(seed))
    train, dev = [], []
    for label in range(10):
        ids = np.flatnonzero(labels == label)
        if ids.size != 5000:
            raise ValueError(f"Expected 5000 training images for class {label}")
        rng.shuffle(ids)
        dev.extend(ids[:500].tolist())
        train.extend(ids[500:].tolist())
    rng.shuffle(train)
    rng.shuffle(dev)
    return {"dataset": "CIFAR10/train", "seed": seed, "train": train, "dev": dev}


def presence_target(first: int, second: int | None = None) -> torch.Tensor:
    """Class IDs follow torchvision CIFAR-10 order. Pairs must be distinct."""
    labels = [first] if second is None else [first, second]
    if first == second or any(not 0 <= label < 10 for label in labels):
        raise ValueError("Expected one or two distinct CIFAR-10 class IDs")
    target = torch.zeros(10, dtype=torch.float32)
    target[labels] = 1
    return target


def save_split(manifest: dict, path: Path) -> None:
    """Avoid silently replacing a teammate's different split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError(f"Existing split differs at {path}. Choose another --out.")
        return
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, separators=(",", ":"))
        stream.write("\n")


def _compose_proxy(a, b, *, mode, rng):
    """Transparent blend or two overlapping tiles. Tiles are not object masks."""
    if mode == "transparent":
        return torch.lerp(a, b, rng.uniform(0.35, 0.65))
    # Preserve both sources' centers. The front tile hides 4 of 18 rear columns.
    left, right = TF.resize(torch.stack([a, b]), [32, 18], antialias=True)
    if rng.random() < 0.5:
        return torch.cat([left[:, :, :14], right], dim=2)
    return torch.cat([left, right[:, :, 4:]], dim=2)


class RobustDataset(Dataset):
    """One unique primary per epoch. Only sample partners inside the same split.

    source must return untransformed PIL images and expose CIFAR-10 targets.
    A custom compositor takes (a, b, *, mode, rng) and returns float RGB
    [3,32,32] in [0,1]. Use a module-level function for Windows workers.
    Call set_epoch before iterating a fresh loader epoch, including on resume.
    """

    def __init__(self, source, ids, config, *, split, compositor=None):
        if split not in ("train", "dev"):
            raise ValueError("Only train and dev are supported")
        self.source = source
        self.ids = list(ids)
        self.config = config
        self.split = split
        self.by_class = [[] for _ in range(10)]
        for idx in self.ids:
            self.by_class[source.targets[idx]].append(idx)
        if not all(self.by_class):
            raise ValueError("Every class needs at least one source in this split")
        if config["compositor"] == "tile_proxy" and compositor is None:
            self.compose = _compose_proxy
        elif config["compositor"] == "external" and (compositor is None or callable(compositor)):
            self.compose = compose if compositor is None else compositor
        else:
            raise ValueError("Set compositor to tile_proxy or supply an external compositor")
        self.set_epoch(0)

    def __len__(self):
        return len(self.ids)

    def set_epoch(self, epoch: int):
        if epoch < 0:
            raise ValueError("Epoch is zero-based")
        self.epoch = epoch
        training = self.config["training"]
        boundary = training["head_epochs"] + training["specialized_epochs"]
        phase = "specialized" if epoch < boundary else "balanced"
        if self.split == "train":
            epoch += training.get("epoch_offset", 0)
        else:
            phase, epoch = "dev", 0
        self.key = f"{self.config['seed']}:{self.split}:{epoch}"
        rng = random.Random(self.key)
        self.order = self.ids.copy()
        self.conditions = _schedule(len(self), self.config[phase + "_mix"])
        rng.shuffle(self.order)
        rng.shuffle(self.conditions)
        # Divide blurred pairs equally across both modes, even with multiple workers.
        self.modes = []
        n = 0
        for condition in self.conditions:
            if condition == "blurred_pair":
                self.modes.append(("transparent", "solid")[n % 2])
                n += 1
            else:
                self.modes.append(condition)

    def _image(self, idx, rng):
        image, _ = self.source[idx]
        if self.split == "train":
            image = TF.crop(TF.pad(image, 4), rng.randrange(9), rng.randrange(9), 32, 32)
            if rng.random() < 0.5:
                image = TF.hflip(image)
        return TF.to_tensor(image)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            epoch, index = index
            if epoch != self.epoch:
                self.set_epoch(epoch)
        rng = random.Random(f"{self.key}:{index}")
        idx, condition, mode = self.order[index], self.conditions[index], self.modes[index]
        first = int(self.source.targets[idx])
        image = self._image(idx, rng)
        partner, second = -1, None
        if mode in ("transparent", "solid"):
            second = (first + rng.randrange(1, 10)) % 10
            partner = rng.choice(self.by_class[second])
            image = self.compose(image, self._image(partner, rng), mode=mode, rng=rng)
            if image.shape != (3, 32, 32) or not image.is_floating_point():
                raise ValueError("Compositor must return float RGB [3,32,32]")
        if condition in ("blur", "blurred_pair"):
            image = random_blur(image, rng)
        if mode == "solid" and self.config["compositor"] == "tile_proxy":
            mode = "tile_proxy"
        elif mode == "solid" and self.compose is compose:
            mode = "synthetic_solid"
        return {
            "image": TF.normalize(image, _MEAN, _STD),
            "target": presence_target(first, second),
            "condition": condition,
            "mode": mode,
            "source_id": idx,
            "partner_id": partner,
        }


class EpochSampler(Sampler):
    """Send the epoch with each index, so workers can stay alive between epochs."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        epoch = self.dataset.epoch
        return ((epoch, index) for index in range(len(self.dataset)))


def persistent_loaders(train, dev, config):
    """Same samples as the plain loaders, without restarting workers every epoch.

    Development images never change, so their batches are prepared once in memory.
    """
    loader = DataLoader(train, batch_size=config["batch_size"], sampler=EpochSampler(train),
                        num_workers=config["num_workers"], pin_memory=config["pin_memory"],
                        persistent_workers=True,
                        generator=torch.Generator().manual_seed(config["seed"]))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # Thread startup dominates 32x32 image operations.
    batches = list(DataLoader(dev, batch_size=config["batch_size"]))
    torch.set_num_threads(threads)
    return loader, batches


def build_loaders(config, *, compositor=None):
    """Load local data only. Reject stale or modified split files."""
    from torchvision.datasets import CIFAR10

    source = CIFAR10(config["data_root"], train=True, download=False)
    manifest = split_ids(source.targets, config["seed"])
    save_split(manifest, Path(config["split_path"]))
    datasets = {split: RobustDataset(source, manifest[split], config, split=split,
                                     compositor=compositor) for split in ("train", "dev")}
    if config.get("persistent_workers", False):
        return persistent_loaders(datasets["train"], datasets["dev"], config)
    loaders = {}
    for split, dataset in datasets.items():
        loaders[split] = DataLoader(
            dataset, batch_size=config["batch_size"], num_workers=config["num_workers"],
            pin_memory=config["pin_memory"], shuffle=False, drop_last=False,
            generator=torch.Generator().manual_seed(config["seed"]),
        )
    return loaders["train"], loaders["dev"]


def main() -> None:
    from torchvision.datasets import CIFAR10

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/robust_v1/split_ids.json"))
    args = parser.parse_args()
    dataset = CIFAR10(args.root, train=True, download=False)
    manifest = split_ids(dataset.targets, args.seed)
    save_split(manifest, args.out)
    print(f"{args.out}: train={len(manifest['train'])}, dev={len(manifest['dev'])}, seed={args.seed}")


if __name__ == "__main__":
    main()
