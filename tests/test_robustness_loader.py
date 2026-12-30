from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from thriftnas.data.cifar10 import _MEAN, _STD
from thriftnas.data.robustness import (
    EpochSampler, RobustDataset, build_loaders, load_config, persistent_loaders,
)


class Sources:
    targets = [i % 10 for i in range(200)]

    def __getitem__(self, idx):
        return Image.new("RGB", (32, 32), (idx, 40, 80)), self.targets[idx]


def dataset(split="train", **kwargs):
    ids = range(100) if split == "train" else range(100, 200)
    return RobustDataset(Sources(), ids, kwargs.pop("config", load_config()),
                         split=split, **kwargs)


def test_epoch_schedule_and_resume():
    data = dataset()
    original = data.order.copy()
    for epoch in (0, 1, 4):
        data.set_epoch(epoch)
        assert Counter(data.conditions) == data.config["specialized_mix"]
        assert sorted(data.order) == list(range(100))
    assert data.order != original
    for epoch in (5, 6):
        data.set_epoch(epoch)
        assert Counter(data.conditions) == data.config["balanced_mix"]
    data.set_epoch(0)
    assert data.order == original
    assert data.modes == dataset().modes


def test_validation_fixed_across_epochs_and_candidates():
    dev = dataset("dev")
    config = load_config()
    config["specialized_mix"] = dict(config["balanced_mix"])
    other = dataset("dev", config=config)
    other.set_epoch(6)
    assert dev.order == other.order and dev.conditions == other.conditions
    assert Counter(dev.conditions) == config["dev_mix"]
    for kind in dev.config["dev_mix"]:
        idx = dev.conditions.index(kind)
        torch.testing.assert_close(dev[idx]["image"], other[idx]["image"])


def test_mixed_batches_and_partner_isolation():
    data = dataset("dev")
    pairs = Counter()
    for batch in DataLoader(data, batch_size=32):
        assert batch["image"].shape[1:] == (3, 32, 32)
        assert batch["target"].shape[1:] == (10,)
        assert torch.isfinite(batch["image"]).all()
        for i, kind in enumerate(batch["condition"]):
            idx = int(batch["source_id"][i])
            partner = int(batch["partner_id"][i])
            assert idx in data.ids
            expected = {idx % 10}
            if kind in ("clean", "blur"):
                assert partner == -1
            else:
                assert partner in data.ids and partner % 10 != idx % 10
                expected.add(partner % 10)
                pairs[kind, batch["mode"][i]] += 1
            assert set(batch["target"][i].nonzero().flatten().tolist()) == expected
    assert pairs == {("transparent", "transparent"): 20, ("solid", "synthetic_solid"): 20,
                     ("blurred_pair", "transparent"): 10, ("blurred_pair", "synthetic_solid"): 10}


def test_external_composition_before_blur_and_normalization():
    config = load_config()
    config["compositor"] = "external"
    with pytest.raises(ValueError, match="compositor"):
        dataset(config=config, compositor="invalid")
    calls = []

    def compose(a, b, *, mode, rng):
        assert a.shape == b.shape == (3, 32, 32)
        assert a.min() >= 0 and b.max() <= 1
        calls.append(mode)
        image = torch.zeros_like(a)
        image[:, 16, 16] = 1
        return image

    data = dataset(config=config, compositor=compose)
    for kind in ("solid", "blurred_pair"):
        item = data[data.conditions.index(kind)]
        assert calls[-1] == item["mode"]
        pixel = item["image"][:, 16, 16].numpy() * np.array(_STD) + np.array(_MEAN)
        if kind == "solid":
            np.testing.assert_allclose(pixel, 1, atol=1e-6)
        else:
            assert (pixel < 0.99).all()


def test_epoch_sampler_updates_a_stale_worker_copy():
    main, worker = dataset(), dataset()
    for epoch in (3, 6):
        main.set_epoch(epoch)
        keys = list(EpochSampler(main))
        assert len(keys) == 100 and keys[5] == (epoch, 5)
        item, expected = worker[keys[5]], main[5]
        assert item["source_id"] == expected["source_id"]
        torch.testing.assert_close(item["image"], expected["image"])


def test_persistent_workers_match_plain_loader():
    config = load_config()
    config.update(batch_size=32, num_workers=1, pin_memory=False)
    train, dev = dataset(config=config), dataset("dev", config=config)
    loader, batches = persistent_loaders(train, dev, config)
    for epoch in (0, 1):
        train.set_epoch(epoch)
        for got, plain in zip(loader, DataLoader(train, batch_size=32), strict=True):
            torch.testing.assert_close(got["image"], plain["image"])
            assert got["condition"] == plain["condition"]
    for got, plain in zip(batches, DataLoader(dev, batch_size=32), strict=True):
        torch.testing.assert_close(got["image"], plain["image"])


def test_invalid_mix():
    config = load_config()
    config["specialized_mix"]["clean"] += 1
    with pytest.raises(ValueError, match="percentages"):
        dataset(config=config)


@pytest.mark.skipif(not Path("data/cifar-10-batches-py/data_batch_1").exists(),
                    reason="Local CIFAR-10 is unavailable")
def test_local_cifar_batches(tmp_path):
    config = load_config()
    config.update(split_path=tmp_path / "ids.json", num_workers=0, pin_memory=False)
    train, dev = build_loaders(config)
    assert not set(train.dataset.ids).intersection(dev.dataset.ids)
    assert Counter(train.dataset.conditions) == {
        "clean": 13500, "blur": 18000, "transparent": 4500,
        "solid": 4500, "blurred_pair": 4500,
    }
    for loader in (train, dev):
        batch = next(iter(loader))
        assert batch["image"].shape == (32, 3, 32, 32)
        assert batch["target"].shape == (32, 10)
        assert torch.isfinite(batch["image"]).all()
