import random

import numpy as np
import pytest
import torch
from torchvision.transforms import functional as TF

from thriftnas.data.blur import gaussian_blur, motion_blur, random_blur
from thriftnas.data.robustness import presence_target, save_split, split_ids


def test_shared_split(tmp_path):
    labels = np.arange(50_000) % 10
    ids = split_ids(labels)
    assert ids == split_ids(labels, seed=42)
    assert sorted(ids["train"] + ids["dev"]) == list(range(50_000))
    assert np.bincount(labels[ids["dev"]]).tolist() == [500] * 10
    assert np.bincount(labels[ids["train"]]).tolist() == [4500] * 10
    path = tmp_path / "split.json"
    save_split(ids, path)
    save_split(ids, path)
    with pytest.raises(ValueError, match="differs"):
        save_split(split_ids(labels, seed=43), path)


def test_no_test_split_or_unbalanced_input():
    for labels in (np.arange(10_000) % 10, np.zeros(50_000)):
        with pytest.raises(ValueError):
            split_ids(labels)


def test_labels():
    assert presence_target(5).sum() == 1
    assert presence_target(1, 5).tolist() == [0, 1, 0, 0, 0, 1, 0, 0, 0, 0]
    for invalid in (-1, 5, 10):
        with pytest.raises(ValueError):
            presence_target(5, invalid)


@pytest.mark.parametrize("sigma", [0.4, 1.0, 1.5])
def test_matches_diagnostic(sigma):
    x = torch.rand(2, 3, 32, 32)
    torch.testing.assert_close(gaussian_blur(x, sigma), TF.gaussian_blur(x, 5, sigma))


@pytest.mark.parametrize("angle", [0, 45, 90, 135])
@pytest.mark.parametrize("length", [3, 5])
def test_motion(angle, length):
    x = torch.zeros(3, 32, 32)
    x[0, 16, 16] = 1
    out = motion_blur(x, length, angle)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert out.count_nonzero() == length
    assert out[0].sum().item() == pytest.approx(1)
    assert out[1:].count_nonzero() == 0
    row, col = {0: (16, 17), 45: (17, 17), 90: (17, 16), 135: (17, 15)}[angle]
    assert out[0, row, col] > 0


def test_repeatable_blurred_pair():
    a, b = torch.rand(2, 3, 32, 32)
    pair = 0.4 * a + 0.6 * b
    result = random_blur(pair, random.Random(42))
    assert not torch.equal(result, pair)
    assert torch.equal(result, random_blur(pair, random.Random(42)))


def test_invalid_blur():
    x = torch.zeros(3, 32, 32)
    with pytest.raises(ValueError):
        gaussian_blur(x, 0)
    with pytest.raises(ValueError):
        motion_blur(x, 4)
    with pytest.raises(ValueError):
        gaussian_blur(x.byte())
