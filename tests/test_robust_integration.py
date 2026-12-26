"""Step 4 checks. All model calls use eval mode without gradients."""

import random
from collections import Counter
from pathlib import Path

import pytest
import torch

from scripts.train_robust import validate
from thriftnas.data.overlap import compose
from thriftnas.data.robustness import build_loaders, load_config
from thriftnas.models.robust_net import initialize, load_robust_model
from thriftnas.trainers.robust_trainer import mixed_loss


@pytest.mark.parametrize("mode", ["solid", "transparent"])
def test_composition(mode):
    a, b = torch.zeros(3, 32, 32), torch.ones(3, 32, 32)
    for seed in range(20):
        merged = compose(a, b, mode=mode, rng=random.Random(seed))
        assert torch.equal(merged, compose(a, b, mode=mode, rng=random.Random(seed)))
        if mode == "solid":
            coverage = merged.mean().item()
            assert .20 < min(coverage, 1 - coverage) < .42
            assert merged.min() >= 0 and merged.max() <= 1
            # Antialiased resizing of a constant can round a few ULPs below one.
            torch.testing.assert_close(merged, merged.round(), atol=1e-6, rtol=0)
        else:
            assert .35 <= merged.min() <= merged.max() <= .65
    assert a.max() == 0 and b.min() == 1


@torch.inference_mode()
def test_shared_checkpoint_preserves_archived_logits():
    config = load_config()
    model = load_robust_model(config["initial_checkpoint"])
    baseline = initialize()
    for name, param in baseline.state_dict().items():
        assert torch.equal(param, model.state_dict()[name])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    backbone = model.backbone
    inputs = torch.randn(2, 3, 32, 32, device=device)
    # Original computation before extracting forward_features().
    s0 = s1 = backbone.stem(inputs)
    for cell in backbone.cells:
        s0, s1 = s1, cell(s0, s1, 0.0)
    expected = backbone.classifier(backbone.global_pool(s1).flatten(1))
    presence, original = model(inputs)
    assert presence.shape == original.shape == (2, 10)
    torch.testing.assert_close(expected, original)
    torch.testing.assert_close(backbone(inputs), original)


@pytest.mark.skipif(not torch.cuda.is_available() or not Path("data/cifar-10-batches-py").exists(),
                    reason="Optional GPU check requires local CIFAR-10")
@pytest.mark.parametrize("candidate", ["blur", "overlap"])
@torch.inference_mode()
def test_candidate_gpu_inference(candidate, tmp_path):
    config = load_config(f"configs/robust_{candidate}.yaml")
    assert validate(config).name == {"blur": "blur_a", "overlap": "overlap_b"}[candidate]
    config.update(split_path=tmp_path / "ids.json", num_workers=0)
    train, dev = build_loaders(config, compositor=compose)
    assert Counter(train.dataset.conditions) == {
        k: 450 * p for k, p in config["specialized_mix"].items()
    }
    assert len(dev.dataset) == 5000
    batch = next(iter(train))
    assert set(batch["target"].sum(1).tolist()) == {1., 2.}
    model = load_robust_model(config["initial_checkpoint"], device="cuda")
    assert not model.training
    targets = batch["target"].cuda()
    with torch.autocast("cuda", enabled=config["training"]["amp"]):
        outputs = model(batch["image"].cuda())
        assert all(x.shape == (32, 10) for x in outputs)
        loss = mixed_loss(*outputs, targets, weight=0.5, samples=len(targets),
                          singles=int((targets.sum(1) == 1).sum()))
    assert torch.isfinite(loss) and not loss.requires_grad
