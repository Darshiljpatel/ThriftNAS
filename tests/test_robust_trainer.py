"""No model forward, backward, optimizer steps or training runs in these tests."""

import csv

import pytest
import torch
from torch import nn

from scripts.train_robust import validate
from thriftnas.data.robustness import load_config
from thriftnas.trainers.robust_trainer import (
    atomic_save, average_pairs, condition_metrics, distill_loss, learning_rates, mixed_loss,
    phase_for, set_phase, update_average, write_csv,
)


def test_schedule_and_config():
    config = load_config()
    assert validate(config).name == "blur_a"
    settings = config["training"]
    assert [phase_for(i, settings) for i in range(7)] == (
        ["head"] + ["specialized"] * 4 + ["balanced"] * 2
    )
    with pytest.raises(ValueError):
        phase_for(7, settings)
    settings["accumulation_steps"] = 0
    with pytest.raises(ValueError, match="accumulation_steps"):
        validate(config)


@pytest.mark.parametrize("folder", ["release", "shared", "../other", "overlap_b"])
def test_output_protection(folder):
    config = load_config()
    config["output_dir"] = "results/robust_v1/" + folder
    with pytest.raises(ValueError, match="dedicated"):
        validate(config)


def test_frozen_batch_norm_and_unfreeze_scope():
    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.cells = nn.ModuleList([nn.BatchNorm2d(2) for _ in range(4)])
    model.backbone.classifier = nn.Linear(2, 10)
    model.presence_head = nn.Linear(2, 10)
    settings = load_config()["training"]
    set_phase(model, "head", settings)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert model.presence_head.weight.requires_grad
    set_phase(model, "specialized", settings)
    assert not model.backbone.classifier.weight.requires_grad
    for i, cell in enumerate(model.backbone.cells):
        assert cell.training == cell.weight.requires_grad == (i >= 2)


def test_loss_respects_partial_accumulation_and_all_pairs():
    target = torch.eye(10)[:3].clone()
    target[0, 3] = target[1, 5] = 1
    scores = torch.arange(30).reshape(3, 10).float() / 10
    kwargs = dict(weight=0.5, samples=3, singles=1)
    full = mixed_loss(scores, -scores, target, **kwargs)
    chunks = [slice(0, 2), slice(2, 3)]
    split = sum(mixed_loss(scores[s], -scores[s], target[s], **kwargs) for s in chunks)
    torch.testing.assert_close(split, full)
    pairs = mixed_loss(scores[:2], -scores[:2], target[:2], weight=0.5, samples=2, singles=0)
    expected = nn.functional.binary_cross_entropy_with_logits(scores[:2], target[:2])
    torch.testing.assert_close(pairs, expected)
    torch.testing.assert_close(full, nn.functional.binary_cross_entropy_with_logits(
        scores, target) + 0.5 * nn.functional.cross_entropy(-scores[2:], torch.tensor([2])))


def test_dev_scores_count_missing_and_extra_labels():
    scores = torch.tensor([[.9, .6], [.2, .3], [.8, .8], [.9, .1]])
    targets = torch.tensor([[1., 0], [0, 1], [1, 1], [1, 1]])
    clean, pair = condition_metrics(scores, targets, ["clean"] * 2 + ["tile_proxy"] * 2, .5)
    assert clean["single_top1"] == 1 and clean["exact_match"] == 0
    assert clean["extra_label_rate"] == .5
    assert pair["exact_match"] == .5 and pair["single_top1"] is None


def test_checkpoint_and_log_replacement(tmp_path):
    path = tmp_path / "checkpoint.pt"
    for epoch in (1, 2):
        atomic_save({"epoch": epoch, "model_state": {"x": torch.ones(2)}}, path)
    assert torch.load(path, weights_only=True)["epoch"] == 2
    assert not list(tmp_path.glob("*.tmp"))
    log = tmp_path / "history.csv"
    rows = [{"epoch": 1}, {"epoch": 2}]
    write_csv(log, rows)
    write_csv(log, rows)
    assert list(csv.DictReader(log.read_text().splitlines())) == [{"epoch": "1"}, {"epoch": "2"}]


def test_distillation_matches_ranking():
    reference = torch.tensor([[4., 0, 0], [0, 4, 0]])
    kwargs = dict(weight=.5, count=2)
    # Presence scores may differ by a constant shift at no cost.
    assert distill_loss(reference - 3, reference, **kwargs).item() == pytest.approx(0, abs=1e-6)
    assert distill_loss(-reference, reference, **kwargs) > .1


def test_average_tracks_weights_and_statistics():
    average, model = nn.BatchNorm1d(2), nn.BatchNorm1d(2)
    model.weight.data.fill_(3)
    model.running_mean.fill_(10)
    model.num_batches_tracked.fill_(7)
    update_average(average_pairs(average, model), .9)
    torch.testing.assert_close(average.weight.data, torch.full((2,), 1.2))
    torch.testing.assert_close(average.running_mean, torch.ones(2))
    assert average.num_batches_tracked == 7


def test_cosine_rates_are_optional():
    plain = {"head_lr": .1, "backbone_lr": .01}
    assert learning_rates(5, 10, plain) == (.1, .01)
    assert learning_rates(0, 10, {**plain, "cosine": True}) == (.1, .01)
    assert learning_rates(5, 10, {**plain, "cosine": True}) == pytest.approx((.05, .005))
