"""Deterministic inference tests. These do not train or modify any weights."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.benchmark_robust import calibrate, choose_default, metrics
from thriftnas.utils.robust_dashboard import render_input
from thriftnas.utils.robust_inference import (
    POLICIES, Predictor, crop_views, fuse, interpret, load_predictor, retry,
)


class FakeModel(torch.nn.Module):
    def __init__(self, second):
        super().__init__()
        self.calls = []
        self.second = second

    def forward(self, batch):
        assert not torch.is_grad_enabled()
        assert batch.shape[1:] == (3, 32, 32)
        self.calls.append(len(batch))
        scores = torch.full((len(batch), 10), .01)
        scores[:, 1] = .95
        scores[:, 5] = self.second if len(batch) == 1 else .9
        return torch.logit(scores), None


SETTINGS = {"threshold": .5, "low": .45, "band": .1}


@pytest.mark.parametrize("policy,second,calls", [
    ("single", .48, [1]), ("adaptive", .05, [1]),
    ("adaptive", .48, [1, 2]), ("always", .05, [1, 2]),
])
def test_predictor_routing(policy, second, calls):
    model = FakeModel(second)
    predictor = Predictor(model, {name: SETTINGS for name in POLICIES})
    result = predictor.predict(Image.new("RGBA", (70, 42)), policy)
    assert model.calls == calls and result["views"] == sum(calls)
    assert result["latency_ms"] >= 0
    assert result["labels"] == (["automobile", "dog"] if second == .48 and policy == "adaptive"
                                else ["automobile"])


def test_thresholds_and_abstention():
    scores = np.array([[.1, .2, .3], [.9, .8, .7], [.9, .8, .01]])
    assert retry(scores, SETTINGS).tolist() == [True, True, False]
    assert interpret(scores[0], .5)["status"] == "uncertain"
    assert interpret(scores[1], .5)["status"] == "ambiguous"
    assert interpret(scores[1], .5)["labels"] == []
    np.testing.assert_allclose(fuse(*scores), [.42, .44, .46])


def test_crops_and_render():
    assert crop_views(Image.new("RGB", (12, 8)))[0].size == (9, 8)
    assert crop_views(Image.new("RGB", (8, 12)))[1].size == (8, 9)
    image = render_input(Image.new("L", (32, 32)), Image.new("RGB", (80, 40), "white"), .5, 0)
    assert image.getpixel((0, 0)) == (127, 127, 127)


def test_checkpoint_guard(tmp_path):
    file = tmp_path / "weights.pt"
    file.write_bytes(b"changed")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"checkpoint": str(file), "sha256": "different"}))
    with pytest.raises(ValueError, match="changed"):
        load_predictor(report)


def test_calibration_and_exact_match():
    groups = np.array(["clean", "blur", "solid", "transparent", "blurred_pair"])
    truth = np.array([[1, 0, 0]] * 2 + [[1, 1, 0]] * 3, dtype=bool)
    scores = np.where(truth, .9, .05)
    policies = calibrate(scores, scores, scores, truth, groups)
    assert set(policies) == set(POLICIES)
    scores[-1] = [.8, .8, .8]
    row = metrics(scores, truth, groups, .5)
    assert row["pair"] == pytest.approx(2/3) and row["abstain"] == .2
    assert row["extra"] == 0 and row["clean_top1"] == 1


def test_adaptive_default_requires_both_gain_and_budget():
    row = dict(pair=.14, mean_ms=14, extra=.04, clean_top1=.94)
    rows = {"adaptive": row, "single": dict(pair=.10, mean_ms=10)}
    assert choose_default(rows, .95) == "adaptive"
    for key, value in [("mean_ms", 16), ("extra", .06), ("clean_top1", .90), ("pair", .11)]:
        assert choose_default({**rows, "adaptive": {**row, key: value}}, .95) == "single"


def test_calibration_still_limits_extras_when_clean_top1_misses_target():
    groups = np.array(["clean", "blur", "solid", "transparent", "blurred_pair"])
    truth = np.array([[1, 0, 0]] * 2 + [[1, 1, 0]] * 3, dtype=bool)
    scores = np.array([[.4, .8, .1]] * 5)
    policies = calibrate(scores, scores, truth.astype(float), truth, groups)
    assert all(p["threshold"] > .4 for p in policies.values())
