"""Evaluation rules, Grad-CAM and demo tab. No weights are trained or modified."""

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import evaluate_robust as ev
from thriftnas.models.robust_net import initialize
from thriftnas.utils.gradcam import class_maps, explain, overlay
from thriftnas.utils.robust_dashboard import render_input


GROUPS = np.array(["clean", "blur", "transparent", "solid", "blurred_pair"])
KINDS = np.array(["clean", "gaussian", "transparent", "solid", "blurred_solid"])
TRUTH = np.array([[1, 0, 0]] * 2 + [[1, 1, 0]] * 3, dtype=bool)


class FakeSource:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.targets = [i % 10 for i in range(20)]
        self.images = [Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
                       for _ in self.targets]

    def __getitem__(self, idx):
        return self.images[idx], self.targets[idx]


@pytest.fixture(scope="module")
def model():
    return initialize()


def test_build_set_is_balanced_and_repeatable():
    images, target, groups, kinds = ev.build_set(FakeSource(), range(20), 1, per_pair=2)
    assert {g: int((groups == g).sum()) for g in np.unique(groups)} == {
        "clean": 20, "blur": 20, "transparent": 90, "solid": 90, "blurred_pair": 90}
    assert (kinds == "gaussian").sum() == (kinds == "motion").sum() == 10
    for group in ("transparent", "solid", "blurred_pair"):
        rows = target[groups == group]
        assert (rows.sum(1) == 2).all() and (rows.sum(0) == 18).all()
    assert torch.equal(images, ev.build_set(FakeSource(), range(20), 1, per_pair=2)[0])


def test_softmax_selection_always_keeps_top_one():
    scores = np.array([[.2, .15, .1], [.5, .45, .05]])
    assert ev.select(scores, .4, softmax=True).tolist() == [
        [True, False, False], [True, True, False]]


def test_metrics_count_extras_misses_and_abstentions():
    scores = np.array([[.9, .8, .1], [.9, .1, .1], [.9, .8, .1], [.9, .1, .1], [.1, .1, .1]])
    row = ev.metrics(scores, ev.select(scores, .5), TRUTH, GROUPS, KINDS)
    assert (row["clean"], row["blur"], row["transparent"], row["solid"]) == (0, 1, 1, 0)
    assert row["extra"] == .5 and row["abstain"] == .2 and row["false_positive"] == .2
    assert row["missed_second"] == pytest.approx(1 / 3)
    assert row["quality"] == .5 and row["worst"] == 0


def test_calibration_respects_extra_label_limit():
    # Low thresholds solve every pair but add a second label to each single.
    scores = np.array([[.9, .4, .1]] * 5)
    assert ev.calibrate(scores, TRUTH, GROUPS, KINDS) > .4


def test_choice_applies_guardrails_then_worst_condition():
    row = dict(extra=.04, clean_top1=.95, quality=.30, worst=.05)
    a, b, c, _ = ev.CANDIDATES
    rows = {a: row, b: {**row, "quality": .295, "worst": .08},
            c: {**row, "quality": .60, "extra": .06}}
    assert ev.choose(rows, .96) == (b, [a, b])
    assert ev.choose(rows, .98) == (None, [])
    rows[b]["quality"] = .28
    assert ev.choose(rows, .96)[0] == a


def test_test_split_and_release_are_guarded(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RELEASE", tmp_path)
    with pytest.raises(SystemExit, match="No release"):
        ev.evaluate_test("cpu")
    (tmp_path / "test").mkdir()
    with pytest.raises(SystemExit, match="only once"):
        ev.evaluate_test("cpu")


def test_photo_labels_reject_typos(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    labels = tmp_path / "labels.csv"
    labels.write_text("file,first,second\na.png,Dog,\n", encoding="utf-8")
    assert ev.read_photo_labels(tmp_path) == [("a.png", ["dog"])]
    labels.write_text("file,first,second\na.png,car,dog\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="line 2"):
        ev.read_photo_labels(tmp_path)


def test_gradcam_matches_the_real_forward_pass(model):
    torch.manual_seed(0)
    inputs = torch.randn(1, 3, 32, 32)
    maps, logits = class_maps(model, inputs, [1, 5])
    with torch.no_grad():
        expected = model(inputs)[0][0]
    torch.testing.assert_close(logits, expected)
    # Average pooling plus a linear head: each signed map must sum to logit - bias.
    torch.testing.assert_close(maps.sum((1, 2)), (expected - model.presence_head.bias)[[1, 5]],
                               atol=1e-4, rtol=1e-4)
    assert not torch.equal(maps[0], maps[1])
    assert all(p.grad is None for p in model.parameters())


def test_explain_and_overlay(model):
    figures, elapsed = explain(model, Image.new("RGBA", (70, 42), "red"), ["dog", "ship"])
    assert [label for _, label in figures] == ["dog", "ship"] and elapsed > 0
    assert figures[0][0].size == (373, 224)
    heat = np.zeros((8, 8))
    heat[:, :4] = 1
    pixels = np.asarray(overlay(Image.new("RGB", (64, 64)), heat)).sum(2)
    assert pixels[:, :24].mean() > pixels[:, 40:].mean()


def test_opaque_foreground_position():
    rear, front = Image.new("RGB", (60, 60), "black"), Image.new("RGB", (30, 30), "white")
    left = render_input(rear, front, .5, 0, "left")
    assert left.getpixel((18, 30)) == (255, 255, 255) and left.getpixel((55, 30)) == (0, 0, 0)
    right = render_input(rear, front, .5, 0, "right")
    assert right.getpixel((41, 30)) == (255, 255, 255) and right.getpixel((4, 30)) == (0, 0, 0)


def test_app_keeps_existing_tabs_and_explains(monkeypatch):
    pytest.importorskip("gradio")
    import app

    # Drawing the cells would rewrite tracked figures.
    monkeypatch.setattr(app, "get_genotype_diagrams", lambda: (None, None))

    labels = [block.label for block in app.create_app().blocks.values()
              if type(block).__name__ == "Tab"]
    assert len(labels) == 5
    assert all(any(name in label for label in labels) for name in (
        "Classify", "Compare All Models", "Results", "Search Replay", "Blur & Overlap"))
    from thriftnas.utils.robust_inference import load_predictor

    image = Image.new("RGB", (32, 32), "blue")
    predictor = load_predictor()
    result = predictor.predict(image, "single")
    original, figures, note = app.explain_robust(predictor.model, image, result, True)
    assert len(original) == 3 and 1 <= len(figures) <= 2 and "ms" in note


def test_failed_candidate_cannot_be_packaged(tmp_path, monkeypatch):
    import json

    report = {"sha256": {"overlap_b/balanced": "unused"}, "passed_guardrails": []}
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    release = tmp_path / "release"
    monkeypatch.setattr(ev, "RELEASE", release)
    with pytest.raises(SystemExit, match="Release blocked"):
        ev.package("overlap_b/balanced", tmp_path)
    assert not release.exists()


def test_dashboard_selects_and_compares_both_models(monkeypatch):
    gr = pytest.importorskip("gradio")
    from thriftnas.utils.robust_dashboard import TEAM_REPORTS, build_dashboard

    models = list(TEAM_REPORTS)
    for path in TEAM_REPORTS.values():
        assert path.is_file()
    image = Image.new("RGB", (32, 32), "blue")
    seen = []

    def explain(model, rendered, result, enabled):
        seen.append((model, rendered, result, enabled))
        return {}, [], ""

    with gr.Blocks(analytics_enabled=False):
        classify = build_dashboard(explain=explain)
    for name in models:
        preview, scores, text, *_ = classify(
            image, None, .5, 0, "adaptive", "blend", name, True, True
        )
        assert all(label in text for label in models)
        assert len(scores) == 10 and seen[-1][1] is preview
        assert seen[-1][2]["policy"] == "adaptive"
    assert seen[0][0] is not seen[1][0]
