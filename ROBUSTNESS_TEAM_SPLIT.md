# ThriftNAS robustness upgrade | Team responsibilities

Darshil owns what the model learns. Priyansh owns how the application uses the model and measures inference cost. Both can work in parallel against the interface below. Keep the original λ = 0.01 results and demo tabs intact. Use [the technical plan](ROBUSTNESS_IMPLEMENTATION_PLAN.md) for training settings, evaluation targets and experiments.

## Darshil — training and recognition quality

| Work | Deliverable | Hours |
|---|---|---:|
| Data and augmentation | Separate source IDs before pairing. Generate clean singles, Gaussian and motion blur, transparent blends, solid overlaps and blurred pairs. Save reproducible examples and labels. | 4–5 |
| Multi-label model | Load the existing λ = 0.01 weights strictly. Expose backbone features and add a ten-class presence head. Preserve original logits and verify one- and two-label targets. | 3–4 |
| Fine-tuning | Train with mixed batches, monitor clean accuracy and false positives, select a checkpoint on development data and confirm it reloads on CPU. | 4–5 |
| Accuracy evaluation | Compare original and upgraded predictions on identical images. Report single-image accuracy, exact pair match, false second labels and failure cases by condition. | 3–4 |
| **Individual total** | **Active work only, excluding unattended GPU time** | **14–18** |

**Own these files**

- `configs/robustness.yaml`, `thriftnas/data/robustness.py`
- `thriftnas/models/retrain_net.py`, `thriftnas/models/robust_net.py`
- `scripts/train_robust.py`, `scripts/evaluate_robust.py`, `tests/test_robustness.py`

**Hand off** the model loader, a development sample pack, class order and preprocessing first. Deliver `results/robust_v1/best.pt`, `config.yaml`, `split_ids.json`, `history.csv` and the final accuracy table. Keep test labels separate from the app. Present the training method and measured recognition results.

## Priyansh — adaptive inference, visualization and demo

| Work | Deliverable | Hours |
|---|---|---:|
| Gradio simulator | Add a Blur & Overlap tab with uploads, blur, transparency and position controls. Compare original and robust predictions on exactly the same rendered image. | 4–5 |
| Adaptive inference | Calibrate label and retry thresholds on development data. Handle one label, two labels and uncertainty. Retry uncertain inputs with two crops and combine scores. | 4–5 |
| Grad-CAM | Generate a separate heatmap for each selected class using the final spatial features before pooling. Label these as visual explanations of the full-image pass. | 3–5 |
| CPU profiling and dashboard | Compare one pass, always three views and selective retries. Display latency, retry rate, number of views and measured savings or overhead. | 3–4 |
| **Individual total** | **Working demo, inference tests and performance plot** | **14–19** |

**Own these files**

- `app.py`, `thriftnas/utils/robust_inference.py`, `thriftnas/utils/gradcam.py`
- `scripts/benchmark_robust.py`, `tests/test_robust_inference.py` and demo dependencies

**Hand off** the prediction function, `results/robust_v1/thresholds.json`, `latency.csv`, comparison plot and offline launch instructions. Present the live demo and explain when extra computation helps.

## Interface for parallel work

| Boundary | Agreement |
|---|---|
| Model | Darshil supplies `load_robust_model(path, device)`. Calling the loaded model on normalized RGB tensors of shape [B, 3, 32, 32] returns raw presence logits of shape [B, 10]. Use the existing `CLASSES` order. Priyansh applies sigmoid once. |
| Grad-CAM | Darshil exposes `model.backbone.cells[-1]`. Priyansh runs a separate gradient-enabled pass with the model in eval mode. Exclude heatmap generation from inference timings and show its cost separately. |
| Demo | Priyansh supplies `predict_robust(image, policy)` returning labels, all ten scores, status, views used and latency in milliseconds. Only the rendered image reaches the predictor. Never pass source labels or slider settings. |
| Evaluation | Darshil calls Priyansh’s predictor for each policy. Priyansh owns threshold selection and timing. Both use the same frozen checkpoint, thresholds and input IDs for the final comparison. |

Priyansh can build the UI and test routing with fixed mock scores while Darshil trains. Use the original backbone for early heatmap tests. Remove mock predictions before integration. Darshil can evaluate raw model outputs independently while the demo is being built.

## Joint work — 4–6 hours each

- **Integration and regression tests, 1–2 hours.** Verify a clean image can yield one class, a visible pair can yield both, uncertain inputs can abstain and a retry never exceeds three views. Confirm existing tabs still work.
- **Validation, 2 hours.** Each person contributes 15 independent two-object photos and 10 single-object controls. Agree on labels before prediction. Separate real occlusion results from transparent blends. Freeze settings before final evaluation. Count an abstention as a missed exact match.
- **Demo rehearsal, 1–2 hours.** Restart offline on the presentation laptop. Show a clean image, a blurred image, an overlapping pair and a difficult real photo. Include one failure case. Darshil explains accuracy and Priyansh explains latency.

**Release decision.** Keep the single-pass model available. Enable adaptive inference by default only if development pair accuracy improves by at least two percentage points within 1.5× the mean single-pass CPU time and the clean-image guardrails hold. Calculate savings against the measured always-three-view policy. If retries fail the target, show that result and use single-pass recognition. If time runs short, prioritize recognition and honest evaluation over heatmaps and dashboard polish.

**Total active effort** is 18–24 hours for Darshil and 18–25 hours for Priyansh, including joint work. These are estimates. Additional training experiments may extend elapsed time.
