# ThriftNAS | Dual-GPU implementation checklist

**Darshil · Steps 1–4 and the seven-epoch run are complete. Steps 6–7 have a working development implementation. Final model selection is pending.**

The [shared implementation at a70d14a](https://github.com/Darshiljpatel/ThriftNAS/commit/a70d14ad36d940003e9bcd31434e17be74958236) is the starting point for both candidates. Use `origin/main` as the base for personal branches and record the Git commit used for each run.

**Current evidence** — The seven-epoch `blur_a` run produced both phase snapshots. Epoch 7 recovered 10.9% of development pairs at threshold 0.5. The separate four-cell refinement reached 13.1% at epoch 3. Epoch 7 tied that score and triggered early stopping. Keep refinement separate from the original A/B comparison. Priyansh’s local results have not been verified here.

### Refined checkpoint benchmark

The local report at `results/robust_v1/benchmark/report.json` uses a frozen copy of refinement epoch 3. The following results use calibrated thresholds and 600 pairs from the comparison subset. The earlier 13.1% used all 3,000 development pairs and a fixed threshold. Do not compare the two figures directly.

| Policy | Threshold | Pairs correct | Blur exact match | Extra labels on singles | Mean CPU |
|---|---:|---:|---:|---:|---:|
| One view | 0.55 | 69/600 | 80.5% | 5.25% | 47.29 ms |
| Always three | 0.60 | 61/600 | 77.5% | 3.75% | 125.31 ms |
| Adaptive | 0.55 | 74/600 | 82.0% | 3.75% | 61.95 ms |

Adaptive requested extra views for 17.6% of inputs. The pair gain of 0.83 percentage points missed the two-point goal. Clean top-1 was 95% for one view and 94% for adaptive, below the 96% minimum from the original model’s 98%. Keep one view as a development fallback. No policy qualified for release. Timing overlapped with other work on the laptop and should be repeated under idle conditions.

## Finished and available to both teammates

- [x] **1 · Data and blur.** Gaussian and motion blur, repeatable severity, ten-class presence labels and a seed-42 split of 45,000 adaptation and 5,000 development images. Generate split IDs locally on each laptop.
- [x] **2 · Mixed data pipeline.** Both candidate recipes, same-split pairing, transparent blends, synthetic opaque overlaps, blurred pairs and a shared balanced finish.
- [x] **3 · Training code.** CUDA, AMP, gradient accumulation, staged unfreezing, auxiliary loss on singles, checkpoint recovery and per-condition CSV logging implemented. Darshil completed the seven-epoch recipe and resumed refinement from epoch 3.
- [x] **4 · Shared model and integration.** Feature extraction, multi-label head, strict loader, shared starting checkpoint and both GPU configurations are in Git. Neither teammate needs to recreate these files.

**Initial integration** — 36 robustness tests passed. Both configurations passed inference on 32 images each on the RTX 3050. Original classifier outputs matched. Synthetic opaque examples use elliptical masks. Evaluate real occlusion separately.

## Next actions by owner

| Step | Darshil · GPU A | Priyansh · GPU B |
|---|---|---|
| 5 · Training | Share candidate A checkpoints and logs. | Run the overlap-focused recipe and check exact pair match, missed second labels and false positives. |
| 6 · Inference and explanations | Recalibrate the selected checkpoint after comparison. | Build per-class Grad-CAM in `thriftnas/utils/gradcam.py` and the evaluation harness in `scripts/evaluate_robust.py`. |
| 7 · Demo and performance | Repeat CPU timings on an idle presentation laptop. | Embed the dashboard and heatmaps in `app.py`. Keep existing tabs intact. |

### Darshil checklist

- [x] Run candidate A. Both phase snapshots, logs and run identity are in `results/robust_v1/blur_a/`.
- [x] Implement and test adaptive inference, single-view and always-three-view policies.
- [x] Build the CPU benchmark, plot and standalone Gradio dashboard.
- [ ] Share artifacts, compare against candidate B and repeat timings with other compute jobs stopped.

### Run the dashboard

Phase 1 integration supports both trained candidates. In the **Blur & Overlap**
tab of `app.py`, choose Darshil’s refined model or Priyansh’s balanced model.
Enable comparison to see both predictions on the same input and enable Grad-CAM
to explain the selected model’s output. Each model uses its own benchmark report.
The current development evaluation approved no release candidate.

Use a separate PowerShell terminal in the repository. The dashboard reads the checkpoint recorded in `results/robust_v1/benchmark/report.json`. It verifies the file checksum and uses CPU inference. It does not update the model.

```powershell
.\.venv\Scripts\python.exe -m thriftnas.utils.robust_dashboard
```

Open `http://127.0.0.1:7861`. If the optional UI dependencies are missing, install the project with `pip install -e ".[dashboard]"`.

**Priyansh integration** — Inside a Gradio tab, call `build_dashboard()` from `thriftnas.utils.robust_dashboard`. Alternatively call `predict_robust(pil_image, policy="adaptive")` from `thriftnas.utils.robust_inference`. The result includes `labels`, `scores`, `status`, `views`, `policy` and `latency_ms`. Empty labels mean uncertain or ambiguous. Pass only the rendered image. The dashboard needs the report and its exact referenced checkpoint.

**Benchmarking** — For a new candidate use a stable checkpoint and its own output directory. Example for the completed seven-epoch run:

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_robust --checkpoint results/robust_v1/blur_a/balanced.pt --out results/robust_v1/benchmark_a
.\.venv\Scripts\python.exe -m thriftnas.utils.robust_dashboard --report results/robust_v1/benchmark_a/report.json
```

The benchmark separates the 5,000 development source IDs into 4,000 calibration and 1,000 comparison IDs before composing images. Earlier checkpoint selection used the development set, so these are exploratory metrics. Use the official test split only for the final frozen model. The CPU comparison repeats each policy on the same 500 inputs after 20 warmups, with no cached predictions. The adaptive policy must beat single-view pair exact match by at least two percentage points within 1.5× mean time, stay within two points of original clean top-1 and keep extra labels at or below 5%. A single-view fallback can also miss quality targets.

### Priyansh’s assigned work already completed by Darshil

- [x] `thriftnas/models/robust_net.py` — Added the multi-label classification head and shared model loader.
- [x] `thriftnas/models/retrain_net.py` — Exposed shared features while preserving the original classifier’s outputs.
- [x] `thriftnas/data/overlap.py` — Implemented transparent blends and synthetic solid overlaps using elliptical masks.
- [x] `configs/robust_overlap.yaml` — Configured Priyansh’s overlap-focused candidate B.
- [x] `results/robust_v1/shared/initial.pt` — Saved the trained backbone and newly initialized presence head for both teammates.
- [x] Verified GPU inference for both configurations on Darshil’s laptop. All 36 robustness tests passed.

**Priyansh can reuse these files from `main`.** Verify the setup on your laptop before starting candidate B training. Use the shared checkpoint without regenerating it.

### Priyansh checklist

- [ ] Start a personal branch from the shared implementation. See [setup and existing-branch instructions](ROBUSTNESS_TRAINER_HANDOFF.md).
- [ ] Verify the initial checkpoint and local data, run candidate B and share both snapshots, logs and run identity from `results/robust_v1/overlap_b/`.
- [ ] Implement evaluation, Grad-CAM and the Gradio tab. Keep explanation time separate from prediction latency.

## Step 5 commands

Run from the repository root in PowerShell. Both laptops need local CIFAR-10 data and CUDA-enabled PyTorch. Use the committed checkpoint without regenerating it.

**Setup and checks only** — Each person runs these locally. Confirm the GPU tests passed without skips. Compare the split and initial checkpoint hashes across laptops.

```powershell
.\.venv\Scripts\python.exe -m thriftnas.data.robustness
Get-FileHash data/robust_v1/split_ids.json, results/robust_v1/shared/initial.pt
.\.venv\Scripts\python.exe -m pytest -q tests/test_robust_integration.py -rs
```

**Darshil only · starts training**

```powershell
.\.venv\Scripts\python.exe -m scripts.train_robust --config configs/robust_blur.yaml
```

**Priyansh only · starts training**

```powershell
.\.venv\Scripts\python.exe -m scripts.train_robust --config configs/robust_overlap.yaml
```

Append `--check` for a readiness check without training. For an interrupted run with a completed epoch, append `--resume` to the original command. Keep the run configuration and initial weights unchanged. See the [trainer handoff](ROBUSTNESS_TRAINER_HANDOFF.md) for recovery details.

## Shared experiment settings

Keep the same code, seed, starting weights and development images. Each candidate learns both tasks. Each teammate runs their own seven epochs independently. Compare the resulting four snapshots and choose one model for the demo.

| Training mix | Clean singles | Blurred singles | Transparent pairs | Solid overlaps | Blurred pairs |
|---|---:|---:|---:|---:|---:|
| A · Darshil | 30% | 40% | 10% | 10% | 10% |
| B · Priyansh | 30% | 10% | 20% | 30% | 10% |
| Balanced finish · both | 30% | 25% | 15% | 20% | 10% |

Split blurred pairs evenly between transparent and solid examples. Use distinct class pairs and vary which object appears in front. If using overlapping image tiles while masks are unavailable, label the experiment as a tile proxy.

**Initial schedule per GPU** — Train the presence head for one epoch with the backbone frozen, then unfreeze the last two cells for four epochs using A or B. Continue from each laptop’s own checkpoint for two balanced epochs with the same trainable layers. Start with AdamW, head LR 0.001, backbone LR 0.0001, weight decay 0.0001 and drop path disabled. Keep frozen batch normalization layers in eval mode. Use binary cross-entropy with logits on every example plus 0.5 times the original classifier’s cross-entropy on singles only. Skip that auxiliary term for an all-pair batch.

**Separate outputs** — Darshil writes to `results/robust_v1/blur_a/`. Priyansh writes to `results/robust_v1/overlap_b/`. After successful training, expect `specialized.pt`, `balanced.pt`, `config.yaml`, `history.csv`, `dev_metrics.csv` and the split identifier. Each person delivers both checkpoints. Never overwrite the other laptop’s files or the existing published metrics.

## Pending joint work | 4–6 hours each

| Task | Darshil | Priyansh | Time each |
|---|---|---|---:|
| Integration | Validate data and trainer with the shared model. | Validate checkpoint reload and demo inputs. | 1–2 h |
| Evaluation | Supply 15 real pair photos and 10 single controls. Run CPU timings. | Supply another 15 pairs and 10 controls. Run the common scoring script. | 2 h |
| Release and rehearsal | Present blur results and the accuracy–latency comparison. | Present overlap results, heatmaps and live uploads. | 1–2 h |

### How to choose the final model

1. Compare both specialized and both balanced checkpoints in single-pass mode on the same development inputs. Calibrate thresholds using the same procedure for each. Include the original λ = 0.01 model as the baseline. Never force two labels on every image.
2. First check that clean top-1 accuracy is within two percentage points of the matched original and at most 5% of single images receive extra labels. Among qualifying models, choose the highest equal-weight average of blurred-single exact match, transparent-pair exact match, solid-pair exact match and blurred-pair exact match. An exact match means all true labels with no extras. Count abstentions as misses. Record individual scores so a weak condition stays visible.
3. If performance differs by less than one percentage point, prefer the model with the stronger worst condition, then the lower measured CPU latency. If none qualifies, keep the original as the fallback and adjust the weaker condition on development data. Do not average weights or pick a winner using final test results.
4. Darshil calibrates adaptive inference on the selected model. Enable it by default only if pair exact match improves by at least two percentage points within 1.5× mean single-pass CPU time while retaining the clean guardrails. Otherwise show the measured comparison and keep one pass as default.
5. Priyansh packages the selected model, class order, preprocessing settings, thresholds and source run ID in `results/robust_v1/release/`. Freeze settings, evaluate once on the official test split and held-out real photos, and run the existing and new tests. Demonstrate a clean image, blur, a visible pair, a blurred pair and an honest failure case. Keep all comparisons on the same presentation laptop.
