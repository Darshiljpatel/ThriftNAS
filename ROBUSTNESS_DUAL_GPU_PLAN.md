# ThriftNAS | Dual-GPU implementation checklist

**26 December 2026 · Steps 1–4 complete · Step 5 pending**

The [shared implementation at a70d14a](https://github.com/Darshiljpatel/ThriftNAS/commit/a70d14ad36d940003e9bcd31434e17be74958236) is the starting point for both candidates. Use `origin/main` as the base for personal branches and record the Git commit used for each run.

**Current evidence** — The shared checkpoint contains the trained λ = 0.01 backbone and a newly initialized presence head. Only `shared/initial.pt` is present under `results/robust_v1/` in this checkout. No candidate training results have been verified. Priyansh’s local progress must be confirmed on his laptop.

## Finished and available to both teammates

- [x] **1 · Data and blur.** Gaussian and motion blur, repeatable severity, ten-class presence labels and a seed-42 split of 45,000 adaptation and 5,000 development images. Generate split IDs locally on each laptop.
- [x] **2 · Mixed data pipeline.** Both candidate recipes, same-split pairing, transparent blends, synthetic opaque overlaps, blurred pairs and a shared balanced finish.
- [x] **3 · Training code.** CUDA, AMP, gradient accumulation, staged unfreezing, auxiliary loss on singles, checkpoint recovery and per-condition CSV logging implemented. End-to-end training, memory use and recovery during an actual run remain unverified.
- [x] **4 · Shared model and integration.** Feature extraction, multi-label head, strict loader, shared starting checkpoint and both GPU configurations are in Git. Neither teammate needs to recreate these files.

**Verified on Darshil’s laptop** — 36 robustness tests passed. Both configurations passed readiness checks and inference on 32 images each on the RTX 3050. Original classifier outputs matched. No weight updates were performed. Synthetic opaque examples use elliptical masks. Evaluate real occlusion separately.

## Next actions by owner

| Step | Darshil · GPU A | Priyansh · GPU B |
|---|---|---|
| 5 · Training | Run the blur-focused recipe and check clean accuracy, blur recovery and extra labels. | Run the overlap-focused recipe and check exact pair match, missed second labels and false positives. |
| 6 · Inference and explanations | Build threshold calibration and selective two-crop retries in `thriftnas/utils/robust_inference.py`. | Build per-class Grad-CAM in `thriftnas/utils/gradcam.py` and the evaluation harness in `scripts/evaluate_robust.py`. |
| 7 · Demo and performance | Benchmark one pass, three views and selective retries in `scripts/benchmark_robust.py`. Supply `thriftnas/utils/robust_dashboard.py`. | Integrate the upload, blur and overlap simulator, heatmaps and dashboard into `app.py`. Keep existing tabs intact. |

### Darshil checklist

- [ ] Run candidate A and share both snapshots, logs and run identity from `results/robust_v1/blur_a/`.
- [ ] Implement adaptive inference and tests. Give Priyansh one function returning labels, scores, status, view count and latency.
- [ ] Measure CPU latency and retry rate on the presentation laptop. Report actual savings or overhead.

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
