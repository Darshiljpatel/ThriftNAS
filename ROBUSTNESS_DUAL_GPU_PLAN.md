# ThriftNAS | Two-person GPU training plan

**Darshil trains for blur robustness. Priyansh trains for overlapping objects.** Each laptop produces a complete model that can handle both tasks. Both start from the same weights, emphasize different examples during fine-tuning, then finish on the same balanced mix. Select one model for the demo using a common evaluation. This avoids combining incompatible weights or running two models per upload.

Use this split in place of the [original team allocation](ROBUSTNESS_TEAM_SPLIT.md). The [technical plan](ROBUSTNESS_IMPLEMENTATION_PLAN.md) covers augmentation, training and evaluation details. The roles and training mixtures below take precedence. All new files listed below are planned deliverables.

## Darshil | GPU A

| Responsibility | Deliverable | Active hours |
|---|---|---:|
| Blur data and shared splits | Generate fixed training and development IDs. Implement Gaussian and motion blur with severity controls. Supply reproducible blurred singles and blurred pairs. | 3–4 |
| Shared training loop | Support mixed batches, auxiliary single-class loss, AMP, checkpoint resume and per-condition metrics. Supply the common configuration and an example training command. | 3–4 |
| **Train candidate A on your GPU** | Run the blur-heavy and balanced phases. Track clean accuracy, performance by blur severity and false second labels. Save both phases and the training log. | 2–3 |
| Adaptive inference | Calibrate confidence thresholds on development data. Compare one pass, two extra crops on uncertain inputs, and always taking all three views. | 4–5 |
| Performance dashboard | Time all policies on the presentation CPU. Prepare a plot and dashboard component showing actual latency, retry rate, savings or overhead. | 2–3 |
| **Individual total** | Excludes unattended GPU time | **14–19** |

**File ownership** — `thriftnas/data/blur.py`, `thriftnas/data/robustness.py` (splits and batch composition), `scripts/train_robust.py`, `configs/robustness.yaml`, `configs/robust_blur.yaml`, `thriftnas/utils/robust_inference.py`, `scripts/benchmark_robust.py`, `thriftnas/utils/robust_dashboard.py` and their tests.

**Hand off to Priyansh** — split IDs, blur function, training command, prediction interface and dashboard component. Share the training entry point as soon as a small batch works so both laptops can start training.

## Priyansh | GPU B

| Responsibility | Deliverable | Active hours |
|---|---|---:|
| Overlap data | Generate different-class pairs with transparent blending and solid occlusion. Save masks, visibility, class labels and reproducible examples. Measure the two overlap types separately. | 3–4 |
| Shared model | Expose backbone features, add the ten-output presence head and implement strict checkpoint loading. Verify the original classifier still produces the same logits. | 3–4 |
| **Train candidate B on your GPU** | Run the overlap-heavy and balanced phases. Track exact pair recovery, missing second labels and false positives on singles. Save both phases and the training log. | 2–3 |
| Grad-CAM | Produce one full-image explanation per predicted class. Run gradients only when requested and measure heatmap time separately. | 3–4 |
| Gradio demo | Add uploads, blur and overlap controls, before/after results and the dashboard component. Pass only the final rendered image into prediction. | 3–4 |
| **Individual total** | Excludes unattended GPU time | **14–19** |

**File ownership** — `thriftnas/data/overlap.py`, `thriftnas/models/retrain_net.py`, `thriftnas/models/robust_net.py`, `configs/robust_overlap.yaml`, `thriftnas/utils/gradcam.py`, `app.py` and their tests. Priyansh owns the shared evaluation script `scripts/evaluate_robust.py` during joint testing.

**Hand off to Darshil** — model constructor, initial checkpoint including the new head, class order, overlap generator and CPU loader. Send the same initial checkpoint to both laptops before the comparison.

## Shared training agreement

Start from `results/search_lam0.01/genotype.json` and `results/retrain_lam0.01/model_weights.pt`. Keep both read-only. Each laptop runs an independent experiment. No distributed setup or fresh architecture search is required.

1. **Agree on interfaces before training.** The generator returns a 32×32 RGB image and a ten-element float target in the existing CIFAR-10 class order. A car and dog have two entries set to 1, regardless of opacity. Apply blur after composition and normalization last. The model returns raw presence logits shaped [batch, 10] plus the original classifier logits for the auxiliary loss. The inference wrapper applies sigmoid to presence logits only.
2. **Share a reproducible starting point.** Use the same code revision, seed 42, initial checkpoint, 45,000 adaptation IDs and 5,000 development IDs. Keep both source images of every pair in the same split. Hold out real photos, foreground identities and backgrounds. The original checkpoint has seen the training IDs, so use development scores for selection only.
3. **Run a 32-example check on each GPU.** Confirm loss falls, shapes match, one pair has two target labels, and a saved checkpoint reloads on CPU. Start with batch 32. If memory is tight use 16 with two gradient accumulation steps. Record batch sizes, peak memory and seconds per 100 updates. Use those timings to estimate GPU runtime on each laptop.
4. **Train both candidates in parallel.** Use the mixtures below as sampling probabilities. Use identical epoch lengths, optimizer settings and update counts. Each person runs the entire schedule on their own laptop.

| Training mix | Clean singles | Blurred singles | Transparent pairs | Solid overlaps | Blurred pairs |
|---|---:|---:|---:|---:|---:|
| A · Darshil | 30% | 40% | 10% | 10% | 10% |
| B · Priyansh | 30% | 10% | 20% | 30% | 10% |
| Balanced finish · both | 30% | 25% | 15% | 20% | 10% |

Split blurred pairs evenly between transparent and solid examples. Use distinct class pairs and vary which object appears in front. If using overlapping image tiles while masks are unavailable, label the experiment as a tile proxy.

**Initial schedule per GPU** — Train the presence head for one epoch with the backbone frozen, then unfreeze the last two cells for four epochs using A or B. Continue from each laptop’s own checkpoint for two balanced epochs with the same trainable layers. Start with AdamW, head LR 0.001, backbone LR 0.0001, weight decay 0.0001 and drop path disabled. Keep frozen batch normalization layers in eval mode. Use binary cross-entropy with logits on every example plus 0.5 times the original classifier’s cross-entropy on singles only. Skip that auxiliary term for an all-pair batch.

**Separate outputs** — Darshil writes to `results/robust_v1/blur_a/`. Priyansh writes to `results/robust_v1/overlap_b/`. Each folder contains `specialized.pt`, `balanced.pt`, `config.yaml`, `history.csv`, `dev_metrics.csv` and the split identifier. Each person delivers both checkpoints. Never overwrite the other laptop’s files or the existing published metrics.

## Joint work | 4–6 hours each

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

**Estimated effort per person** — 14–19 individual hours plus 4–6 shared hours, or **18–25 active hours each**. Training runs concurrently. Wall-clock GPU time depends on the slower laptop and any repeat experiments. If time runs short, protect the training runs and held-out comparison first. Reduce dashboard polish and heatmap work before dropping those checks.
