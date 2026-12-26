# ThriftNAS | One-week implementation plan

**Presentation goal** — Upload one image. If a recognizable car and dog overlap, return both classes. If a single dog is blurred, return dog without forcing a second answer. Show how much CPU time the model spends to make that decision.

**Scope** — Use the ten existing CIFAR-10 classes, including automobile for car. Return distinct class names. Two dogs count as one class. No boxes, counting, recovery of completely hidden objects or claims about arbitrary photographs. Treat transparent blends and one solid object covering another as separate tests. The latter is the harder demonstration.

## Starting evidence

Use the λ = 0.01 genotype in `results/search_lam0.01/genotype.json` with `results/retrain_lam0.01/model_weights.pt`. I verified a strict load of all 1,274,966 parameters. The archived clean test result is 93.38%. The recorded CPU time is 43.10 ms per forward pass on the original benchmark. Measure again on the presentation laptop.

A diagnostic used 256 training images, seed 42. The second image was chosen from a different class. Blur used a 5×5 Gaussian kernel at σ = 1.0 after composition. Reproduce from the repository root with `.\.venv\Scripts\python.exe -m scripts.diagnose_robustness`.

| Input | What counts as correct | Correct | Rate |
|---|---|---:|---:|
| Clean | Top class | 254/256 | 99.2% |
| Blurred | Top class | 131/256 | 51.2% |
| Equal transparent blend | Both classes in top two, either order | 62/256 | 24.2% |
| Same blend plus blur | Both classes in top two | 14/256 | 5.5% |

These are training-set checks on familiar images. Do not put them on a test-accuracy slide. Top-two recovery even gives the baseline the correct object count. The existing softmax in `thriftnas/utils/inference.py` cannot independently accept two labels or decide when the second one is absent. A transparent blend also gives no evidence of performance on a real occlusion.

## Recommended experiment — spend extra computation only on uncertain inputs

Keep the searched architecture. Train a shared network with the existing single-image classifier and a separate ten-output presence head. Use one forward pass normally. Give uncertain inputs at most two extra views, subject to an explicit CPU budget. The research question is whether a selective second look recovers more complete pairs than one pass at lower average latency than always taking three views.

This is a project contribution to evaluate, not a claim of a new NAS algorithm. The new connection to ThriftNAS is a measured accuracy–latency trade-off at inference time. No fresh search is required. Keep the original model and all published CSVs unchanged.

## Seven-day build order

| Day | Build | End-of-day check |
|---|---|---|
| 1 | Freeze the baseline, reserve data, write deterministic corruption generators and start collecting real examples. | View a labelled contact sheet of 30 examples. Both classes must be recognizable by a person in each scored pair. |
| 2 | Add the presence head and training loop. Test a single fixed batch before a full run. | Original network still loads strictly. Overfit 32 examples. Confirm that a clean input can give one label and a pair can give two. |
| 3 | Fine-tune mixed batches. Save best validation checkpoint and a metrics CSV. | Compare clean, blur, transparent and solid-overlap results separately. Inspect the worst false positives. |
| 4 | Calibrate thresholds, fix failure cases and build the Gradio tab. | One uploaded file works offline with zero knowledge of its source labels or corruption settings. Freeze this version as a fallback. |
| 5 | Implement and time one-pass, always-three-view and selective inference. | Pick the cheapest policy that satisfies the validation targets. Keep one pass if retry does not help. |
| 6 | Freeze settings, run held-out evaluation once, export a comparison table and a latency plot. | Report actual results and failure cases, including real photographs, separately. |
| 7 | Rehearse on CPU, restart offline, prepare an example gallery and screenshots. | Deliver a three-minute demo, a results slide and a limitations slide. Leave time for fixes. |

If two people are available, one owns data, training and checkpoints. The other owns the evaluation harness, CPU profiling and demo. Agree on the output dictionary on day 1. A solo developer should follow the table in order.

## 1. Build data that tests the requested behavior

Create `thriftnas/data/robustness.py` and `configs/robustness.yaml`. Reuse the existing RGB conversion, class order, mean and standard deviation. Apply corruptions before normalisation. Save image IDs, seeds, labels, alpha, masks or positions, and blur parameters for reproducible comparisons.

- Split the 50,000 training IDs by class into 45,000 for adaptation and 5,000 for development. Both members of any pair must come from the same split. The original checkpoint saw all 50,000, so development scores guide tuning only. Reserve the official 10,000 test images for final reporting via the existing final-report gate. Do not tune against the archived test scores.
- Start each batch with 30% clean singles, 25% blurred singles, 15% transparent pairs, 20% solid overlapping pairs and 10% blurred pairs split equally between the two types. Balance all 45 distinct unordered pairs. Randomize which class is in front and its location. Flip and crop each source independently before combining.
- Blur singles and completed pairs with Gaussian σ from 0.4 to 1.2 pixels at 32×32, or a normalized 3- or 5-pixel motion kernel with randomized direction. Test σ = 0.5, 1.0 and 1.5 separately. Very severe blur is a stress test. Avoid treating sharpening as a way to restore lost detail.
- For transparent pairs sample alpha from 0.35 to 0.65. Train with two positive labels of 1 each. Alpha controls pixels only. An image with half a car and half a dog still has both classes present.
- For solid overlap, prepare a small set of labelled, tightly cropped foregrounds with masks from your own photos or permitted assets. Composite one in front of another at 96×96, vary backgrounds and left/right order, then resize once to 32×32. Measure hidden area as intersection divided by rear object mask area. Start at 15–40% hidden and keep the foreground recognizable. Hold out foreground identities and backgrounds. If masks are unavailable, use partially overlapping image tiles as a **proxy** and label them accordingly. Do not paste a random background patch and assign it an object label.
- Collect at least 30 independently photographed two-object scenes or original staged photos, with varied pairs, and 20 single-object controls including actual camera blur. Use objects from supported classes, such as a toy car in front of a toy dog. Record both labels before running predictions. Keep these out of training and threshold choice. If the real set is small, report counts and avoid broader claims.

## 2. Fine-tune the existing network

Add `forward_features(x)` to `thriftnas/models/retrain_net.py` by moving the existing stem, cell loop, pooling and flattening into it. Keep `forward(x) = self.classifier(self.forward_features(x))`. Verify identical eval logits and state keys. Wrap this backbone in `thriftnas/models/robust_net.py` with a linear presence head from `classifier.in_features` to 10. Load the base network with strict matching before attaching the new head. Never fall back to a search checkpoint.

Implement `scripts/train_robust.py` separately from the current retraining CLI. For each item, return an image tensor, a ten-value float presence target, and a single-class index or a pair flag.

```python
features = backbone.forward_features(images)
presence_logits = presence_head(features)
loss = F.binary_cross_entropy_with_logits(presence_logits, targets)
single = targets.sum(dim=1) == 1
if single.any():
    loss = loss + 0.5 * F.cross_entropy(
        backbone.classifier(features[single]), targets[single].argmax(dim=1)
    )
```

Use sigmoid on presence logits only at inference. The original classifier provides an auxiliary clean-image training signal. Use the same presence head for all uploaded inputs so the pipeline does not need a user-supplied object count.

- Start with one epoch training only the new head, keeping frozen batch normalization in eval mode. Unfreeze the last two cells for 4–6 epochs and optionally the whole backbone for 2–3 more if blur is still weak. Keep drop path at zero for this short run.
- Initial settings are AdamW, head LR 0.001, unfrozen backbone LR 0.0001, weight decay 0.0001, AMP on CUDA, batch 32 then 16 if memory is tight. Time 100 training steps to estimate actual runtime. The current laptop reports a 6 GB RTX 3050. Original experiment logs refer to a different 4 GB setup.
- After every epoch record clean accuracy, blurred accuracy, pair exact match by overlap type and extra-label rate on singles. Save the best pair score that meets the clean guardrail. If clean performance drops, freeze more cells, halve backbone LR or increase clean sampling. If solid overlap lags blends, improve foreground diversity before spending more epochs.
- Save `results/robust_v1/{best.pt,config.yaml,split_ids.json,history.csv,thresholds.json}` with genotype path, class order and seed. Never overwrite `results/retrain_lam0.01`.

## 3. Implement the selective second look

Build `thriftnas/utils/robust_inference.py`. Load the robust checkpoint once and set eval mode. Use independent sigmoid scores. Sort scores as s1 ≥ s2 ≥ s3. Start with a single shared threshold t, tuned on development only. Accept one or two labels above t. If no class qualifies, show “Uncertain — try a clearer image.” If more than two qualify, mark ambiguous and show the strongest candidates separately. Never silently force a second class.

1. On the full image, retry when s1 is low, s2 lies close to t, or a third class also passes. Search t over 0.25–0.75 in steps of 0.05, the low-confidence cutoff over 0.45, 0.60 and 0.75, and the band around t over 0.05, 0.10 and 0.15. Treat these as starting points. Record confident misses as well.
2. For a retry, take two overlapping crops covering the left and right 75% of the original image, or top and bottom for portrait images. Resize each independently. Compare the original scores with the crops using one fixed fusion rule, such as 0.6 × full + 0.4 × per-class maximum across crops. Fit the final threshold for that policy on development data. Crops may help spatial overlap but can amplify background errors. Blur robustness comes primarily from training.
3. Cache the three views’ scores for threshold sweeps. Keep the same scoring inputs for every policy. Measure the actual selected policy online with no cached predictions. Time from decoded PIL image to returned labels including preprocessing and all retries. Use one CPU thread, 20 warm-ups and at least 500 timed images in the same shuffled order. Report median, mean, p95 and retry rate. Skip the existing 20-repeat latency benchmark during live requests.
4. Let T be mean one-pass time. Aim for mean latency ≤ 1.5T. With equal-cost passes this implies retrying at most 25% of images, since mean passes = 1 + 2 × retry rate. Use measured times for the final decision. Plot pair exact match against mean latency for the policies. An adaptive policy earns a place in the live demo only if it improves exact match within budget without breaching the clean or false-positive guardrails.

**Fallback innovation** — If the crops do not help, present the measured trade-off and use the one-pass model. Compare original softmax, new presence head on a frozen backbone and fine-tuned presence head. Show how much robustness the searched network gained per additional millisecond. Do not claim that adaptation improved performance unless the experiment supports it.

## 4. Evaluation and acceptance

Build `scripts/evaluate_robust.py`. Use the same source IDs and transformations for every method. Make a balanced pair set with 20 examples per class pair per condition, giving 900 examples per condition when enough assets are available. State actual sample counts and any reused foregrounds. Use all 10,000 clean test images and matched blurred versions for the final benchmark. For timing, fix and publish the mixture of conditions. Score uncertain outputs as misses for exact match and report abstention rate separately.

| Test | Metric | Initial development target |
|---|---|---|
| Clean single | Top-1, plus percentage predicting extra classes | Within 2 percentage points of matched original, extra classes ≤ 5% |
| Gaussian σ = 1.0 and motion length 5 | Single-label accuracy per type | Gain at least 10 percentage points over original per type |
| Transparent and solid pairs separately | Exact predicted set equals true pair, no extras | Beat the original forced top-two recovery by 10 points per type |
| Mixed singles and pairs | Exact set match, micro-F1, missed second class, false positives | Beat calibrated baseline on exact match |
| Blur plus overlap and real photos | Correct / total by condition | Report separately, include at least one failure |
| Selective inference | Pair exact match, retry rate, mean and p95 latency | Gain ≥ 2 points over one pass at ≤ 1.5× mean time |

These are targets, not results. For the mixed baseline, calibrate a second-softmax-score threshold on the same development set. Also show original forced top-two on known pairs as a separate diagnostic. Use a small ablation with the same training steps and seed, omitting blur augmentation, if time permits. This isolates the effect of blur training. Record any missed targets honestly.

## 5. Demo and handoff

Add a **Blur & Overlap** tab in `app.py`. Keep Classify and Compare unchanged. Accept a single uploaded photo or two examples with controls for blend, foreground position and blur. Always show the exact combined input. Pass only the rendered image to prediction, never filenames, source images, selected classes or sliders. Show the original prediction and updated labels side by side. Display independent scores as bars, not percentages forced to sum to 100. Show “one pass” or “three views”, measured time and the uncertainty state. Cache model weights, never answers.

Test with `tests/test_robustness.py` and `tests/test_robust_inference.py`. Cover class mapping, two-hot labels, mask area, disjoint IDs, repeated seed, grayscale/RGBA, single and pair thresholds, abstention, third-class ambiguity, no retry on easy inputs, no more than three views, strict reload and unchanged original logits. Run the complete existing pytest suite as a regression check.

**Proposed commands after implementation** — These new training and evaluation entry points are planned. Only the diagnostic script is supplied with this plan.

```powershell
.\.venv\Scripts\python.exe -m scripts.train_robust --config configs/robustness.yaml
.\.venv\Scripts\python.exe -m scripts.evaluate_robust --split dev --calibrate
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.evaluate_robust --split test --final-report
.\.venv\Scripts\python.exe app.py
```

**Presentation sequence** — Start with a clean car. Increase blur without swapping the image. Add a visible dog in front of the car, then upload a separate real photograph with no sliders. Show when the model accepts one label, two labels or remains uncertain. End with the accuracy–latency plot and a severe failure. Explain that NAS selected the backbone, mixed training improved its ability to recognize difficult inputs if confirmed, and the measured policy decides whether additional computation is worth spending.
