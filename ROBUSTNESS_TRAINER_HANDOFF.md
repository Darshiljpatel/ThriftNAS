# Shared trainer interface for Darshil and Priyansh

Run commands from the repository root on Windows. Both laptops need the same merged code and initial weights. No distributed setup is needed.

## Use the shared branch

Priyansh can use the following commands for a **new** branch in an existing clone with a clean working tree. If already working on a personal branch, fetch and merge `origin/feat/darshil-robustness` into that branch instead.

```powershell
git fetch origin
git switch --no-track -c feat/priyansh-robustness origin/feat/darshil-robustness
```

Both laptops need a local CUDA-enabled PyTorch environment with the project dependencies, and CIFAR-10 extracted at `data/cifar-10-batches-py`. Use the same source order and seed. Generate the split locally with `.\.venv\Scripts\python.exe -m thriftnas.data.robustness`. The split file is ignored by Git.

| Owner | Config | Output under results/robust_v1 |
|---|---|---|
| Darshil | configs/robust_blur.yaml | blur_a |
| Priyansh | configs/robust_overlap.yaml | overlap_b |

The branch includes `results/robust_v1/shared/initial.pt`. **Do not regenerate it separately.** Verify with `Get-FileHash results/robust_v1/shared/initial.pt`. The expected SHA-256 is `6EF303969FCC81056D4C82220BDB62AAD86D624D3FF597C10853E2C771BABB5B`.

The new head starts untrained. `load_robust_model(path, device="cuda")` loads the shared weights or a trainer snapshot. The forward result is a tuple of raw logits `(presence, original)`, each shaped [B, 10] in CIFAR-10 order. Apply sigmoid only to presence logits during prediction.

The shared compositor supports transparent blending and opaque synthetic cutouts. CIFAR-10 provides no object masks. The ellipse covers a region of the image and may include background. Report `synthetic_solid` separately from real occlusion and inspect sample pairs for visibility. Test real photographs independently.

## Readiness only

```powershell
.\.venv\Scripts\python.exe -m scripts.train_robust --config configs/robust_blur.yaml --check
.\.venv\Scripts\python.exe -m scripts.train_robust --config configs/robust_overlap.yaml --check
.\.venv\Scripts\python.exe -m pytest -q tests/test_robust_integration.py
```

The two checks inspect prerequisites. The integration tests use evaluation mode and run 32-image GPU inference for each candidate if CUDA and CIFAR-10 are present. Check for skipped tests. These checks cannot verify training memory, gradient updates or convergence.

## Step 5 commands for the GPU owner

Only after integration and the small-batch check, run the first command for a new experiment. Use the second command only to resume a saved run. Priyansh substitutes his candidate YAML.

```powershell
.\.venv\Scripts\python.exe -m scripts.train_robust --config configs/robust_blur.yaml
.\.venv\Scripts\python.exe -m scripts.train_robust --config configs/robust_blur.yaml --resume
```

One head-only epoch, four specialized epochs and two balanced epochs run in sequence. If needed, set batch size 16 with accumulation 2 before starting a new run. Resume requires unchanged configuration, split and initial checkpoint. It continues from the last completed epoch. An interruption before the first checkpoint requires a fresh output directory and matching run name.

## Outputs

Each run saves the resolved configuration and identity, `checkpoint.pt` for recovery, `specialized.pt` after epoch 5 and `balanced.pt` after epoch 7. The full checkpoint includes optimizer, AMP scaler, RNG state and log rows. Do not use it as the shared initial file.

`history.csv` tracks training loss, time, step count and peak allocated GPU memory. `dev_metrics.csv` records fractions in [0, 1] using the fixed monitoring threshold. Blurred pairs are split by composition mode. Single-image top-1 and extra-label rate are blank for pairs. Compare both candidates on the same development data and calibrate thresholds separately before final evaluation.
