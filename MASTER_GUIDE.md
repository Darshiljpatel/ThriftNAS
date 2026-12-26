# ThriftNAS — Complete Start-to-End Master Guide

> **Course**: IS353IA (AI/ML Lab)  
> **Authors**: Darshil Patel & Priyansh  
> **Hardware**: Single Consumer Laptop GPU (NVIDIA RTX 3050 Laptop GPU, 4–6 GB VRAM)  
> **Dataset**: CIFAR-10 (32 × 32 RGB, 10 classes)  
> **Codebase Status**: 100% offline, reproducible, 203 unit tests passing

---

## 1. What the Project Does (The Big Picture)

**ThriftNAS** is an **efficiency-aware, hardware-free, first-order Differentiable Architecture Search (DARTS)** framework built in PyTorch.

* **Goal**: Automatically discover compact, accurate Convolutional Neural Network (CNN) architectures for image classification on **a single consumer laptop GPU**, without cloud clusters and without physically connecting target edge devices (phones or Raspberry Pis) during search.
* **How it works**: Instead of optimizing only for validation accuracy (like Vanilla DARTS), ThriftNAS optimizes a **joint objective** combining validation cross-entropy loss and an **offline hybrid cost model** (measured CPU latency + analytical MACs), while adding **Efficient Channel Attention (`eca_sep_conv_3x3`)** as a searchable building block inside every cell.

---

## 2. Every Important Term Explained Clearly

### A. Core NAS & DARTS Terms

#### 1. NAS (Neural Architecture Search)
* **Meaning**: Automating the design of neural network wiring instead of designing layers by hand (like ResNet or MobileNet).
* **In ThriftNAS**: Searches for optimal cell structures on CIFAR-10 automatically.

#### 2. DARTS (Differentiable Architecture Search)
* **Meaning**: Instead of training and testing thousands of separate networks one by one, DARTS builds **one single supernet** containing all candidate operations in parallel and uses gradient descent to learn which ones are best.

#### 3. First-Order vs. Second-Order DARTS
* **Second-Order DARTS**: Computes an extra Hessian-vector approximation to look one step ahead when updating the architecture, which doubles VRAM and runtime.
* **First-Order DARTS (Used in ThriftNAS)**: Updates architecture scores directly using current weights. This cuts GPU memory by more than 50%, allowing search to fit in **2,157 MB VRAM** on a 4–6 GB laptop GPU.

#### 4. Supernet
* **Meaning**: The temporary over-parameterized search network (**5 cells, 16 initial channels**) where every edge holds all 8 candidate operations at the same time.

#### 5. Weights ($w$) vs. Architecture Parameters ($\alpha$)
* **Weights ($w$)**: The normal convolutional and batch-norm parameters inside each operation, trained with **SGD** on the training split.
* **Architecture Parameters ($\alpha$)**: Continuous learnable importance scores assigned to each `(edge, operation)` pair, trained with **Adam** on the disjoint validation split.

#### 6. Continuous Relaxation (Softmax Mixture)
* **Meaning**: During search, instead of picking one hard operation per edge, each edge computes a weighted blend of all 8 operations using `softmax(alpha)`. This makes architecture selection smooth and differentiable.

#### 7. Bilevel Optimization
* **Meaning**: Alternating two-level optimization every epoch:
  * **Inner loop**: Update weights $w$ on the 10k training images.
  * **Outer loop**: Update architecture scores $\alpha$ on the 10k disjoint validation images.

---

### B. Cell Structure & Operation Terms

#### 8. Normal Cell vs. Reduction Cell
* **Normal Cell**: Keeps the image feature map size the same ($H \times W$, **stride 1**).
* **Reduction Cell**: Halves the spatial height and width ($H/2 \times W/2$, **stride 2** on input edges) and doubles channel depth.
* **Structure**: Each cell has 2 input nodes (previous two cells' outputs), 4 intermediate nodes, and 14 total edges.

#### 9. Genotype Derivation
* **Meaning**: At the end of search, converting the continuous supernet into a clean discrete architecture (`genotype.json`):
  * For each of the 4 intermediate nodes, keep only the **top 2 strongest incoming edges** (ranked by highest non-zero softmax weight) and the single winning operation on each edge.
  * Result: **8 edges in Normal cell + 8 edges in Reduction cell = 16 edges total**.

#### 10. Discrete Retraining (`NetworkCIFAR`)
* **Meaning**: Building a fresh standalone model (**8 cells, 36 initial channels**) from `genotype.json` (with only the winning operations — no supernet overhead) and training it from scratch for **50 epochs** on all 50,000 training images.

#### 11. Depthwise Separable Convolution (`sep_conv_3x3`, `sep_conv_5x5`)
* **Meaning**: Splits a standard convolution into a per-channel spatial filter followed by a 1×1 channel mixer, cutting parameters and MACs significantly.

#### 12. Dilated Convolution (`dil_conv_3x3`)
* **Meaning**: A 3×3 separable convolution with spacing (`dilation = 2`) to see a wider area of the image without adding parameters.

#### 13. ECA (`eca_sep_conv_3x3`) — Our Attention Primitive
* **Meaning**: **Efficient Channel Attention** (Wang et al., 2020) placed after a 3×3 separable convolution. Uses global average pooling + a fast 1D convolution (`kernel_size = 3`) to reweight channel importance with only **~5% cost overhead** over `sep_conv_3x3`.

#### 14. SE (`se_sep_conv_3x3`) — Squeeze-and-Excitation
* **Meaning**: Older channel attention using two dense linear layers; heavier than ECA. Used in our attention ablation study to compare against ECA.

---

### C. Efficiency, Cost & Diagnostic Terms

#### 15. Parameters (Params) & Disk Size (MB)
* **Meaning**: Total learnable weights in millions (M), determining memory footprint and saved `.pt` file size.

#### 16. MACs (Multiply-Accumulates)
* **Meaning**: Hardware-independent count of multiply-accumulate math operations (`1 MAC ≈ 2 FLOPs`), measured with `fvcore`.
* **Important quirk**: Parameter-free ops (`max_pool_3x3`, `avg_pool_3x3`, `skip_connect`) count as **0 MACs**.

#### 17. CPU Latency (ms)
* **Meaning**: Actual wall-clock single-image inference time measured on CPU (`torch.set_num_threads(1)`, `eval()`, `inference_mode()`).

#### 18. $\lambda$ (Lambda — Cost Penalty Weight)
* **Meaning**: The trade-off weight in the outer architecture loss:
  $$\mathcal{L}_{\text{arch}} = \mathcal{L}_{\text{val}}(w, \alpha) + \lambda \cdot \mathcal{E}(\alpha)$$
  * $\lambda = 0.0$ $\rightarrow$ Vanilla DARTS (ignores cost)
  * $\lambda = 0.01$ $\rightarrow$ Balanced ThriftNAS
  * $\lambda = 0.10$ $\rightarrow$ Heavy penalty (over-compressed)

#### 19. $\mathcal{E}(\alpha)$ (Expected Cost)
* **Meaning**: Differentiable sum of normalized operation costs weighted by `softmax(alpha)` across all 14 normal + 14 reduction edges. Always computed and logged (detached from gradients when $\lambda = 0$).

#### 20. $r$-Ratio Diagnostic
* **Meaning**: A 5-epoch early screening score:
  $$r = \frac{\lambda \cdot \mathcal{E}(\alpha)}{\mathcal{L}_{\text{val}}}$$
  Measured at epoch 5 of a short ~25-minute pilot to warn if $\lambda$ is too weak or collapsing before running a full search.

#### 21. `learnable_ops`
* **Meaning**: Number of parameterized operations left in the derived 16-edge genotype:
  $$\text{learnable\_ops} = 16 - (\text{pool} + \text{skip} + \text{zero})$$
  Catches both skip collapse and pooling collapse directly.

---

### D. Training, Evaluation & Predictor Terms

#### 22. Drop-Path (Stochastic Depth)
* **Meaning**: Randomly drops entire cell paths during 50-epoch retraining (ramping linearly up to `0.2`) to prevent overfitting.

#### 23. AMP (Automatic Mixed Precision)
* **Meaning**: Runs forward/backward passes in FP16 (`torch.autocast` + `GradScaler`) while keeping $\mathcal{E}(\alpha)$ and loss accumulation in FP32 for numerical stability.

#### 24. Pareto Frontier
* **Meaning**: The curve of "undominated" models where no other model is simultaneously **more accurate** and **more efficient**.

#### 25. Spearman Rank Correlation ($\rho$) & LOO Calibration
* **Spearman ($\rho$)**: Measures whether predicted latency ranks models in the exact same order as real measured latency (`1.000` = perfect order).
* **Leave-One-Out (LOO) Calibration**: Testing a latency predictor on each unseen architecture after fitting the scale factor on the other 8 architectures.

---

## 3. Dataset Details (CIFAR-10)

* **Name**: CIFAR-10
* **Total Images**: **60,000** RGB colour images of size **32 × 32 × 3**
* **Classes (10, strictly balanced — 6,000 images per class)**:
  `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`
* **Channel Normalization**:
  * `mean = [0.4914, 0.4822, 0.4465]`
  * `std  = [0.2023, 0.1994, 0.2010]`
* **Data Augmentation**:
  * **Search & Retrain**: `RandomCrop(32, padding=4)` + `RandomHorizontalFlip(p=0.5)`
  * **Retrain Only**: Scheduled **Drop-Path** (peak `0.2`). No Cutout and no auxiliary head (kept behind off-by-default flags so every model is compared fairly).

![CIFAR-10 Sample and Augmentation Grid](results/figures/aug_grid.png)

* **Strict Data Partitioning**:
  1. **Search Phase (20,000 images from train set, fixed `seed=0`)**:
     * **10,000 images** $\rightarrow$ Weight updates ($w$)
     * **10,000 disjoint images** $\rightarrow$ Architecture updates ($\alpha$)
     * *(Remaining 30,000 train images unused; 10,000 test images strictly untouched)*
  2. **Retrain Phase (50,000 images)**:
     * Full CIFAR-10 training set used to train the derived genotype and all baselines (`MobileNetV2`, `ResNet-20`) for **50 epochs** (`batch_size=96`, SGD cosine `0.025 -> 0.0`).
  3. **Final Test Evaluation (10,000 images)**:
     * Held-out CIFAR-10 test set evaluated **strictly once** after epoch 49 finishes.

---

## 4. How ThriftNAS Works (End-to-End Pipeline)

```text
[1. Offline Cost Profiling]
   16 (op, stride) entries profiled once at C=32, 16x16 (200 CPU runs + fvcore MACs)
   c(o, s) = 0.5 * lat(o, s)/lat_max + 0.5 * MACs(o, s)/MACs_max
        │
        ▼
[2. 5-Epoch Pilot Screening (~25 min)]
   Compute r = λ * E(α) / L_val  AND  learnable_ops = 16 - (pool + skip + zero)
   Reject collapses before committing hours of GPU time
        │
        ▼
[3. 25-Epoch Bilevel Search (~2.2 hrs on RTX 3050, 2.16 GB VRAM)]
   Supernet (5 cells, C=16): alternate SGD on w (10k) and Adam on α (10k)
   Save alpha_ep*.pt + derive discrete genotype.json
        │
        ▼
[4. 50-Epoch Discrete Retraining (~24–75 min)]
   Build NetworkCIFAR (8 cells, C=36) from genotype.json + train on 50k images
   Evaluate ONCE on 10k test set -> final_metrics.json + model_weights.pt
        │
        ▼
[5. Evaluation, Stage-Aware Latency & Offline Demos]
   evaluate.py + scripts/stage_aware_latency.py + scripts/make_plots.py
   app.py (Gradio live inference) & presentation_app.py (Streamlit deck)
```

### Offline Operation Cost Table (`op_costs.png`)
All 8 operations are profiled at both `stride=1` and `stride=2` (`C=32, 16x16`) and normalized across all 16 entries on one shared scale:

![Normalized Operation Cost Table](results/figures/op_costs.png)

---

## 5. All Measured Results, Accuracies & Visuals

### A. Main Benchmark Table (`results/results.md`, 50 epochs, CIFAR-10 test set)

| Model | Role | Top-1 Acc (%) | Params (M) | MACs (M) | Disk Size (MB) | CPU Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ThriftNAS ($\lambda = 0.0$)** | Unconstrained Vanilla DARTS | **93.39%** | 1.3950 | 242.60 | 5.65 | $40.96 \pm 3.92$ |
| **ThriftNAS ($\lambda = 0.01$)** | **Balanced ThriftNAS (Best Trade-off)** | **93.38%** | **1.2750** | **223.58** | **5.15** | $43.10 \pm 5.10$ |
| **MobileNetV2** | Hand-crafted Mobile Baseline | **92.01%** | 2.2367 | 91.28 | 8.77 | $7.47 \pm 0.23$ |
| **ResNet-20** | Hand-crafted Compact Baseline | **89.98%** | 0.2725 | 41.22 | 1.09 | $2.60 \pm 0.03$ |
| **ThriftNAS ($\lambda = 0.10$)** | Heavily Penalized / Edge-Compressed | **82.38%** | **0.4952** | **101.09** | **1.94** | $10.58 \pm 1.81$ |

*(Note: Priyansh also independently ran a second $\lambda = 0.0$ search + 50-epoch retrain on his branch, achieving **93.13%** test accuracy, confirming repeatability within `0.26%`.)*

### B. Pareto Frontier & Ablation Plots

![Pareto Curve: Accuracy vs MACs](results/figures/pareto_acc_vs_macs.png)

![Pareto Curve: Accuracy vs Latency](results/figures/pareto_acc_vs_latency.png)

![Lambda Ablation Trade-off](results/figures/lambda_ablation.png)

![Skip Connection Count vs Lambda](results/figures/skip_count_vs_lambda.png)

### C. Search Dynamics & Discovered Cell Architectures

![Expected Cost E(alpha) Over Epochs](results/figures/e_alpha_over_epochs.png)

| Run | Normal Cell Topology (8 edges) | Key Observation |
| :--- | :--- | :--- |
| **$\lambda = 0.0$** | 6× `eca_sep_conv_3x3`, 1× `sep_conv_3x3`, 1× `dil_conv_3x3` | Zero skips; ECA dominates freely |
| **$\lambda = 0.01$** | 4× `eca_sep_conv_3x3`, 2× `sep_conv_3x3`, 1× `dil_conv_3x3`, 1× `max_pool` | Keeps attention where it helps, trims 19M MACs |
| **$\lambda = 0.10$** | 6× `skip_connect`, 1× `max_pool_3x3`, 1× `dil_conv_3x3` | Penalty collapses cell capacity (`82.38%`) |

#### Architecture Parameter ($\alpha$) Evolution Across $\lambda$
![Alpha Evolution lambda=0.0](results/figures/alpha_evolution_lam0.0.png)
![Alpha Evolution lambda=0.01](results/figures/alpha_evolution_lam0.01.png)
![Alpha Evolution lambda=0.1](results/figures/alpha_evolution_lam0.1.png)

#### Derived Cell Wiring Diagrams ($\lambda = 0.0$ Normal & Reduction Cells)
![Derived Normal Cell](results/figures/cells_lam0/cell_normal.png)
![Derived Reduction Cell](results/figures/cells_lam0/cell_reduce.png)

---

## 6. Pilot Calibration, Stage-Aware Latency & Ablations

### A. 5-Epoch Pilot Screening Calibration (`NOVELTY.md`)

| $\lambda$ | Pilot `ce_a` | Pilot $E(\alpha)$ | $r = \lambda E(\alpha)/\text{ce}_a$ | Pilot `learnable_ops` | Full-Run Outcome |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.0` | 1.0183 | 9.068 | **0.000** | 16 / 16 | 93.39% @ 242.6M MACs |
| `0.01` | 1.0389 | 8.895 | **0.086** | 14 / 16 | 93.38% @ 223.6M MACs |
| `0.1` | 1.0425 | 7.869 | **0.755** | 1 / 16 | 82.38% @ 101.1M MACs (collapse) |
| `1.0` | 1.0832 | 7.161 | **6.611** | 0 / 16 | Total collapse (8× skip, 8× avg_pool) |

### B. Stage-Aware Latency Predictor (`results/latency_predictor/summary.json`)
Evaluated across **9 architectures** (`lam0.0`, `lam0.01`, `lam0.1`, and 6 pilot variants):
* **Naive lookup sum error**: **89.2%** mean error (Spearman $\rho = 0.933$)
* **Stage-aware predictor** (with `9.447 ms` fixed stem/1×1/head skeleton): **14.9%** uncalibrated mean error, **1.3%** calibrated leave-one-out mean error (max **4.2%**), Spearman $\rho = \mathbf{1.000}$.

![Stage-Aware Latency Predictor](results/figures/latency_predictor.png)

### C. Cost-Table & Attention Ablations
* **Hybrid vs. MACs-Only Cost Table** (5-epoch pilots):
  * At $\lambda = 0.01$: penalty too weak (~7.7% of loss) for cost table differences to matter.
  * At $\lambda = 0.10$: hybrid kept `1/16` learnable ops; MACs-only moved skips into 0-MAC pooling (`6/16` pools, `10/16` skips, **`0/16` learnable ops**).
* **Attention Ablation at $\lambda = 0.1$** (`results/ablation_attention_summary.csv`, 5 epochs, `seed=0`):
  * `ECA`: `64.08%` val acc, `11` skips, `0/8` attention edges
  * `SE`: `64.98%` val acc, `11` skips, `0/8` attention edges
  * `No attention`: `66.39%` val acc, `12` skips, `0/8` attention edges
  * *Takeaway*: At $\lambda = 0.1$, heavy cost regularization overrides the choice of attention block; comparing ECA vs. SE when attention survives requires running at $\lambda = 0.01$.

---

## 7. What We Beat & Which Research Gaps We Fulfilled

### What We Beat (Verified)
1. **Beats MobileNetV2**: ThriftNAS ($\lambda = 0.01$) achieves **93.38% vs. 92.01%** (**+1.37% higher accuracy**) with **43.0% fewer parameters** (`1.275M` vs `2.237M`) and **41.3% smaller disk size** (`5.15 MB` vs `8.77 MB`). *(Caveat: MobileNetV2 has fewer MACs `91.28M` and faster CPU latency `7.47 ms` due to sequential depthwise blocks vs. DARTS multi-branching.)*
2. **Beats Vanilla DARTS ($\lambda = 0.0$) on Efficiency**: Matches accuracy (`93.38%` vs `93.39%`) while saving **19.02M MACs** (`-7.8%`) and **120k parameters** (`-8.6%`).
3. **Beats ResNet-20 on Accuracy**: **+3.40%** higher accuracy (`93.38%` vs `89.98%`).
4. **Beats Naive Lookup-Table Latency Prediction**: Cuts prediction error from **89.2% down to 1.3%** (LOO) and achieves **1.000 Spearman rank correlation**.

### Research Gaps Fulfilled (vs. Existing Literature)
1. **Early Collapse Screening ($r$-ratio + `learnable_ops`)**: Replaces blind post-hoc $\lambda$ sweeps in FBNet/ProxylessNAS/MnasNet with a 5-epoch (~25 min) screening criterion that catches skip/pool collapse before committing hours of GPU compute.
2. **Fixing Additive Lookup-Table Latency Error**: Quantifies and fixes the 89.2% underestimation caused by ignoring fixed stem/head skeleton costs (`9.447 ms`) and stage scaling.
3. **Edge-Level Searchable Channel Attention (`eca_sep_conv_3x3`)**: Moves channel attention from manual macro-stage placement (MobileNetV3/EfficientNet) into the differentiable DARTS cell search space at only ~5% cost premium.
4. **Reproducible Laptop-Scale HW-NAS**: Complete pipeline (2.16 GB peak VRAM, ~2.2h search, identical $\lambda=0$ control, offline Gradio demo) without tethered edge hardware or cloud clusters.

### Honest Caveats (What We Do *Not* Overclaim)
* We do not claim SOTA accuracy over full-scale 600-epoch/20-cell/Cutout DARTS (~97% on CIFAR-10).
* Adding a latency term to DARTS is established since 2019 (FBNet, ProxylessNAS); our novelty is the screening diagnostic, stage-aware latency fix, and searchable ECA primitive.
* Single-seed runs on one dataset (CIFAR-10); intermediate $\lambda \in (0.01, 0.1)$ (e.g. `0.02–0.05`) and attention ablation at $\lambda = 0.01$ remain open experiments.

---

## 8. Innovative Future Work (PhD-Level Trajectory)

1. **Dynamic Lagrangian Dual Optimization**: Replace static $\lambda$ with primal-dual gradient ascent ($\lambda^{(t+1)} = \max(0, \lambda^{(t)} + \eta_\lambda(\mathcal{E}(\alpha^{(t)}) - B_{\text{target}}))$) to satisfy KKT conditions for a target hardware budget automatically.
2. **GNN Surrogate for Non-Additive Graph Latency**: Train a Graph Isomorphism Network (GIN) on sampled cell DAGs to model kernel fusion and memory contention differentiably.
3. **Zero-Shot Pre-Screening**: Combine DARTS with training-free proxies (SynFlow, NTK condition number, linear region count) at epoch 0 to prune weak operations before training.
4. **Quantization-Aware NAS (Q-NAS)**: Jointly search `(operation, bit-width)` tuples (`INT4`, `INT8`, `FP16`) for Edge TPUs / NPUs.
5. **PAC-Bayesian Discretization Bounds**: Bound the generalization gap between the continuous softmax supernet and the derived discrete `argmax` architecture.
6. **Cross-Domain Transferability**: Evaluate discovered cells on ImageNet-100, object detection (Pascal VOC FPN), and edge medical imaging (MedMNIST).
