# ThriftNAS: Complete Project Guide, Technical Reference & Evaluation Report

> **Project**: ThriftNAS — Efficiency-Aware Differentiable Neural Architecture Search on CIFAR-10  
> **Course**: IS353IA (Artificial Intelligence & Machine Learning Lab)  
> **Authors**: Darshil Patel & Priyansh  
> **Target Hardware Budget**: Single Consumer Laptop GPU (NVIDIA RTX 3050 Laptop GPU, 4–6 GB VRAM), 100% Offline Execution  
> **Codebase Verification**: **203 unit & integration tests** collected across 12 test suites (`tests/`)

---

## Table of Contents
1. [Executive Summary: What the Project Does](#1-executive-summary-what-the-project-does)
2. [Important Terms & Concepts Glossary (Start-to-End)](#2-important-terms--concepts-glossary-start-to-end)
3. [Dataset Deep Dive: CIFAR-10 & Data Hygiene](#3-dataset-deep-dive-cifar-10--data-hygiene)
4. [End-to-End System Architecture & Pipeline](#4-end-to-end-system-architecture--pipeline)
5. [Complete Accuracy, Efficiency & Benchmark Results](#5-complete-accuracy-efficiency--benchmark-results)
6. [What We Fulfilled (Spec Compliance & Deliverables)](#6-what-we-fulfilled-spec-compliance--deliverables)
7. [Every Innovation & Research Contribution We Made](#7-every-innovation--research-contribution-we-made)
8. [Ablation Studies & Diagnostic Findings](#8-ablation-studies--diagnostic-findings)
9. [Honest Limitations & Future Scope (Viva Defense Prep)](#9-honest-limitations--future-scope-viva-defense-prep)
10. [Demo & Execution Cheat Sheet for Tomorrow](#10-demo--execution-cheat-sheet-for-tomorrow)

---

## 1. Executive Summary: What the Project Does

**ThriftNAS** is an automated **Neural Architecture Search (NAS)** framework written from scratch in PyTorch. Instead of relying on human engineers to manually design convolutional neural networks (CNNs) by trial and error, ThriftNAS **automatically discovers** high-accuracy, parameter-efficient image classification architectures for **CIFAR-10**.

Unlike traditional hardware-aware NAS methods (such as FBNet, ProxylessNAS, and MnasNet) that require either enterprise GPU clusters or physical mobile phones/Raspberry Pis tethered via USB during training, ThriftNAS is:
1. **Hardware-Free During Search**: Uses offline-measured CPU latency and analytical Multiply-Accumulate (MAC) lookup tables rather than live device tethering.
2. **Resource-Constrained Friendly**: Uses **first-order DARTS** with **Automatic Mixed Precision (AMP)** to complete a full 25-epoch architecture search in **~2 hours 18 minutes** while using only **2,157 MB peak GPU VRAM** on a single consumer laptop GPU.
3. **Attention-Augmented**: Embeds **Efficient Channel Attention (`eca_sep_conv_3x3`)** directly inside the differentiable search space so the optimizer itself decides which edges deserve attention.
4. **Diagnostic-Guided**: Introduces the **$r$-ratio** and **`learnable_ops`** early-screening metrics from a 5-epoch (~20–28 min) pilot run to detect degenerate collapse before committing full GPU hours.
5. **Beat-the-Baseline Proven**: Our balanced discovered model (**ThriftNAS $\lambda = 0.01$**) achieves **93.38% Top-1 test accuracy** on CIFAR-10, beating **MobileNetV2 (92.01%)** by **+1.37%** while using **43% fewer parameters** (`1.275M` vs. `2.237M`) and **41% less disk storage** (`5.15 MB` vs. `8.77 MB`).

---

## 2. Important Terms & Concepts Glossary (Start-to-End)

### A. Core Search & Optimization Terms
* **Neural Architecture Search (NAS)**: Automating the design of a neural network's internal wiring and layer types using an optimization algorithm rather than manual human engineering.
* **DARTS (Differentiable Architecture Search)**: Instead of training thousands of separate networks from scratch (which takes thousands of GPU-hours), DARTS builds one **supernet** containing *all* candidate operations simultaneously on every edge. Each operation $o$ on edge $(i, j)$ is assigned a learnable continuous weight $\alpha_o^{(i, j)}$. Using `softmax`, the mixed output is:
  $$\bar{o}^{(i, j)}(x) = \sum_{o \in \mathcal{O}} \frac{\exp(\alpha_o^{(i, j)})}{\sum_{o' \in \mathcal{O}} \exp(\alpha_{o'}^{(i, j)})} \cdot o(x)$$
* **Bilevel Optimization**: Two intertwined optimization loops running during search:
  1. **Inner problem**: Optimize network convolution weights $w$ by minimizing training cross-entropy loss $\mathcal{L}_{\text{train}}(w, \alpha)$ on the weight split ($\mathcal{D}_{\text{train}}$).
  2. **Outer problem**: Optimize architecture parameters $\alpha$ by minimizing validation loss plus efficiency cost $\mathcal{L}_{\text{val}}(w^*(\alpha), \alpha) + \lambda \cdot \mathbb{E}[\alpha]$ on the disjoint validation split ($\mathcal{D}_{\text{val}}$).
* **First-Order vs. Second-Order DARTS**:
  * *Second-order DARTS* approximates $w^*(\alpha) \approx w - \xi \nabla_w \mathcal{L}_{\text{train}}(w, \alpha)$, requiring an expensive Hessian-vector product that doubles VRAM and runtime.
  * *First-order DARTS* sets $\xi = 0$ ($\nabla_\alpha \mathcal{L}_{\text{val}}(w^*(\alpha), \alpha) \approx \nabla_\alpha \mathcal{L}_{\text{val}}(w, \alpha)$), cutting memory by >50% so search fits comfortably within 4–6 GB laptop VRAM.
* **Supernet (`SearchNetwork`)**: The continuous over-parameterized search model (`5` cells, `16` initial channels) trained during `search.py`.
* **Discrete Retrain Network (`NetworkCIFAR`)**: The final standalone architecture (`8` cells, `36` initial channels, expanding $36 \to 72 \to 144$ across reduction stages) derived via `argmax` from $\alpha$ and trained from scratch for `50` epochs on all 50k images.

### B. Cell Topology & Search Space Terms
* **Normal Cell vs. Reduction Cell**:
  * **Normal Cell**: Preserves spatial resolution ($H \times W$ stays the same); all `14` candidate edges run at **`stride=1`**.
  * **Reduction Cell** (placed at layers `layers // 3` and `2 * layers // 3`, i.e., cells 2 and 5 in an 8-cell network): Halves spatial resolution ($H/2 \times W/2$) and doubles channel width ($C \to 2C$). The `8` edges connected from the two input nodes run at **`stride=2`**, while the `6` edges between intermediate nodes run at **`stride=1`**.
* **Cell DAG Structure**: Each cell has `2` input nodes (outputs of previous two cells $x_{t-2}, x_{t-1}$), `4` intermediate nodes, and `1` output node formed by channel-wise concatenation of all `4` intermediate nodes (yielding $4 \times C$ channels). Between nodes, there are $2 + 3 + 4 + 5 = 14$ candidate edges during search.
* **Genotype Derivation**: Converting continuous $\alpha$ weights into a discrete blueprint (`genotype.json`). For each of the 4 intermediate nodes, the top-2 strongest incoming edges (ranked by the maximum softmax weight among **non-zero** operations) and their winning operations are kept—leaving **8 edges per cell** (**16 kept edges** across Normal + Reduction cells).
* **Primitive Operations (`PRIMITIVES`, 8 Ops in `thriftnas/ops/primitives.py`)**:
  1. `sep_conv_3x3`: Double depthwise-separable $3\times 3$ convolution (`ReLU → DW → PW → BN` repeated twice).
  2. `sep_conv_5x5`: Double depthwise-separable $5\times 5$ convolution (heaviest MACs: `966,656` at $C=32, 16\times 16$).
  3. `dil_conv_3x3`: Single dilated separable $3\times 3$ convolution (`dilation=2, padding=2`, large receptive field with lower MACs: `352,256`).
  4. `max_pool_3x3`: $3\times 3$ max pooling (0 MACs, non-trivial CPU memory latency).
  5. `avg_pool_3x3`: $3\times 3$ average pooling (0 MACs, lowest pooling latency).
  6. `skip_connect`: Identity shortcut at stride 1 (`0` MACs), or `FactorizedReduce` two-branch $1\times 1$ conv at stride 2 (`69,632` MACs).
  7. `eca_sep_conv_3x3`: Our searchable attention primitive—a `sep_conv_3x3` followed by an **Efficient Channel Attention (ECA)** block.
  8. `zero`: Zero operation (drops the edge connection).
* **ECA (Efficient Channel Attention) vs. SE (Squeeze-and-Excitation)**:
  * **SE** (Hu et al., 2018) uses two dense fully-connected layers with reduction ratio $r=16$ (`Linear(C, C//16) → ReLU → Linear(C//16, C)`), adding nonlinear parameter overhead.
  * **ECA** (Wang et al., 2020) replaces dense layers with global average pooling followed by a single 1D convolution of adaptive odd kernel size $k = \left\lceil \frac{\log_2 C + 1}{2} \right\rceil$ ($k=3$ at $C=32$), adding only **~1.2% MACs / ~5% normalized cost** over plain `sep_conv_3x3` (`c = 0.7136` vs. `0.6800` at stride 1).

### C. Efficiency, Regularization & Diagnostic Terms
* **MACs (Multiply-Accumulate Operations)**: Measured via `fvcore.nn.FlopCountAnalysis` (`1 MAC = 1 multiply + 1 add`). Under `fvcore` convention, convolutions and linear layers count MACs, while **pooling, BatchNorm, and ReLU count as `0` MACs**.
* **Parameters (M) & Model Disk Size (MB)**: Total learnable weights in millions, and exact disk footprint (`bytes / 2^20`) of the weights-only `state_dict` (`model_weights.pt`, not the training resume checkpoint).
* **$\lambda$ (Efficiency Penalty Weight)**: Scalar controlling how strongly `search.py` penalizes expected architectural cost $\mathbb{E}[\alpha]$ relative to validation cross-entropy loss $\mathcal{L}_{\text{val}}$.
* **$\mathbb{E}[\alpha]$ (`eff`)**: Softmax-weighted expected cost summed across all `14` Normal edges (using stride-1 cost $c_1$) and `14` Reduction edges (using stride-2 cost $c_2$ on the first 8 edges and $c_1$ on the remaining 6 edges), computed in `float32`. Always computed and logged (detached when $\lambda = 0$) as a control trace.
* **$r$-Ratio (`r = lam * E[alpha] / ce_a`)**: Ratio of efficiency penalty term to validation cross-entropy loss at the end of a 5-epoch pilot, measuring whether the efficiency gradient will be ignored, balanced, or cause collapse.
* **Architecture Collapse (Skip Overload / Degeneracy)**: A well-known DARTS failure mode where parameter-free operations (`skip_connect`, `max_pool_3x3`, `avg_pool_3x3`) carry near-zero cost and let gradients flow easily early in training, causing the optimizer to replace all learnable convolutions with empty skips/pooling.
* **`learnable_ops`**: Refined threshold-free structural health count in a derived genotype:
  $$\text{learnable\_ops} = 16 - (\text{pool} + \text{skip} + \text{zero})$$
* **Drop-Path (Stochastic Depth)**: Regularization during retraining that randomly drops entire non-identity operation paths in a cell with probability linearly ramped from `0.0` at epoch 0 to `0.2` at epoch 49 (never applied to `skip_connect`).
* **AMP (Automatic Mixed Precision)**: Runs forward/backward passes in `float16` where safe via `torch.autocast` and dual `GradScaler`s (`a_scaler`, `w_scaler`), while casting $\mathbb{E}[\alpha]$ and cross-entropy to `float32` before computing $\mathcal{L}_{\text{val}} + \lambda \mathbb{E}[\alpha]$.
* **Pareto Frontier**: The set of non-dominated models where you cannot improve accuracy without increasing cost (MACs, params, or latency), and cannot reduce cost without sacrificing accuracy.
* **SALP (Stage-Aware Latency Predictor)**: Our post-evaluation latency predictor (`scripts/stage_aware_latency.py`) that profiles primitives across all actual network channel/spatial stages plus the fixed network **skeleton** (stem, `pre0`/`pre1` $1\times 1$ convs, node add/concat, global pool, classifier).

---

## 3. Dataset Deep Dive: CIFAR-10 & Data Hygiene

| Property | Exact Specification (`thriftnas/data/cifar10.py`) |
| :--- | :--- |
| **Dataset** | CIFAR-10 (60,000 RGB images, $32 \times 32 \times 3$) |
| **Classes (10, balanced)** | `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck` (6,000 images/class) |
| **Channel Normalization** | `mean = (0.4914, 0.4822, 0.4465)`, `std = (0.2470, 0.2435, 0.2616)` |
| **Training Augmentation** | `RandomCrop(32, padding=4)` + `RandomHorizontalFlip(p=0.5)` (No Cutout; No auxiliary head) |
| **Evaluation Transform** | `ToTensor()` + `Normalize(mean, std)` only (no augmentation) |

### Strict 3-Way Data Split Integrity
To prevent test-set leakage or weight/architecture overfitting:
1. **Search Phase (`get_search_loaders`, `seed=0`)**:
   * Draws a deterministic permutation of the 50,000 training images.
   * **10,000 images** $\rightarrow$ `weight_loader` (updates supernet weights $w$).
   * **10,000 disjoint images** $\rightarrow$ `alpha_loader` (updates architecture weights $\alpha$ and acts as proxy validation).
   * **30,000 training images unused**; **10,000 test images strictly untouched**.
2. **Retrain Phase (`get_retrain_loader`)**:
   * Trains `NetworkCIFAR` and baselines from scratch on the **full 50,000 training images** (batch size `96`, `50` epochs).
3. **Test Phase (`get_test_loader(final_report=True)`)**:
   * Gated behind `final_report=True`. Evaluated **strictly once** after the final epoch (epoch 49). Per-epoch logs (`retrain_log.csv`) contain zero test metrics.

---

## 4. End-to-End System Architecture & Pipeline

```text
[1. Offline Op Profiling]   scripts/profile_ops.py
   │  C=32, 16x16, 1 CPU thread, 20 warmup, 200 timed runs -> results/cost_table.json
   ▼
[2. 5-Epoch Pilot Screen]   scripts/run_pilot.py + analyze_pilot.py (~20-28 min)
   │  Compute r = lam * E[alpha] / ce_a & learnable_ops -> Screen out collapse
   ▼
[3. 25-Epoch Bilevel Search] search.py (5-cell SearchNetwork, C=16, batch=48, AMP)
   │  Alpha: Adam(lr=3e-4) on 10k D_val | Weights: SGD(lr 0.025->0.001) on 10k D_train
   ▼
[4. Genotype Derivation]    derive_genotype() -> genotype.json + Graphviz cell PNGs
   │  Keep top-2 non-zero incoming edges per intermediate node (8 normal + 8 reduce)
   ▼
[5. 50-Epoch Retraining]    retrain.py & eval_baselines.py (configs/shared.yaml)
   │  8-cell NetworkCIFAR (C_init=36), 50k train set, batch=96, Drop-Path 0->0.2
   ▼
[6. Single-Shot Evaluation] evaluate.py -> results/results.csv & results/results.md
   │  10k held-out test set + Params, MACs, Disk Size (MB), CPU Latency (200 runs)
   ▼
[7. Offline Demos & Plots]  scripts/make_plots.py | app.py (Gradio) | presentation_app.py (Streamlit)
```

### Cost Function Formula (`results/cost_table.json`)
For each of the 16 `(op, stride)` pairs ($8 \text{ ops} \times 2 \text{ strides}$), both latency and MACs are normalized by the **global maximum across all 16 entries** (`lat_max = 0.3784 ms`, `mac_max = 966,656 MACs`) so stride-1 and stride-2 costs live on the same scale:
$$c(o, s) = 0.5 \cdot \frac{\text{lat}(o, s)}{\text{lat}_{\max}} + 0.5 \cdot \frac{\text{MACs}(o, s)}{\text{MACs}_{\max}}$$

| Operation | Stride 1 Median (ms) | Stride 1 MACs | Stride 1 Cost $c$ | Stride 2 Median (ms) | Stride 2 MACs | Stride 2 Cost $c$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `skip_connect` | 0.0008 | 0 | **0.0011** | 0.0915 | 69,632 | **0.1570** |
| `zero` | 0.0050 | 0 | **0.0066** | 0.0146 | 0 | **0.0193** |
| `avg_pool_3x3` | 0.0507 | 0 | **0.0670** | 0.0217 | 0 | **0.0287** |
| `max_pool_3x3` | 0.1891 | 0 | **0.2499** | 0.0746 | 0 | **0.0986** |
| `dil_conv_3x3` | 0.0971 | 352,256 | **0.3105** | 0.1376 | 88,064 | **0.2274** |
| `sep_conv_3x3` | 0.2388 | 704,512 | **0.6800** | 0.1868 | 176,128 | **0.3379** |
| `eca_sep_conv_3x3` | 0.2610 | 712,800 | **0.7136** | 0.3784 | 178,272 | **0.5922** |
| `sep_conv_5x5` | 0.2213 | 966,656 | **0.7924** | 0.1837 | 241,664 | **0.3678** |

*(Note: 13 of 16 entries triggered the `std > 10% of median` noise flag on Windows CPU micro-benchmarking, which is a key reason we blend empirical latency with analytical MACs.)*

### CIFAR-10 Baseline Adaptations (`thriftnas/models/baselines.py`)
To make comparisons completely fair on $32\times 32$ inputs:
* **ResNet-20 (CIFAR version)**: $3\times 3$ stem ($3 \to 16$, stride 1), 3 stages of 3 BasicBlocks (`16, 32, 64` channels, stride 2 downsampling at stages 2 and 3), Global Avg Pool, `Linear(64, 10)`. Total = `20` weighted layers, `0.2725M` params, `41.22M` MACs.
* **MobileNetV2 (CIFAR-adapted, width 1.0)**: Changed ImageNet stride-2 stem and stage-2 stride-2 to **`stride=1`** to preserve $32\times 32$ spatial resolution; downsamples at stage 3 (`c=32`), stage 4 (`c=64`), and stage 6 (`c=160` $\to 4\times 4$); `Linear(1280, 10)` head; no Cutout; no auxiliary head; identical 50-epoch SGD cosine training recipe (`configs/shared.yaml`).

---

## 5. Complete Accuracy, Efficiency & Benchmark Results

All full models were trained from scratch on the 50,000 CIFAR-10 training images for **50 epochs** (`batch_size=96`, SGD lr `0.025 → 0.0`, momentum `0.9`, weight decay `3e-4`, `seed=0`) and evaluated **once** on the 10,000 test images (`results/results.md`, `results/results.csv`, and `final_metrics.json`).

### Master Benchmark Comparison Table

| Model | Top-1 Test Acc (%) | Params (M) | MACs (M) | Disk Size (MB) | Measured CPU Latency (ms, mean ± std) | Old Lookup Pred. Latency (ms) | Old Pred. Error (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ThriftNAS ($\lambda = 0.0$, Vanilla DARTS)** | **93.39%** | 1.3950 | 242.60 | 5.65 | $40.96 \pm 3.92$ | 12.46 | 69.6% |
| **ThriftNAS ($\lambda = 0.01$, Balanced)** | **93.38%** | **1.2750** | **223.58** | **5.15** | $43.10 \pm 5.10$ | 11.75 | 72.7% |
| **MobileNetV2 (CIFAR-adapted)** | **92.01%** | 2.2367 | 91.28 | 8.77 | $7.47 \pm 0.23$ | — | — |
| **ResNet-20 (CIFAR)** | **89.98%** | 0.2725 | 41.22 | 1.09 | $2.60 \pm 0.03$ | — | — |
| **ThriftNAS ($\lambda = 0.1$, Heavy Penalty)** | **82.38%** | 0.4952 | 101.09 | 1.94 | $10.58 \pm 1.81$ | 0.49 | 95.3% |

*(Additional 1-epoch smoke verification runs logged in `results/results.md`: `ThriftNAS (lam=0, 1ep)`: `52.33%`, `MobileNetV2 (1ep)`: `50.64%`, `ResNet-20 (1ep)`: `44.14%`. An independent second 50-epoch retrain of $\lambda=0.0$ across machines achieved `93.13%`, showing a `0.26%` cross-run spread.)*

### Discovered Topologies (25-Epoch Searches)

| Search Run | Final `ce_w` | Final $\mathbb{E}[\alpha]$ | Normal Cell Kept Ops (8 edges) | Reduction Cell Kept Ops (8 edges) | Learnable Ops (of 16) |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **$\lambda = 0.0$** | 0.1873 | 8.9201 | **6× `eca_sep_conv_3x3`**, 1× `sep_conv_3x3`, 1× `dil_conv_3x3` | 7× `max_pool_3x3`, 1× `skip_connect` | **8 / 16** |
| **$\lambda = 0.01$** | 0.2077 | 8.3729 | **4× `eca_sep_conv_3x3`**, 2× `sep_conv_3x3`, 1× `dil_conv_3x3`, 1× `max_pool_3x3` | 6× `max_pool_3x3`, 2× `skip_connect` | **7 / 16** |
| **$\lambda = 0.1$** | 0.3253 | 5.0338 | **8× `skip_connect`** | 3× `max_pool_3x3`, 5× `skip_connect` | **0 / 16** *(Collapsed)* |

### Key Competitive Wins (What Beats Prior Benchmarks)
1. **Beats MobileNetV2 in Accuracy & Parameter Efficiency**:
   * **+1.37% higher Top-1 accuracy** (`93.38%` vs. `92.01%`, test loss `0.2385` vs. `0.3184`).
   * **43.0% fewer parameters** (`1.2750M` vs. `2.2367M`).
   * **41.3% smaller model file size** (`5.15 MB` vs. `8.77 MB`).
2. **Beats ResNet-20 in Accuracy**:
   * **+3.40% higher Top-1 accuracy** (`93.38%` vs. `89.98%`).
3. **Matches Unconstrained Vanilla DARTS ($\lambda=0.0$) at Lower Cost**:
   * Achieves virtually identical accuracy (`93.38%` vs. `93.39%`, just `-0.01%`) while saving **19.02M MACs** (`223.58M` vs. `242.60M`), **120K parameters**, and **0.50 MB** disk size.
4. **Why MobileNetV2 & ResNet-20 Are Faster on CPU Despite More Params (MobileNetV2)**:
   * MobileNetV2 (`7.47 ms`) and ResNet-20 (`2.60 ms`) are sequential single-path networks that map cleanly to fused MKL-DNN CPU kernels and contiguous L1/L2 cache lines. DARTS cells (`43.10 ms`) contain multi-branch DAGs with 4-way concatenations and depthwise-separable branches, creating CPU thread-synchronization and memory-scattering overhead.

---

## 6. What We Fulfilled (Spec Compliance & Deliverables)

Every specification milestone in `PROJECT_SPEC.md` and pipeline deliverable is implemented and verified:

* **Modular Package & CLIs**: Clean `thriftnas/` package (`data`, `ops`, `models`, `trainers`, `utils`) plus root scripts (`search.py`, `retrain.py`, `eval_baselines.py`, `evaluate.py`, `predict_image.py`, `app.py`, `presentation_app.py`) and `scripts/` utilities.
* **Single Source of Truth**: `configs/shared.yaml` enforces identical `epochs: 50` and `batch_size: 96` across ThriftNAS and all baselines.
* **Strict Evaluation Hygiene**: Test set is gated (`final_report=True`) and evaluated once after epoch 49; per-epoch logs never leak test metrics.
* **Fault-Tolerant Training**: Atomic `.tmp` $\to$ `os.replace` checkpointing (`checkpoint.pt`), full resume support, CUDA AMP with `clip_grad_norm_(5)`, and explicit OOM guidance.
* **Complete Experimental Suite**:
  * Op cost tables (`cost_table.json`, `cost_table_flops_only.json`)
  * 5-epoch pilots ($\lambda \in \{0.0, 0.01, 0.1, 1.0\}$ + FLOPs-only ablations)
  * 25-epoch searches & 50-epoch retrains ($\lambda \in \{0.0, 0.01, 0.1\}$)
  * Baselines (`ResNet-20`, `MobileNetV2`)
  * Attention ablation (`scripts/run_attention_ablation.py`, `results/ablation_attention_summary.csv`)
  * Stage-Aware Latency Predictor (`scripts/stage_aware_latency.py`, `results/latency_predictor/`)
* **Publication Figures (`results/figures/`)**: 300-DPI Pareto curves (`pareto_acc_vs_macs.png`, `pareto_acc_vs_latency.png`), $\lambda$-ablation, skip-count vs. $\lambda$, $\mathbb{E}[\alpha]$ evolution, per-epoch $\alpha$ evolution, Graphviz cell DAGs (`cell_normal.png`, `cell_reduce.png`), and `latency_predictor.png`.
* **Automated Test Suite**: **203 unit & integration tests** collected across 12 test suites (`tests/test_*.py`).
* **Two Offline Interactive UIs**:
  * **Gradio Live Demo (`app.py`)**: 4 tabs (*Classify*, *Compare All Models*, *Benchmark Results*, *Search Replay* with Graphviz cell graphs).
  * **Streamlit Presentation Deck (`presentation_app.py`)**: 15-slide interactive viva dashboard with metric cards and speaker notes.

---

## 7. Every Innovation & Research Contribution We Made

To clearly separate **prior art** (DARTS, FBNet, ProxylessNAS) from **what ThriftNAS genuinely contributes**, here are our 5 specific innovations—along with the measured proof for each:

### Innovation 1: The $r$-Ratio & `learnable_ops` Early Screening Diagnostic
* **Problem**: In existing HW-NAS, selecting $\lambda$ requires running expensive multi-hour searches blindly. Choosing $\lambda$ too high causes silent collapse into empty skip connections.
* **Our Method**: Run a **5-epoch pilot (~25–28 min)** and measure:
  $$r = \frac{\lambda \cdot \mathbb{E}[\alpha]}{\mathcal{L}_{\text{val}}} \quad \text{and} \quad \text{learnable\_ops} = 16 - (\text{pool} + \text{skip} + \text{zero})$$
* **Scientific Self-Correction (Out-of-Sample Validation)**:
  * Initially we hypothesized $0.05 \le r \le 1.0$ as the "balanced" band.
  * When we tested out-of-sample at $\lambda = 0.01$ (`r = 0.0856`, `skip=2`) and $\lambda = 0.1$ (`r = 0.755`, `skip=11`), we discovered $\lambda=0.01$ barely changed the architecture (`93.38%`), while $\lambda=0.1$ lost **11 accuracy points** (`82.38%`)!
  * Moreover, `skip_count` alone missed pooling collapses (which pushed us to define `learnable_ops`).
  * **Refined Evidence-Based Rule**:
    * `r ≲ 0.1` and `learnable_ops ≥ 14/16` $\rightarrow$ **Too weak** (behaves like $\lambda=0$)
    * `learnable_ops ≤ 4/16` $\rightarrow$ **Collapsing** (abort—saves ~22 GPU-hours of wasted sweeps)
    * `0.1 < r < 0.5` and `8 ≤ learnable_ops ≤ 13` $\rightarrow$ **Candidate sweet-spot band** ($\lambda \in [0.02, 0.05]$)
    * `r > 2.0` or `learnable_ops = 0` $\rightarrow$ **Fully degenerate** (e.g., $\lambda=1.0$: `r = 6.611`, normal cell = 8× `skip_connect`, reduce = 8× `avg_pool_3x3`)

### Innovation 2: Searchable Channel Attention (`eca_sep_conv_3x3`)
* **Difference from Prior Art**: MobileNetV3 and EfficientNet rely on humans hand-placing SE blocks per stage. Classic DARTS has **zero** attention primitives.
* **Our Design**: Added `eca_sep_conv_3x3` as the 8th searchable primitive at only a **~5% cost premium** (`c = 0.7136` vs. `0.6800` for plain `sep_conv_3x3` at stride 1).
* **Finding**: Given free choice ($\lambda=0.0$), DARTS selected `eca_sep_conv_3x3` on **6 out of 8** normal-cell edges; under $\lambda=0.01$, it still retained ECA on **4 out of 8** normal-cell edges—showing differentiable search naturally favors lightweight channel attention when priced fairly.

### Innovation 3: Stride-Aware Hybrid Cost Modeling (Latency + MACs)
* **Design**: Combines empirical single-threaded CPU latency with `fvcore` MACs (`50/50`) normalized globally across all 16 `(op, stride)` pairs, explicitly modeling the reduction cell's **8 stride-2 edges + 6 stride-1 edges**.
* **Why Both Terms Matter**: MACs assign `0` cost to pooling/BN/ReLU, while CPU latency exhibits >10% variance on 13/16 micro-ops; combining them covers both blind spots.

### Innovation 4: Stage-Aware Latency Predictor (SALP) — Solving the 70–95% Error!
* **The Limitation We Found**: The original single-geometry lookup table (`C=32, 16x16`) underestimated end-to-end retrain network latency by **69.6% to 95.3%** (mean **89.2%** across 9 architectures on disk!), because:
  1. The retrain network executes cells across **3 channel/spatial stages** (`C=36@32x32`, `C=72@16x16`, `C=144@8x8`), not one fixed `C=32@16x16` stage.
  2. It omitted the genotype-independent **skeleton** (stem, cell `pre0`/`pre1` $1\times 1$ convs, node add+concat, global avg pool, classifier), which alone takes **`9.447 ms`** (up to **60.1%–68.9%** of total runtime on lightweight cells!).
* **Our SALP Solution (`scripts/stage_aware_latency.py`, `results/latency_predictor/`)**:
  * Profiles all 8 primitives across all **5 actual `(C, H, stride)` geometries** (`40` entries) + measures the fixed **skeleton** once (`9.447 ms`).
  * **Measured Improvement Across All 9 Architectures on Disk**:
    * **Mean Error**: Drops from **`89.2%`** (old lookup) $\rightarrow$ **`14.9%`** (zero-shot SALP) $\rightarrow$ **`1.3%`** (Leave-One-Out calibrated with $k = 1.175$, max LOO error `4.2%`).
    * **Spearman Rank Correlation**: Improves from **`0.933`** $\rightarrow$ **`1.000`** (perfect latency ordering across all 9 architectures!).
  * Example (`lam0.01`): Measured `79.822 ms` (uncalibrated benchmark run) $\mid$ Old pred `11.747 ms` (`85.3%` err) $\mid$ Zero-shot SALP `67.679 ms` (`15.2%` err) $\mid$ Calibrated SALP `79.523 ms` (`0.4%` err).

### Innovation 5: Clean Control Instrumentation (`E[alpha]` Always Logged)
* Even when $\lambda = 0.0$, `SearchTrainer` computes and logs $\mathbb{E}[\alpha]$ (detached from autograd), proving mathematically (`lam_eff = 0.0000` on every epoch) that the $\lambda=0.0$ control differs from ThriftNAS in **exactly one term**. Under $\lambda=0.0$, $\mathbb{E}[\alpha]$ rose from `8.915` to a peak of `9.226` and ended at `8.920`, proving unconstrained DARTS does *not* become efficient on its own.

---

## 8. Ablation Studies & Diagnostic Findings

### 1. Hybrid vs. MACs-Only Cost Table Ablation (5-Epoch Pilots)
Controlled comparison keeping $\lambda$, seed (`0`), epochs (`5`), and batch size (`48`) identical—changing only `cost_table.json` vs. `cost_table_flops_only.json`:

| Setting | Cost Table | Skip Ops (/16) | Pooling Ops (/16) | Cheap Ops Total (/16) | **Learnable Ops (/16)** | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **$\lambda = 0.01$** | Hybrid | 2 | 7 | 9 | **7** | Penalty too weak (~7.7% of loss); difference is search noise. |
| **$\lambda = 0.01$** | MACs-Only | 0 | 6 | 6 | **10** | Confirms $\lambda=0.01$ is below the active penalty threshold. |
| **$\lambda = 0.10$** | Hybrid | 11 | 4 | 15 | **1** (`dil_conv_3x3`) | Retains 1 learnable op because pooling has non-zero CPU latency. |
| **$\lambda = 0.10$** | MACs-Only | 10 | 6 | 16 | **0** *(Total collapse)* | Exploits 0-MAC `max_pool_3x3` to wipe out *all* learnable ops! |

*Key Takeaway*: Both cost tables collapse heavily at $\lambda = 0.10$ because parameter-free ops sit at a near-zero cost floor (`skip=0.001`, `pool=0` in MACs-only), proving $\lambda$ strength dominates cost-table composition—and proving `learnable_ops` is strictly superior to `skip_count` alone (since MACs-only had lower `skip_count` `10` vs `11`, yet was actually worse with `0` learnable ops).

### 2. Attention Variant Ablation (`scripts/run_attention_ablation.py`)
Tested `ECA` (`eca_sep_conv_3x3`) vs. `SE` (`se_sep_conv_3x3`) vs. `No attention` (`sep_conv_3x3_dup`) for `5` epochs at $\lambda = 0.1, \text{seed}=0$ (`results/ablation_attention_summary.csv`):

| Variant | Slot-6 Op | Final Val Acc (%) | Final $\mathbb{E}[\alpha]$ | Skip Count | Attention Edges Selected | Normal Cell Ops |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **ECA (default)** | `eca_sep_conv_3x3` | 64.08% | 6.046 | 11 | 0 / 8 | `max_pool_3x3`, `dil_conv_3x3`, 6× `skip_connect` |
| **SE** | `se_sep_conv_3x3` | 64.98% | 6.329 | 11 | 0 / 8 | `max_pool_3x3`, `dil_conv_3x3`, 6× `skip_connect` |
| **No attention** | `sep_conv_3x3_dup` | 66.39% | 6.807 | 12 | 0 / 8 | `max_pool_3x3`, 7× `skip_connect` |

*Key Observation*: At $\lambda = 0.1$, the strong efficiency penalty stripped out attention across all 3 variants (`0/8` selected). Testing this 3-way ablation at $\lambda = 0.0$ or inside the sweet-spot band $\lambda \in [0.02, 0.05]$ is an immediate high-value next experiment.

---

## 9. Honest Limitations & Future Scope (Viva Defense Prep)

Being upfront about limitations demonstrates scientific maturity:
1. **Single-Seed Runs**: Main experiments used `seed=0` due to laptop GPU time constraints (except $\lambda=0.0$, which showed a `0.26%` spread across two independent runs: `93.39%` vs. `93.13%`).
2. **Unsampled Sweet-Spot $\lambda$ Band**: Our completed full runs ($\lambda \in \{0.0, 0.01, 0.1\}$) show the transition between "nearly unconstrained" ($\lambda=0.01$, `93.38%`) and "over-penalized collapse" ($\lambda=0.1$, `82.38%`) happens sharply inside **$\lambda \in (0.01, 0.1)$** (specifically `0.02–0.05`, as identified by our revised diagnostic). Sampling $\lambda \in \{0.02, 0.03, 0.05\}$ is the #1 next experiment to populate the knee of the Pareto curve.
3. **Attention Ablation at Low $\lambda$**: Running the ECA vs. SE vs. No-attention ablation at $\lambda=0.0$ / $\lambda=0.03$ will isolate ECA's true accuracy gain from capacity effects.
4. **Cross-Device Timing**: Latency was profiled and tested on the same laptop CPU; timing on an unseen ARM/embedded CPU will rigorously test hardware generalization.
5. **Future Research Trajectory**:
   * **Dynamic Lagrangian Dual Optimization**: Auto-tune $\lambda^{(t+1)} = \max(0, \lambda^{(t)} + \eta_\lambda(\mathbb{E}[\alpha] - \mathcal{B}_{\text{target}}))$ to hit a hard budget without manual sweeps.
   * **Cost-Floor Protection**: Price parameter-free ops at the mean cost of learnable ops (or enforce a minimum `learnable_ops` constraint) so penalties shift cells toward cheap convolutions like `dil_conv_3x3` rather than empty skips.
   * **GNN Latency Surrogate & Zero-Shot Proxies (SynFlow / NTK)**: Model non-additive kernel fusion and prune degenerate edges at epoch 0.

---

## 10. Demo & Execution Cheat Sheet for Tomorrow

```powershell
# 1. Interactive 15-Slide Viva Presentation Dashboard (Recommended for Presenting)
streamlit run presentation_app.py

# 2. Interactive 4-Tab Live Inference & Model Comparison Demo (Gradio)
python app.py

# 3. Verify 203 Automated Unit & Integration Tests
pytest

# 4. Run Stage-Aware Latency Predictor (SALP) Verification
python scripts/stage_aware_latency.py
```
