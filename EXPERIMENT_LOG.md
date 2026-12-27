# Experiment Log — Decoder-Free Spiking Deep SVDD for LHC L1 Anomaly Detection

## 0. Environment, Data & Reproducibility Protocol

* **Repository:** `https://github.com/aridness/SNN-AE` (forked from `bmdillon/snn-autoencoders`)
* **Line Endings:** Enforced LF (`* text=auto eol=lf`) via `.gitattributes` across Windows VS Code and Kaggle Linux containers.
* **Software Stack:** Python 3.12+ (Kaggle), PyTorch 2.x, `snnTorch 1.0.0`, `neurobench 2.4.0`, `hls4ml[snn]`, `PyYAML`, `scikit-learn`.
* **Compute Infrastructure:** Kaggle NVIDIA T4 GPU (training/inference) & local Windows `.venv` (development/plotting).
* **Dataset & Preprocessing (`data_utils.py`):**
  * **Source:** CMS Anomaly Detection Challenge 2021 (ADC2021) HDF5 dataset.
  * **Sample Size:** `100,000` events per class (`sm` background; `A4l`, `h0`, `hc`, `LQ` BSM signals).
  * **Features (`input_dim = 19`):** Transverse momenta ($p_T$) for MET, up to $4e$, $4\mu$, and $10j$ (`drop_angles=True`, `add_one_hot=False`).
  * **Normalization:** `pt_norm_method="max_per_category"`, `pt_offset=0.1`.
* **Evaluation Protocol:** 3 independent random initializations (`num_nets = 3`, reported as $\text{mean} \pm \text{std}$). Metrics: ROC AUC, background rejection $\epsilon_b^{-1}$ at $\epsilon_s = 0.3$, Significance Improvement Characteristic ($\text{SIC} = \epsilon_s / \sqrt{\epsilon_b}$), and `NeuroBench` static/workload metrics.

---

## Stage 1: Baseline Reproduction (`DNN-AE` & `SNN-AE`)

* **Status:** Completed
* **Scripts:** `train_baseline.py`, `snnae.py`
* **Artifacts:** `baseline/dnn-ae/`, `baseline/snn-ae/` (`args.yaml`, `stats.txt`, `roc.png`, `net_0..2_weights.pt`)
* **Configuration:**
  * Architecture: `19 -> 24 -> 12 -> 4 -> 12 -> 24 -> 19`
  * Optimizer & Training: Adam (`lr=0.001`, $\beta_1=0.9, \beta_2=0.999$), MSE loss, `batch_size=1000`, `num_epochs=400`, `quant=False`.
  * `SNN-AE` Temporal Params: `num_steps=20`, LIF decay `beta=0.9`, threshold `thresh=1.2` (final decoder layer threshold `1000 * thresh` for continuous membrane readout). Input linear projection `encoder_layers[0]` computed once outside the $T=20$ loop.

### Stage 1 Physics Results (`stats.txt`)

| Signal | DNN-AE AUC | SNN-AE AUC | DNN-AE $\epsilon_b^{-1}$ ($\epsilon_s=0.3$) | SNN-AE $\epsilon_b^{-1}$ ($\epsilon_s=0.3$) |
| :--- | :--- | :--- | :--- | :--- |
| **$A \to 4\ell$ (`A4l`)** | $0.8860 \pm 0.0174$ | $0.8871 \pm 0.0045$ | $471.24 \pm 195.01$ | $241.53 \pm 53.88$ |
| **$h^0 \to \tau\tau$ (`h0`)** | $0.7108 \pm 0.0320$ | $0.7278 \pm 0.0061$ | $19.69 \pm 1.95$ | $19.30 \pm 0.53$ |
| **$h^\pm \to \tau\nu$ (`hc`)** | $0.8879 \pm 0.0159$ | $0.8997 \pm 0.0066$ | $96.37 \pm 6.14$ | $85.98 \pm 1.21$ |
| **$LQ \to b\tau$ (`LQ`)** | $0.8245 \pm 0.0194$ | $0.8356 \pm 0.0026$ | $34.89 \pm 2.85$ | $32.94 \pm 3.19$ |

* **Final MSE Loss:** `DNN-AE`: $0.000056 \pm 0.000008$ | `SNN-AE`: $0.000103 \pm 0.000002$
* **Mean Firing Rate (`SNN-AE`):** $0.1992 \pm 0.0303$
* **Key Observation:** `SNN-AE` achieves higher global AUC and 3x–7x lower run-to-run variance than `DNN-AE`, but higher reconstruction MSE degrades background rejection at tight trigger working points ($\epsilon_s = 0.3$).

---

## Stage 2: Baseline Hardware & Workload Profiling (`NeuroBench`)

* **Status:** Completed
* **Script:** `profile_neurobench.py`
* **Artifacts:** `baseline/dnn-ae/neurobench_stats.json`, `baseline/snn-ae/neurobench_stats.json`
* **Methodological Notes:**
  * Evaluated over `100,000` `sm` background events (`batch_size=1000`).
  * Wrapped `SNNAE` with `SNNTorchModel(..., custom_forward=True)` and `.unsqueeze(0)` to match `NeuroBench 2.4.0`'s batch-first transpose convention.

### Stage 2 Hardware Metrics (`neurobench_stats.json`)

| Metric | DNN-AE | SNN-AE | Notes |
| :--- | :--- | :--- | :--- |
| **Footprint (Bytes)** | $6,716.0 \pm 0.0$ | $6,836.0 \pm 0.0$ | Full encoder + decoder parameters |
| **Connection Sparsity** | $0.0$ | $0.0$ | Unpruned dense layers |
| **Activation Sparsity** | $34.19\% \pm 4.30\%$ | $80.08\% \pm 3.03\%$ | Complements $0.1992$ firing rate |
| **Effective MACs / event** | $788.57 \pm 61.52$ | $78.37 \pm 0.00$ | Input layer evaluated once outside $T$ loop |
| **Effective ACs / event** | $0.00$ | $5,757.37 \pm 774.03$ | Event-driven binary spike accumulations |
| **Dense Ops / event** | $1,584.0$ | $23,016.0$ | Unrolled over $T=20$ time steps |

---

## Stage 3: Decoder-Free Spiking Deep SVDD (`SNN-DSVDD`) Implementation

* **Status:** In Progress
* **Scripts:** `snn_dsvdd.py`, `train_dsvdd.py`
* **Git Commit:** `<COMMIT_HASH>`
* **Architecture & Collapse Safeguards:**
  1. **Encoder-Only Topology:** `19 -> 24 -> 12 -> D_z` (removes 3 decoder LIF layers `D_z -> 12 -> 24 -> 19` and $T$-step input delay buffer).
  2. **Bias Removal:** `bias=False` on all `nn.Linear` layers.
  3. **Initialization:** Encoder weights copied from `baseline/snn-ae/net_{i}_weights.pt` (for `D_z=4`; layers `0, 2` copied for `D_z=10, 16`).
  4. **Hypersphere Center $c$:** Computed via single `torch.no_grad()` pass on `sm` training set; clamped $|c_j| \ge 0.05$.
  5. **Readout Modes (`hls4ml[snn]` compatible):**
     * `Membrane-DSVDD`: $s(x) = \|u_T(x) - c\|_p^p$ ($p \in \{1, 2\}$)
     * `Spike-Count-DSVDD`: $s(x) = \|\frac{1}{T}\sum_{t=1}^T S_t(x) - c\|_1$
  6. **Training Objective:** $\mathcal{L}_{\text{DSVDD}} = \frac{1}{B}\sum_{i=1}^B s(x_i) + \lambda_{\text{var}} \sum_{j=1}^{D_z} \max(0, \gamma - \text{std}(z_{:,j}))$ (`gamma=<VAL>`, `lambda_var=<VAL>`).
* **Collapse Verification:** Latent $\text{std}(z)$ stayed above `<MIN_STD>` and hidden firing rate stayed at `<RATE>` across all epochs.

---

## Stage 4: Multi-Seed Ablation & Latent Width Sweep ($D_z \in \{4, 10, 16\}$)

* **Status:** Pending
* **Artifacts:** `runs/<method>_<readout>_dz<dim>/` (`args.yaml`, `metrics.json`, `seed_0..2_weights.pt`)
* **Git Commit:** `<COMMIT_HASH>`

### Stage 4 Summary Table (Mean ± Std across 3 seeds)

| Model Variant | $D_z$ | `A4l` AUC / $\epsilon_b^{-1}(0.3)$ | `h0` AUC / $\epsilon_b^{-1}(0.3)$ | `hc` AUC / $\epsilon_b^{-1}(0.3)$ | `LQ` AUC / $\epsilon_b^{-1}(0.3)$ | Footprint (B) | Effective ACs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SNN-AE` (Baseline) | 4 | `0.8871 / 241.53` | `0.7278 / 19.30` | `0.8997 / 85.98` | `0.8356 / 32.94` | `6,836` | `5,757.37` |
| `Membrane-DSVDD (L2)` | 4 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Membrane-DSVDD (L1)` | 4 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Spike-DSVDD (L1)` | 4 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Membrane-DSVDD (L1)` | 10 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Spike-DSVDD (L1)` | 10 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Membrane-DSVDD (L1)` | 16 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Spike-DSVDD (L1)` | 16 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |

---

## Stage 5: FPGA Firmware & Latency Verification (`hls4ml[snn]`)

* **Status:** Pending
* **Script:** `synthesize_hls4ml.py`
* **Target Part & Clock:** `<PART_NAME>` @ `<CLOCK_NS>` ns (`window_size=20`)
* **Verification:** C-simulation max absolute error vs. PyTorch: `<MAX_ERR>`

| Model | Latency (Cycles / ns) | Initiation Interval (II) | LUTs | FFs | DSPs | BRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SNN-AE` (`Dz=4`) | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Membrane-DSVDD` (`Dz=4`) | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `Spike-DSVDD` (`Dz=4`) | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |