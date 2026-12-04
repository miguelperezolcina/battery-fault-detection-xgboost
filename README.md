# Battery fault detection & localisation with XGBoost

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-multiclass-1F6FB2) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

*[Leer en español](README.es.md)*

Detects **whether** an electrical fault (partial short circuit) has occurred in a 9-cell lithium-ion battery pack, **where** it is, and **under which operating regime** (charge or discharge). It does this using only cell **temperatures**, the **pack current** and the **state of charge**, without monitoring individual cell currents.

> 🎓 **Bachelor's thesis (TFG)** defended on completing my degree in **Energy Engineering** at Universidad Politécnica de Madrid (ETSI Minas y Energía), 2026. *Title: "Detección de fallos en baterías mediante Inteligencia Artificial: desarrollo de un modelo XGBoost basado en perfiles de temperatura"*. Supervised by Daniel Serrano Jiménez.

<p align="center">
  <img src="reports/figures/inference_test_case_11.png" width="80%" alt="Prediction over a full unseen test run: healthy until the fault at t = 321 s, then class 11">
</p>

*Full unseen simulation (Test Case 11: discharge, fault in strings 1 and 2 plus terminals, injected at t = 321 s). The model stays on "healthy discharge" (class 1) and switches to the correct fault class at the instant the fault appears.*

---

## Why it works: the physics

A partial short circuit makes the faulty string carry a different current from the healthy ones. Joule losses then change, so **the faulty string heats up differently from the rest**:

- In **discharge**, it heats up faster.
- In **charge**, it heats up less than the others.

The fault therefore leaves a **spatial thermal fingerprint** across the pack. The model learns to read that fingerprint from how each cell's temperature deviates from the pack average over time.

## Problem set-up

| | |
|---|---|
| **System** | 3S3P pack (3 cylindrical cells in series per string × 3 strings in parallel), Thevenin 1st-order electrical model coupled to a thermal model, built in MATLAB/Simulink |
| **Faults** | Short-circuit resistances in string 1, string 2, string 3 and the pack terminals, in every combination: 2⁴ fault combinations × 2 regimes = **32 classes** |
| **Classes** | 1–16 = **discharge** (1 = healthy); 17–32 = **charge** (17 = healthy). See the full list in [`inference.py`](inference.py) |
| **Dataset** | **1,912 simulations** of 601 s each (~60 per class, 1.15 M rows), generated with Simulink Test Manager from the model in [`simulink/`](simulink/). Randomised current (3.5–21 A), fault resistance (1–10 Ω) and fault instant (50–600 s) |
| **Inputs** | 9 cell temperatures, their rate of change, pack current, SOC and dSOC/dt |

## Approach

1. **Labelling.** Each faulty run starts in the healthy class of its regime. The fault onset is located automatically with physical rules (jumps in the temperature rate and changes in the thermal slope), and every row from that instant on takes the fault label. Runs where no onset is found are discarded (23 out of 1,912).
2. **Feature engineering.** Sliding windows of 30 s (stride 5 for training, 1 for inference) over 22 base signals:
   - per-cell temperature rate (`Vt_i`);
   - per-cell **deviation from the pack mean temperature** (`T_i_dev`), which carries the spatial fingerprint;
   - slope of the mean temperature;
   - SOC, dSOC/dt and current.

   Each window is summarised with 6 statistics (mean, std, slope, last, min, max), giving **132 features**.
3. **Model.** Multiclass XGBoost (`hist`, GPU if available).
   - Hyperparameters and window size were tuned with **Optuna** (30 trials).
   - Tuning used 3-fold `StratifiedGroupKFold` **grouped by simulation**, optimising weighted precision to reduce false alarms.
4. **Inference.** Takes a raw Simulink export (or a pre-processed file) and rebuilds the same features. It then predicts a class every second, reports the regime, the final class and the first stable fault instant, and plots the timeline.

> **Why XGBoost?** An LSTM was tried first, but it was hard to push its accuracy further. Gradient-boosted trees on physically meaningful window statistics were more accurate, run on a plain CPU and are easier to interpret.

## Results

All metrics are computed on **284 held-out simulations** (15 %, stratified by class) that the model never saw during training or tuning.

**Per full run.** This mirrors real use: at the end of a run, has the model got it right?

| Metric | Value |
|---|---|
| Regime identified correctly (charge vs discharge) | **100 %** |
| Faulty runs flagged as faulty | **99.6 %** (263 / 264) |
| Faulty runs with the **exact fault location** | **87.9 %** |
| Healthy runs with a false alarm at the end | 3 / 20 |

**Per window** (32,660 test windows): accuracy **0.90**, weighted F1 **0.90**, macro F1 **0.84**. The full report is in [`models/classification_report.txt`](models/classification_report.txt).

<p align="center">
  <img src="reports/figures/confusion_matrix.png" width="85%" alt="Confusion matrix on unseen simulations">
</p>

**Where it fails, and why it makes physical sense.** Most errors come from a few pairs of faults that are **spatially symmetric**:

- a fault at the **terminals**;
- a fault in **all three strings**;
- a fault in all three strings **plus** the terminals.

In all three cases every string is affected equally, so there is no thermal asymmetry for the model to exploit. Examples: 9 ↔ 12, 4 ↔ 9, 25 ↔ 20 / 28, 20 ↔ 28. Adding a signal that is not purely thermal (for example the terminal voltage) is the natural next step to separate them.

The most informative features are dSOC/dt and current statistics (which separate the regime and the fault severity), followed by the **slopes of the per-cell temperature deviations** (which locate the string).

<p align="center">
  <img src="reports/figures/feature_importance_gain.png" width="60%" alt="Feature importance by gain">
</p>

### A note on evaluation (thesis vs this repository)

The thesis report gives **96 % accuracy**. That number came from a random train/test split **by window**. Windows overlap (30 s windows every 5 s), so nearly identical windows from the same simulation ended up on both sides of the split, and the score was optimistic.

For this repository the split is done **by simulation**, which is the honest estimate of how the model performs on a new battery run:

- 0.90 per window;
- 87.9 % exact fault location per run.

Hyperparameter tuning was already grouped by simulation, so it was not affected.

## Repository structure

```
├── config.yaml              # Paths, labelling thresholds, default hyperparameters
├── optimize.py              # Optuna search (CV grouped by simulation)
├── train.py                 # Final training + evaluation on unseen simulations
├── evaluate.py              # Per-run evaluation (final class of each test simulation)
├── inference.py             # Predict a new run (raw Simulink CSV or pre-processed)
├── core/
│   ├── preprocessing.py     # Labelling, filtering, derived features, raw-data conversion
│   ├── features.py          # Sliding windows + window statistics
│   ├── model.py             # XGBoost wrapper (GPU→CPU fallback), metrics, plots
│   └── utils.py             # Config, paths, device detection, model I/O
├── models/                  # Trained model, tuned hyperparameters, metrics
├── reports/figures/         # Confusion matrix, feature importance, inference examples
├── simulink/                # MATLAB/Simulink battery model used to generate the dataset
└── data/
    ├── examples/            # Small runs to try inference
    └── (dataset .parquet)   # Download from Releases (see below)
```

## Quick start

```bash
git clone https://github.com/miguelperezolcina/battery-fault-detection-xgboost.git
cd battery-fault-detection-xgboost
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Run inference with the trained model.** This works out of the box; the dataset is not needed:

```bash
python inference.py data/examples/test_case_11_discharge.csv   # unseen run, true class 11
python inference.py data/examples/test_case_23_charge.csv      # unseen run, true class 23
python inference.py data/examples/raw_simulink_export.csv      # raw Simulink format
```

Results (a timeline plot and per-second predictions) are written to `results/`.

**Reproduce training and evaluation:**

1. Download `Dataset_con_I_soc-real.parquet` (132 MB) from the [latest release](https://github.com/miguelperezolcina/battery-fault-detection-xgboost/releases/latest) into `data/`.
2. Run:

```bash
python optimize.py --n-trials 30                           # optional, slow
python train.py --params models/optimized_params.yaml       # a few minutes on CPU
python evaluate.py
```

## Limitations

- **Simulated data only.** Ambient temperature is fixed (298 K) and there is no cell ageing, sensor noise or drift. Tree models do not extrapolate outside the ranges they were trained on.
- **Rule-based labels.** The fault-onset labels come from physical thresholds, so any error in onset detection becomes label noise.
- **Symmetric faults** are hard to separate from temperature alone (see Results).
- **Simulation artefacts.** The dataset is published as generated. One simulation (Test Case 30) shows a numerical artefact, with non-physical temperatures.

## Tech stack

Python · pandas · NumPy · XGBoost · scikit-learn · Optuna · Matplotlib / seaborn · MATLAB / Simulink (data generation)

## Credits

- **Author:** Miguel Pérez Olcina · [GitHub](https://github.com/miguelperezolcina)
- **Supervisor:** Daniel Serrano Jiménez (Departamento de Energía y Combustibles, UPM), who also built the base Simulink battery model that was extended here with fault injection (included in [`simulink/`](simulink/) with his permission).

Code released under the [MIT License](LICENSE).
