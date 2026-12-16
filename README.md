![QU-bounds logo](https://raw.githubusercontent.com/ideaconsult/qubounds/main/logo.svg)

# QU-bounds: Conformal Prediction for QSAR Models

QU-bounds is a Python library and set of pipelines for quantifying uncertainty in QSAR predictions using adaptive conformal prediction (CP).

## Related Publication

Jeliazkova, N.; Kochev, N.; Iliev, L.; Jeliazkov, V. **Beyond Heuristics: A Model-Agnostic Framework for Uncertainty Quantification in QSAR via Adaptive Conformal Prediction**. [*ACS Chemical Research in Toxicology*](https://pubs.acs.org/doi/10.1021/acs.chemrestox.6c00065). Accepted June 2026 [doi:10.1021/acs.chemrestox.6c00065](https://doi.org/10.1021/acs.chemrestox.6c00065).

---

## Overview

QU-bounds adds a **calibration layer** to an existing QSAR model. It uses precomputed predictions and experimental measurements to produce prediction intervals for regression or sets of possible labels for classification.

Key properties:

- **No retraining of the QSAR model.** Adaptive regression fits a separate model to estimate the size of prediction errors from molecular structure.
- **Marginal coverage.** When calibration and new examples are exchangeable, split conformal prediction covers the true outcome of a new example with probability at least 1−α. Observed coverage on a finite test set can vary.
- **Model-agnostic.** Works with regression and classification QSAR models from any platform (VEGA, OPERA, OCHEM, etc.) or trained internally.
- **Applicability domain (AD) analysis.** Compare interval widths and singleton rates with existing AD indices to see how uncertainty varies across chemical space.
- **Hard-label classifiers supported.** A novel ordinal distance strategy generates pseudo-probabilities compatible with standard conformal methods, extending the approach to classifiers that produce only hard labels.
- **Large-scale ready.** Validated on over 100 VEGA QSAR models spanning physicochemical, toxicity, and environmental endpoints, and demonstrated on the EPA CompTox chemical inventory.

---

## Installation

Install the Python library with Python 3.12 or later.

```bash
python -m pip install qubounds
```

The [changelog](https://github.com/ideaconsult/qubounds/blob/main/CHANGELOG.md) summarizes changes by version.
The [tutorial pipeline](https://github.com/ideaconsult/qubounds#tutorial-pipeline) uses scripts and datasets from a source checkout.

## Quick start with the Python API

This example adds prediction intervals to three precomputed QSAR predictions.
It uses synthetic values and runs without a repository checkout or data downloads.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from qubounds.mapie_regression import predict_conformal, train_conformal_regression

# Simulate predictions (Pred) and experimental measurements (Exp).
rng = np.random.default_rng(42)
smiles = ["C" * n + end for n in range(1, 7) for end in ("O", "N", "Cl", "F", "Br")]
df = pd.DataFrame({"Smiles": rng.permutation(smiles), "Pred": rng.normal(size=len(smiles))})
df["Exp"] = df["Pred"] + rng.normal(0, 0.2, len(df))
df["residuals"] = (df["Exp"] - df["Pred"]).abs()

# Fit the error model, calibrate intervals and predict on separate compounds.
train = df.iloc[:12]
calibration = df.iloc[12:27]
new = df.iloc[27:][["Smiles", "Pred"]]

with TemporaryDirectory() as folder:
    model = Path(folder) / "model.pkl"
    train_conformal_regression(
        train, "Exp", calibration, sheet_name="Example",
        alpha=0.1, output_model_path=model,
    )
    results, _, _ = predict_conformal(new, pred_column="Pred", model_path=model)

print(results[["Smiles", "Pred_pred", "Pred_lower", "Pred_upper"]].round(3))
```

With `alpha=0.1`, the target marginal coverage is 90%. The interval around each
prediction adapts to the estimated error for that compound.

| Smiles | Pred_pred | Pred_lower | Pred_upper |
|---|---:|---:|---:|
| CN | 0.117 | −0.347 | 0.580 |
| CCCF | 0.219 | −0.274 | 0.711 |
| CCF | 0.871 | 0.424 | 1.319 |

For your own data, supply `Smiles`, `Pred`, `Exp` and absolute `residuals` for
training and calibration. Keep calibration compounds out of both the QSAR
model fit and the error model fit. New compounds need only `Smiles` and `Pred`.

### Python API reference

Import the regression functions from `qubounds.mapie_regression`, the probability
functions from `qubounds.mapie_class_proba` and the hard-label functions from
`qubounds.mapie_class_lac`.

| Task | Function | Purpose |
|---|---|---|
| Regression | [`train_conformal_regression`](https://github.com/ideaconsult/qubounds/blob/main/src/qubounds/mapie_regression.py#L51) | Fit the error model and calibrate intervals |
| Regression | [`predict_conformal`](https://github.com/ideaconsult/qubounds/blob/main/src/qubounds/mapie_regression.py#L179) | Compute bounds for new predictions |
| Class probabilities | [`train_conformal_classifier_proba`](https://github.com/ideaconsult/qubounds/blob/main/src/qubounds/mapie_class_proba.py#L56) | Calibrate using per-class probabilities |
| Class probabilities | [`predict_conformal_classifier_proba`](https://github.com/ideaconsult/qubounds/blob/main/src/qubounds/mapie_class_proba.py#L191) | Generate prediction sets from probabilities |
| Hard labels | [`train_conformal_classifier_hard`](https://github.com/ideaconsult/qubounds/blob/main/src/qubounds/mapie_class_lac.py#L201) | Learn ordinal label errors and calibrate prediction sets |
| Hard labels | [`predict_conformal_classifier_hard_chunked`](https://github.com/ideaconsult/qubounds/blob/main/src/qubounds/mapie_class_lac.py#L470) | Generate prediction sets in batches from hard labels |

---

## Repository structure

See the [contributing guide](https://github.com/ideaconsult/qubounds/blob/main/CONTRIBUTING.md) for local development and testing.

```
qubounds/
├── src/qubounds/               # Core library
│   ├── mapie_regression.py     # Conformal regression: ExternalPredictor, train/predict functions
│   ├── mapie_class_lac.py      # Conformal classification: NCMProbabilisticClassifier, Least Ambiguous Set-valued Classifier (LAC) wrapper
│   ├── mapie_class_proba.py    # Classification variant using native predict_proba()
│   ├── mapie_diagnostic.py     # Sigma model factory, exchangeability tests, diagnostics
│   ├── descriptors/            # ECFP4 fingerprint computation with SQLite cache
│   └── vega/                   # VEGA-specific data loaders and utilities
│
├── tasks/                      # Ploomber pipeline tasks (notebooks-as-scripts)
│   ├── tutorial/               # Self-contained tutorial tasks
│   │   ├── load_dataset.py             # Download/load and split a dataset
│   │   ├── mapie_native.py             # Regression CP: internal + external model
│   │   ├── mapie_classification.py     # Classification CP: Approach with A. class probabilities + B. hard classifier
│   │   ├── mapie_class_external.py     # Classification with external hard-label predictions
│   │   ├── compare_variants.py         # Compare adaptive vs plain CP variants
│   │   └── ad_comparison.py            # Correlate CP width / set size with AD indices
│   │
│   ├── mapie.py                        # VEGA regression: train conformal models
│   ├── mapiec.py                       # VEGA classification: train conformal models
│   ├── mapie_apply.py                  # Apply trained CP models to new compound sets
│   ├── mapie_apply_plot.py             # Visualise application results
│   ├── mapie_plot.py                   # Regression summary plots (Spearman vs AD)
│   ├── mapie_plot_class.py             # Classification summary plots
│   ├── mapie_regression_analysis.py    # Aggregate regression analysis
│   ├── mapie_class_analysis.py         # Aggregate classification analysis
│   ├── conformal_regression_summary.py # Cross-model regression summary table
│   ├── conformal_classification_summary.py
│   ├── make_archive.py
│   └── vega/                           # VEGA-specific preparation tasks
│
├── resources/                  # Bundled example datasets
│   ├── BCF_MEYLAN.xlsx         # Bioconcentration factor (VEGA train/test split + ADI)
│   ├── HENRY_OPERA.xlsx        # Henry's law constant
│   ├── ZEBRAFISH_CORAL.xlsx    # Zebrafish developmental toxicity
│   ├── toxicity_against_t_pyriformis.csv   # T. pyriformis IGC50 (OCHEM)
│   ├── ames_levenberg.csv      # Ames mutagenicity (OCHEM)
│   └── vega_models_withclasses.xlsx        # VEGA model registry with endpoint metadata
│
├── pipeline.tutorial.yaml      # Tutorial pipeline definition (Ploomber)
├── pipeline.mapie.yaml         # Full conformal prediction pipeline definition
├── pipeline.preparevega.yaml   # VEGA data preparation pipeline
├── pipeline.preparecomptox.yaml# CompTox data preparation pipeline
├── pipeline.archive.yaml       # Archive/export pipeline
├── env.tutorial.yaml           # Dataset and parameter configuration for pipeline.tutorial.yaml
├── env.yaml                    # Full pipeline configuration (model lists, paths)
└── pyproject.toml
```

---

## Conformal prediction: key concepts

### Regression

| Concept | Definition |
|---|---|
| **Nonconformity score** | `s(x,y) = \|y − ŷ\| / σ̂(x)` (adaptive) or `\|y − ŷ\|` (plain) |
| **σ̂(x)** | Sigma model: predicts local residual magnitude from ECFP4 fingerprints |
| **q̂** | Calibration quantile at level `⌈(n+1)(1−α)⌉/n` |
| **Prediction interval** | `ŷ ± q̂·σ̂(x)` (adaptive) or `ŷ ± q̂` (plain) |
| **Coverage guarantee** | Marginal coverage ≥ 1−α; holds under exchangeability |
| **Efficiency metric** | Mean interval width; narrowed by a better sigma model |

The adaptive variant achieves molecule-specific interval widths: wider for structurally novel compounds, narrower for well-represented chemical space.

![FATHEAD_EPA](https://raw.githubusercontent.com/ideaconsult/qubounds/main/regression_demo.png "VEGA QSAR model for Fathead Minnow LC50 96h (from EPA T.E.S.T software) FATHEAD_EPA")

### Classification

Two approaches are implemented and compared in the tutorial:

**Approach A — LAC with model probabilities.** Requires `predict_proba()` output. Conformity score: `s = 1 − p̂(y_true | x)`. Gold standard when calibrated probabilities are available.

**Approach B — NCM pseudo-probabilities (hard labels).** For classifiers that produce only a hard label (the standard case for VEGA models). An auxiliary NCM classifier learns `P(|y − ŷ| = d | x)` for ordinal distances `d = 0, 1, …`. These are converted to class pseudo-probabilities:

```
P_pseudo(class=j | x, ŷ) = P(distance = |j − ŷ| | x)
```

[Least Ambiguous Set-valued Classifier (LAC)](https://mapie.readthedocs.io/en/stable/examples_classification/2-advanced-analysis/plot_comp_methods_on_2d_dataset.html) is then applied to the pseudo-probabilities. Under exchangeability, the marginal coverage guarantee holds even with a poor NCM. NCM quality affects efficiency (singleton rate and mean set size).

| Concept | Definition |
|---|---|
| **Prediction set** | `C(x) = {y : p̂(y\|x) ≥ 1 − q̂}` |
| **Coverage guarantee** | Marginal coverage ≥ 1−α under exchangeability |
| **Efficiency metric** | Mean set size; singleton rate (fraction of size=1 sets) |

![FISH_IRFMN](https://raw.githubusercontent.com/ideaconsult/qubounds/main/classification_demo.png "VEGA QSAR classification model for fish acute (LC50) toxicity FISH_IRFMN")

### Toxicity Classes

| Class | Description |
|---|---|
| 1 | Toxic-1 (< 1 mg/L) |
| 2 | Toxic-2 (1–10 mg/L) |
| 3 | Toxic-3 (10–100 mg/L) |
| 4 | Non-Toxic (> 100 mg/L) |


---

## Nonconformity measures (NCM codes)

The sigma/NCM model is specified by a code string in the pipeline configuration:

| Code | Model | Task |
|---|---|---|
| `rlgbmecfp` | LightGBM regressor on ECFP4 | Regression sigma |
| `rfecfp` | Random Forest regressor on ECFP4 | Regression sigma |
| `knn2ecfp` | k-NN regressor on ECFP4 | Regression sigma |
| `crfecfp` | Random Forest classifier (ordinal distances) | Classification NCM |
| `cgbecfp` | Gradient Boosting classifier (ordinal distances) | Classification NCM |
| `cknn2jecfp` | k-NN classifier with Jaccard (ordinal distances) | Classification NCM |
| `gbecfp` | Gradient Boosting regressor on ECFP4 | Classification NCM (regression mode) |

---

> **New to conformal prediction?**
>
> **General introduction**
>
> - Angelopoulos AN, Bates S (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. https://arxiv.org/abs/2107.07511
> - Fontana M, Zeni G, Vantini S (2020). *Conformal Prediction: a Unified Review of Theory and New Challenges*. https://arxiv.org/abs/2005.07972
>
> **QSAR and cheminformatics**
>
> - Astigarraga M, Sánchez-Ruiz A, Colmenarejo G (2025). *Conformal Prediction-based Machine Learning in Cheminformatics: Current Applications and New Challenges* [10.1016/j.ailsci.2025.100127](https://doi.org/10.1016/j.ailsci.2025.100127)
> - Norinder U, Carlsson L, Boyer S (2014). *Introducing Conformal Prediction in Predictive Modeling: A Transparent and Flexible Alternative to Applicability Domain Determination* [10.1021/ci5001168](https://doi.org/10.1021/ci5001168).

---

## Tutorial pipeline

The tutorial runs the full conformal prediction workflow on public and bundled
datasets. Clone the repository for the pipeline definitions, tasks and data,
then install the tutorial dependencies with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ideaconsult/qubounds.git
cd qubounds
uv sync --locked --extra tutorial
```

### Run

```bash
uv run --locked --extra tutorial ploomber build --entry-point pipeline.tutorial.yaml --env-file env.tutorial.yaml
```

Output notebooks and Excel files are written to `products/tutorial/`.

### Tutorial datasets (`env.tutorial.yaml`)

| Key | Dataset | Task | Source |
|---|---|---|---|
| `esol` | ESOL aqueous solubility | Regression | DeepChem / Delaney |
| `lipo` | Lipophilicity | Regression | DeepChem |
| `tpyriformis` | *T. pyriformis* IGC50 | Regression + AD comparison | OCHEM (bundled) |
| `bcfmeylan` | BCF (Meylan) | Regression + AD comparison | VEGA (bundled) |
| `zebrafish_coral` | Zebrafish AC50 | Regression + AD comparison | VEGA (bundled) |
| `henry_opera` | Henry's law constant | Regression + AD comparison | VEGA (bundled) |
| `bbbp` | Blood-brain barrier permeability | Classification | DeepChem |
| `clintox` | Clinical toxicity (FDA approval) | Classification | DeepChem |
| `ames_ochem` | Ames mutagenicity | Classification + AD comparison | OCHEM (bundled) |

### Tutorial task descriptions

**Regression datasets** pass through four tasks:

1. **`tutorial_load_regr_<dataset>`** — reads or downloads the dataset, applies train/test splitting (using a `split_col` if provided, otherwise random 80/20), writes `Training` and `Test` sheets to Excel and a JSON metadata file.

2. **`tutorial_native_<dataset>_<ncm>`** — fits an internal LightGBM base model + sigma model and runs split conformal regression (both adaptive and plain variants). Produces:
   - sigma model diagnostics (R², scatter vs true residuals)
   - calibration nonconformity score histograms and q̂ annotation
   - prediction interval plots on sorted test set
   - exchangeability KS test (calibration vs test NCM scores; p-value uniformity)
   - coverage guarantee sweep across α levels
   - NCM quality comparison (simulated poor/medium/good sigma models)
   - AD correlation analysis (Spearman ρ, boxplots, stratified quintile tables) when `ad_cols` is configured

3. **`tutorial_external_<dataset>_<ncm>`** — identical workflow but reads predictions from file, simulating an external QSAR tool (VEGA, OCHEM, OPERA). AD comparison is embedded here because AD indices come from the same prediction file.

4. **`tutorial_compare_<dataset>_<ncm>`** — side-by-side comparison of native vs external variants: coverage, mean width, width distribution, per-molecule width reduction.

**Classification datasets** pass through analogous tasks:

1. **`tutorial_load_class_<dataset>`** — as above, with class-balance reporting.

2. **`tutorial_classify_<dataset>_<ncm>`** — fits LightGBM + Platt calibration (Approach A) and NCM ordinal classifier (Approach B). Produces:
   - LAC score distributions per class
   - pseudo-probability vs real probability comparison for example molecules
   - prediction set visualisations (12 example molecules)
   - head-to-head A vs B: coverage, mean set size, singleton rate
   - NCM quality comparison
   - exchangeability KS test
   - coverage guarantee sweep across α levels
   - per-class coverage table
   - AD correlation analysis (set size and singleton rate vs AD indices) when configured

3. **`tutorial_classify_external_<dataset>_<ncm>`** — external hard-label variant (Approach B only).

### Adding your own dataset

Edit `env.tutorial.yaml`. Minimum required fields:

```yaml
tutorial_regr_datasets:
  mymodel:
    path: "path/to/predictions.xlsx"
    target_col: "Exp value"
    smiles_col: "Smiles"
```

To add external predictions and AD comparison:

```yaml
    pred_col: "Predicted value"        # column with external model predictions
    split_col: "Status"                # column distinguishing train/test rows
    split_train_value: "TRAINING"
    split_test_value: ["TEST"]
    ad_cols: ["ADI", "Accuracy index"] # AD metric columns in the same file
    ad_col_directions: ["similarity", "similarity"]  # or "distance"
    n_quantile_bins: 5
    software: "VEGA"
```

`ad_col_directions: similarity` means higher AD value = more reliable (e.g. ADI); `distance` is the reverse (e.g. leverage).

---

## Full Conformal prediction with external QSAR models pipeline

The full pipeline (`pipeline.mapie.yaml` + `env.yaml`) trains conformal models for all VEGA endpoints and applies them to an external compound inventory (e.g. EPA CompTox).
- The pipeline reads VEGA prediction form files ; does not run VEGA itself. 
- Therefore it is applicable to arbitrary QSAR models, provided the input files are in the required format.
- Look at pipeline.prepare*.yaml for examples of conversion

### Prepare VEGA input files (optional)

- The data files can be downloaded from Zenodo  https://doi.org/10.5281/zenodo.18444068.
- The pipeline is here for completeness.

Copy `env.preparevega.example.yaml` to `env.preparevega.yaml` and configure:

```yaml
VEGA_TRAINING_SETS: "path/to/vega/datasets"     # VEGA-exported training set files
VEGA_RESULT_FILES:  "path/to/vega/results"      # VEGA prediction output files
VEGA_QUBOUNDS_INPUT: "products/qubounds_input"  # staging area for pipeline input
```

Then:

```bash
ploomber build --entry-point pipeline.preparevega.yaml --env-file env.preparevega.yaml
```

### Configure and run full pipeline

In `env.yaml`, set the compound inventory paths under `config`:

```yaml
config:
  comptox:
    VEGA_REPORTS_INPUT: "path/to/vega/epacomptox"
    SMILES_INPUT: "path/to/epacomptox.txt"
    alpha: 0.1
    id: "DTXSID"
```

Then:

```bash
ploomber build --entry-point pipeline.mapie.yaml --env-file env.yaml
```

### VEGA models covered

`env.yaml` lists 52 regression and 53 classification VEGA endpoints, including:

- **Regression:** BCF (multiple models), LogP, melting point, water solubility, aquatic toxicity (algae, Daphnia, fish), carcinogenicity potency, Henry's law, KOC, KOA, LD50, LOAEL, NOAEL, vapour pressure, persistence (air/soil/water/sediment), zebrafish AC50.
- **Classification:** aromatase, Ames mutagenicity, carcinogenicity, developmental toxicity, eye/skin irritation and sensitisation, estrogen/androgen/glucocorticoid/thyroid receptor activity, hepatotoxicity (NRF2, PPAR-α/γ, PXR), micronucleus (in vitro/in vivo), P-glycoprotein, persistence (sediment/soil/water), TPO.

---

## Exchangeability and coverage diagnostics

The coverage guarantee assumes **exchangeability**. Reordering the calibration
and test examples (compounds together with their outcomes) should leave their
joint distribution unchanged. A shift in chemical space can violate this
assumption and reduce coverage. The pipeline provides several diagnostics.

- Changes in interval widths or singleton rates for out-of-domain compounds
- Kolmogorov-Smirnov tests comparing calibration and test nonconformity score distributions
- Conformal p-value uniformity tests

These diagnostics can flag differences between datasets. Passing them does
not establish exchangeability.

![FATHEAD_EPA_exchtest](https://raw.githubusercontent.com/ideaconsult/qubounds/main/regression_exchangeability.png "Exchangeability tests for VEGA QSAR model for Fathead Minnow LC50 96h (from EPA T.E.S.T software) FATHEAD_EPA")

![FISH_IRFMN_exchtest](https://raw.githubusercontent.com/ideaconsult/qubounds/main/classification_exchangeability.png "Exchangeability tests for VEGA QSAR classification model for fish acute (LC50) toxicity FISH_IRFMN")

![FISH_IRFMN_exchtestc](https://raw.githubusercontent.com/ideaconsult/qubounds/main/classification_exchangeability_classwise.png "Classwise Exchangeability tests for VEGA QSAR classification model for fish acute (LC50) toxicity FISH_IRFMN")

---

## Pipeline outputs

All tasks write to `products/`:

| Path | Contents |
|---|---|
| `products/tutorial/<task>/` | Per-dataset notebooks (`.ipynb`), Excel with predictions and metrics, PNG diagnostic plots |
| `products/qubounds_output/mapie/vega/regression/<ncm>/<model>/` | Trained conformal models (`.pkl`); per-model predictions and metrics (`.xlsx`) |
| `products/qubounds_output/mapie/vega/regression/summary.xlsx` | Cross-model summary: coverage, mean width, Spearman ρ vs AD indices |
| `products/qubounds_output/mapie/vega/class_lac/<ncm>/<model>/` | Classification conformal models and per-model results |
| `products/qubounds_output/mapie/vega/class_lac/summary.xlsx` | Cross-model classification summary |
| `products/comptox/<input_key>/regression/` | CP results applied to compound inventory (regression) |
| `products/comptox/<input_key>/class_lac/` | CP results applied to compound inventory (classification) |

Each per-prediction Excel file includes: SMILES, true value (if available), model prediction, lower/upper interval bounds (regression) or per-class pseudo-probabilities and prediction sets (classification), interval width or set size, and coverage indicators.

---

## Acknowledgement

🇪🇺 This project has received funding from the European Union's Horizon Europe research and innovation program under grant agreements [101092164](https://cordis.europa.eu/project/id/101092164) and [101130073](https://cordis.europa.eu/project/id/101130073).
