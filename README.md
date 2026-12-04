# ICU Readmission Risk Predictor with Counterfactual Explanations

Research prototype for predicting **30-day ICU readmission** using MIMIC-III data, with **SHAP** (feature attribution) and **DiCE** (actionable counterfactual) explanations.

> **Disclaimer:** This is a research prototype using the de-identified eICU Collaborative Research Database Demo. It is not a validated clinical tool and must not be used for real patient care decisions.

## eICU model

Run the full patient-level pipeline from the project root:

```bash
python train_eval.py
```

`python train_eval.py --sensitivity` repeats the comparison after also dropping hospital deaths and hospice discharges. That run does not choose the deployed model, and hospital outcome is never a feature.

**Cohort.** One row per ICU stay (`patientunitstayid`). Index stays are adults discharged alive from the ICU (`unitdischargestatus == "Alive"`). ICU deaths are excluded.

**Label.** 1 when the same `patienthealthsystemstayid` has another ICU stay with a higher `unitvisitnumber` whose admission is at or after this stay's discharge. A stay is never its own positive. A gap of zero minutes is kept: in this demo the next unit often starts at the discharge timestamp. The label is not limited to 30 days.

**Features.** Only information available at ICU discharge. Last value and change over the final 24 hours for heart rate, respiratory rate, SpO2, systolic and mean blood pressure, and temperature. The same summary for creatinine, BUN, WBC, hemoglobin, platelets, sodium, potassium, lactate, bicarbonate, and bilirubin, plus a missingness indicator for each of those vitals and labs. Also ICU length of stay, unit type, admission source, ICU discharge location, admission diagnosis group (rare levels become `other` inside each training fold), age (`> 89` stored as 90), sex, APACHE IVa predicted scores and first-day APS variables, and ventilator or vasopressor use in the final 24 hours. Hospital discharge status, hospital length of stay, and hospital discharge location are not used.

**Split.** `StratifiedGroupKFold` on `uniquepid`, 5 folds repeated 5 times (25 evaluations, seeds 42 through 46). Imputation, scaling, one-hot encoding, and rare-category collapse are fit on the training fold only. Logistic `C` and the XGBoost grid are chosen by 3-fold inner grouped CV. XGBoost tree count uses early stopping on an inner patient split of the training fold. `scale_pos_weight` is not used. Probabilities are Platt-scaled from training-fold out-of-fold scores. The reported model is the one with the highest mean AUROC; Brier breaks a tie. It is then refit on all stays.

**Results.** `results/metrics.json` is the only source for the numbers on the website. The same folder holds the AUROC boxplot, the calibration plot, and out-of-fold scores from the first repeat.

## Project structure

```
icu-readmission-iml/
├── config.yaml              # Paths, feature lists, hyperparameters
├── data/
│   ├── raw/                 # Place MIMIC-III CSV files here
│   └── processed/           # Cohort, features, train/test splits
├── notebooks/
│   └── 01_eda_and_pipeline.ipynb
├── src/
│   ├── data_loading.py      # Load MIMIC-III tables
│   ├── cohort.py            # Build cohort & readmission label
│   ├── features.py          # Vitals, labs, demographics
│   ├── train_models.py      # XGBoost + EBM training
│   ├── evaluate.py          # AUROC, AUPRC, Brier, calibration
│   ├── explain_shap.py      # SHAP TreeExplainer plots
│   ├── explain_dice.py      # DiCE counterfactuals
│   └── utils.py
├── app/
│   └── streamlit_app.py     # Interactive web demo
├── outputs/
│   ├── models/              # Saved joblib models
│   ├── figures/             # SHAP & calibration PNGs
│   └── model_comparison.csv
└── requirements.txt
```

## Setup

### 1. Create a virtual environment

```bash
cd icu-readmission-iml
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download MIMIC-III Clinical Database Demo

The demo is **open access** (no credentialing required):

1. Visit [MIMIC-III Clinical Database Demo v1.4](https://physionet.org/content/mimiciii-demo/1.4/)
2. Download and extract the CSV files
3. Copy these files into `data/raw/`:
   - `ADMISSIONS.csv`
   - `ICUSTAYS.csv`
   - `CHARTEVENTS.csv`
   - `LABEVENTS.csv`
   - `PATIENTS.csv`

**Using the full MIMIC-III dataset:** Complete PhysioNet credentialing, download the full release, and update `paths.data_dir` in `config.yaml` to point at the full CSV folder. No code changes are required.

## Reproduce the full pipeline

Run each step from the project root (`icu-readmission-iml/`):

```bash
# 1. Verify raw data loads
python src/data_loading.py

# 2. Build cohort (adult, first ICU stay, 30-day readmission label)
python src/cohort.py

# 3. Engineer features (vitals, labs, demographics)
python src/features.py

# 4. Train XGBoost + EBM (class imbalance via class_weight by default)
python src/train_models.py

# 5. Evaluate models (AUROC, AUPRC, Brier, calibration curve)
python src/evaluate.py

# 6. SHAP explanations (summary + dependence plots)
python src/explain_shap.py

# 7. DiCE counterfactuals (actionable vitals/labs only)
python src/explain_dice.py

# 8. Launch Streamlit app
streamlit run app/streamlit_app.py
```

### Expected outputs

| Step | Output |
|------|--------|
| `cohort.py` | `data/processed/cohort.parquet` |
| `features.py` | `data/processed/features.parquet` |
| `train_models.py` | `outputs/models/*.joblib`, `data/processed/train.parquet`, `test.parquet` |
| `evaluate.py` | `outputs/model_comparison.csv`, `outputs/figures/calibration_curve.png` |
| `explain_shap.py` | `outputs/figures/shap_summary.png`, `shap_dependence_*.png` |
| `explain_dice.py` | `outputs/counterfactuals.csv` + console plain-English sentences |

## Configuration

All paths, feature lists, MIMIC item IDs, and hyperparameters live in `config.yaml`. Scripts do not hardcode file paths.

Key settings:

- `project.readmission_window_days`: 30-day readmission window
- `training.imbalance_strategy`: `class_weight` (default) or `smote`
- `features.actionable`: vitals/labs allowed in DiCE counterfactuals
- `features.immutable`: age, gender — **excluded** from counterfactual search

## Models

| Model | Role | Library |
|-------|------|---------|
| XGBoost (or LightGBM) | Primary black-box predictor | `xgboost` / `lightgbm` |
| Explainable Boosting Machine (EBM) | Inherently interpretable baseline | `interpret.glassbox` |

**Class imbalance:** The default strategy is `class_weight='balanced'` because it avoids synthetic-sample leakage from SMOTE and integrates natively with tree APIs. Set `training.imbalance_strategy: smote` in `config.yaml` to experiment with SMOTE oversampling on the training fold only.

## Explainability

### SHAP
`explain_shap.py` uses `shap.TreeExplainer` on the XGBoost model to produce:
- Global summary plot (`outputs/figures/shap_summary.png`)
- Dependence plots for the top 2 features

### DiCE
`explain_dice.py` uses `dice-ml` to find counterfactuals that flip high-risk predictions to low-risk.

**Actionable features only:** Counterfactuals vary vitals and labs (HR, SpO2, BP, RR, temperature, lactate, creatinine, WBC, glucose). **Age and gender are explicitly excluded** — they are immutable and not clinically actionable.

For each of ≥5 high-risk patients, the script reports:
- **Sparsity:** number of features changed
- **Proximity:** normalized distance from the original profile
- **Validity:** whether the prediction class flipped

Results are saved to `outputs/counterfactuals.csv` with plain-English translations printed to the console.

## Streamlit app

The web app lets you:
1. Select a **real sample patient** from the processed test set, or
2. **Manually enter** vitals and labs

On submit it shows:
- Predicted readmission risk (%) with a color-coded badge
- SHAP bar plot for that prediction
- A DiCE counterfactual sentence describing clinically actionable changes

## Notebook

`notebooks/01_eda_and_pipeline.ipynb` walks through exploratory data analysis and the end-to-end pipeline interactively.

## License & data citation

When using MIMIC-III, cite:

> Johnson, A. E. W., Pollard, T. J., Shen, L., et al. (2016). MIMIC-III, a freely accessible critical care database. *Scientific Data*, 3, 160035.

## Troubleshooting

- **`FileNotFoundError` for CSV files:** Ensure all five MIMIC tables are in `data/raw/` (or update `config.yaml`).
- **Empty chart/lab features:** Check `mimic_itemids` in `config.yaml` match your MIMIC release.
- **DiCE failures on small test sets:** The demo subset may yield few high-risk patients; reduce `explainability.dice.num_samples` if needed.
