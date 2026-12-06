# Credit Risk PD Modelling

End-to-end probability-of-default (PD) model on a panel of ~270k client-year credit positions from three banks: exploratory analysis, leakage-safe preprocessing, gradient-boosted model, probability calibration and explainability.

The full analysis is in [`credit_risk_pd.ipynb`](credit_risk_pd.ipynb). All outputs in the notebook come from the original dataset, which is proprietary and not included in this repository (see [Data](#data)).

## Results

Held-out validation set of unseen clients (~44.7k rows, 5.9% default rate):

| Model | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.865 | 0.345 | – | – |
| XGBoost (default parameters) | 0.914 | 0.512 | – | – |
| XGBoost, tuned | 0.916 | 0.521 | 0.110 | 0.197 |
| XGBoost + isotonic calibration | **0.917** | **0.522** | **0.038** | **0.001** |

Calibration leaves ranking untouched and brings expected calibration error from 0.20 to 0.001, so predicted probabilities can be used directly as PDs (pricing, expected loss, cut-off setting).

<p align="center">
  <img src="docs/figures/xgb_roc_pr.png" width="80%" alt="ROC and precision-recall curves of the tuned XGBoost model"><br>
  <img src="docs/figures/calibration_curve.png" width="45%" alt="Reliability curve before and after calibration">
  <img src="docs/figures/shap_importance.png" width="40%" alt="Mean absolute SHAP value per feature">
</p>

## Approach

**Data and EDA**
- Client-year panel: the same client appears in several years, so every split is done by client to avoid leaking a client's history between train and validation.
- Heavy and informative missingness (most features are 55–90% missing); missingness is kept as signal through indicator features instead of being imputed away.
- ~17% of rows have a credit decision dated after the observation year; these are logically inconsistent and removed before modelling.
- Strong institutional heterogeneity: one bank has a default rate ten times lower than the other two.

**Preprocessing**
- Client-grouped, bank-stratified 80/20 split, with checks that default rates and bank mix match across splits.
- Train-only fitted transforms: Yeo–Johnson for heavy-tailed balance-sheet variables (which can be negative), log for exposure, one-hot for categoricals, missing-value indicators.
- Engineered `time_since_delibera` (age of the credit decision).

**Modelling**
- Metrics: PR-AUC alongside ROC-AUC, since ROC-AUC looks optimistic at a ~5% default rate.
- Class imbalance handled with cost-sensitive learning (`scale_pos_weight`) rather than SMOTE, which would blur the client-level panel structure and distort class priors needed for calibration.
- Logistic regression baseline, then XGBoost tuned with a randomized search (20 candidates, 3-fold CV on the training clients).

**Calibration**
- Isotonic and sigmoid calibration fitted with group-aware cross-validation on the training set only; compared on Brier score, ECE and reliability curves.

**Explainability**
- SHAP (global importance, summary plot, local waterfall explanations for high, medium and low risk clients) cross-checked with permutation importance.
- Main drivers: current-account behaviour, the originating bank, the age of the credit decision, and missingness patterns in the risk scores.

## What I would add next

- **Behavioural data**: monthly account flows, overdraft usage and payment delays, which move earlier than yearly scores.
- **Firmographics**: sector and company age, to give segment-specific baselines.
- **Macro context**: regional unemployment, GDP growth and sector inflation, to separate a weak borrower from a weak economy.
- **Credit bureau data**: exposure and delinquencies at other lenders.
- **Out-of-time validation** on the most recent year, in addition to the out-of-client split.
- **Group-aware tuning**: the hyperparameter search currently uses plain k-fold for speed; switching it to `StratifiedGroupKFold` by client would make the CV scores fully leakage-free (the reported validation numbers already are).

## Data

The dataset is proprietary and is not part of this repository; the notebook is published with its outputs so the full analysis can be read without it. It is a panel of client-year credit positions with anonymised columns: `score_1`–`score_10` are risk indicators, `bil_1`/`bil_2` balance-sheet items, `flag_*` negative events, plus bank, region, credit type, granted amount, decision year and the yearly deterioration target.

## How to run

With a dataset in the same format at `data/credit_positions.parquet`:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab credit_risk_pd.ipynb   # Restart kernel and run all
```

Runs in roughly 10 minutes on a laptop. Trained models are written to `models/` (ignored by git).

## Repository structure

```
credit_risk_pd.ipynb   full pipeline: EDA → preprocessing → modelling → calibration → explainability
docs/figures/          figures used in this README
requirements.txt
```
