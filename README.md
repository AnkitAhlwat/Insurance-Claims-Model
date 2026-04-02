# Insurance Claim Amount Prediction

Predicts automobile insurance claim amounts from anonymized policyholder features. The task is a classic **zero-inflated regression** problem — the majority of policyholders file no claim at all, so a two-stage approach is used: first classify whether a claim occurs, then regress the amount for predicted non-zero rows.

## Dataset

| File | Rows | Description |
|------|------|-------------|
| `data/trainingset.csv` | 70,000 | Features (`feature1`–`feature18`) + `ClaimAmount` target |
| `data/testset.csv` | 30,000 | Features only — used for final predictions |

Target distribution in the training set is heavily imbalanced: ~94% of rows have `ClaimAmount = 0`.

## Model Pipeline

```
trainingset.csv
      │
      ▼
 preprocess.py
  ├── trainbinary.csv    (binary label: 0 / 1)
  └── trainnozeros.csv   (non-zero rows only, raw amounts)
      │
      ▼
  train.py
  ├── Stage 1 — Random Forest Classifier
  │     SMOTE oversampling + class_weight='balanced'
  │     50-trial Optuna search → maximise 5-fold F1
  │     └── models/classifier.pkl
  │
  └── Stage 2 — LightGBM Regressor (MAE objective)
        Trained on non-zero rows only
        50-trial Optuna search → minimise 5-fold MAE
        └── models/regressor.pkl
      │
      ▼
  predict.py
      └── predictions.csv   (rowIndex, ClaimAmount)
```

## Models

### Stage 1 — Random Forest Classifier

Distinguishes zero-claim rows from non-zero-claim rows.

- **Class imbalance**: SMOTE oversampling applied to training data before fitting; `class_weight='balanced'` used in the estimator
- **Tuned hyperparameters**: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`
- **Optimisation**: 50-trial Optuna TPE search, 5-fold stratified CV, metric: F1

### Stage 2 — LightGBM Regressor

Estimates the claim amount for rows predicted as non-zero.

- **Objective**: `regression_l1` (MAE-minimising)
- **Trained on**: non-zero rows only from the training set
- **Tuned hyperparameters**: `n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`
- **Optimisation**: 50-trial Optuna TPE search, 5-fold CV, metric: MAE

## Setup

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
# 1. Generate intermediate training CSVs (run once)
python src/preprocess.py

# 2. Train both models (~10–20 min depending on hardware)
python src/train.py

# 3. Generate predictions on the test set
python src/predict.py

# Optional: specify custom paths
python src/predict.py --test data/testset.csv --out predictions.csv
```

## Repository Structure

```
insurance-model/
├── data/
│   ├── trainingset.csv
│   ├── testset.csv
│   └── old/
│       └── trainbinary_original.csv
├── models/                  # .gitignored — populated after training
├── src/
│   ├── preprocess.py        # Splits trainingset into binary + non-zero CSVs
│   ├── train.py             # Trains classifier and regressor with Optuna tuning
│   └── predict.py           # Generates predictions on test set
├── .gitignore
├── requirements.txt
└── README.md
```
