"""
Two-stage training pipeline:
  Stage 1 — RandomForestClassifier (zero vs. non-zero claim)
    - Class imbalance handled with SMOTE + class_weight='balanced'
    - Hyperparameters tuned via 50-trial Optuna study (maximise 5-fold F1)

  Stage 2 — LGBMRegressor (claim amount for non-zero rows)
    - Trained only on rows with ClaimAmount > 0
    - Hyperparameters tuned via 50-trial Optuna study (minimise 5-fold MAE)

Outputs:
  models/classifier.pkl
  models/regressor.pkl
"""

import pathlib
import pickle
import warnings

import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = pathlib.Path(__file__).parent.parent / "data"
MODELS_DIR = pathlib.Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

BINARY_FILE = DATA_DIR / "trainbinary.csv"
NOZEROS_FILE = DATA_DIR / "trainnozeros.csv"
N_TRIALS = 50
CV_FOLDS = 5
RANDOM_STATE = 42

def _load_binary(path: pathlib.Path):
    df = pd.read_csv(path)
    df.drop(columns=["rowIndex"], inplace=True)
    X = df.drop(columns=["ClaimAmount"])
    y = df["ClaimAmount"]
    return X, y


def tune_classifier(X_resampled: np.ndarray, y_resampled: np.ndarray) -> dict:
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_categorical("max_depth", [None, 10, 20, 30]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
        clf = RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        scores = cross_val_score(
            clf,
            X_resampled,
            y_resampled,
            cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            scoring="f1",
            n_jobs=-1,
        )
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    return study.best_params


def train_classifier() -> None:
    print("=" * 60)
    print("Stage 1: Random Forest Classifier")
    print("=" * 60)

    X, y = _load_binary(BINARY_FILE)
    print(f"Loaded {len(X):,} rows | class distribution: {y.value_counts().to_dict()}")

    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"After SMOTE: {len(X_res):,} rows | {dict(zip(*np.unique(y_res, return_counts=True)))}")

    print(f"\nRunning {N_TRIALS}-trial Optuna search...")
    best_params = tune_classifier(X_res, y_res)
    print(f"Best params: {best_params}")

    clf = RandomForestClassifier(
        **best_params,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_res, y_res)

    cv_f1 = cross_val_score(
        clf, X_res, y_res,
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1", n_jobs=-1,
    ).mean()
    print(f"CV F1 (balanced): {cv_f1:.4f}")

    out = MODELS_DIR / "classifier.pkl"
    with open(out, "wb") as f:
        pickle.dump(clf, f)
    print(f"Saved -> {out}\n")

def _load_nozeros(path: pathlib.Path):
    df = pd.read_csv(path)
    df.drop(columns=["rowIndex"], inplace=True)
    X = df.drop(columns=["ClaimAmount"])
    y = df["ClaimAmount"]
    return X, y


def tune_regressor(X: pd.DataFrame, y: pd.Series) -> dict:
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 500, 10000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        reg = LGBMRegressor(
            **params,
            objective="regression_l1",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        maes = []
        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
            reg.fit(X_tr, y_tr)
            preds = reg.predict(X_val)
            maes.append(mean_absolute_error(y_val, preds))
        return np.mean(maes)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    return study.best_params


def train_regressor() -> None:
    print("=" * 60)
    print("Stage 2: LightGBM Regressor")
    print("=" * 60)

    X, y = _load_nozeros(NOZEROS_FILE)
    print(f"Loaded {len(X):,} non-zero rows | ClaimAmount range: [{y.min():.2f}, {y.max():.2f}]")

    print(f"\nRunning {N_TRIALS}-trial Optuna search...")
    best_params = tune_regressor(X, y)
    print(f"Best params: {best_params}")

    reg = LGBMRegressor(
        **best_params,
        objective="regression_l1",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    reg.fit(X, y)

    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_maes = []
    for train_idx, val_idx in kf.split(X):
        reg_cv = LGBMRegressor(**best_params, objective="regression_l1",
                               random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        reg_cv.fit(X.iloc[train_idx], y.iloc[train_idx])
        cv_maes.append(mean_absolute_error(y.iloc[val_idx], reg_cv.predict(X.iloc[val_idx])))
    print(f"CV MAE (non-zero rows): {np.mean(cv_maes):.4f}")

    out = MODELS_DIR / "regressor.pkl"
    with open(out, "wb") as f:
        pickle.dump(reg, f)
    print(f"Saved -> {out}\n")


def main():
    train_classifier()
    train_regressor()
    print("Training complete. Models saved to models/")


if __name__ == "__main__":
    main()
