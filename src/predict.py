"""
Generates insurance claim predictions on the test set using the trained
classifier and regressor:

  1. Classify each row as zero-claim (0) or non-zero claim (1)
  2. For predicted non-zero rows, regress the claim amount
  3. Output predictions.csv with columns: rowIndex, ClaimAmount

Usage:
    python src/predict.py [--test data/testset.csv] [--out predictions.csv]
"""

import argparse
import pathlib
import pickle

import pandas as pd

MODELS_DIR = pathlib.Path(__file__).parent.parent / "models"
DATA_DIR = pathlib.Path(__file__).parent.parent / "data"


def load_model(path: pathlib.Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(test_csv: pathlib.Path, output_csv: pathlib.Path) -> None:
    classifier = load_model(MODELS_DIR / "classifier.pkl")
    regressor = load_model(MODELS_DIR / "regressor.pkl")

    test_df = pd.read_csv(test_csv)
    row_indices = test_df["rowIndex"]
    features = test_df.drop(columns=["rowIndex"])

    is_nonzero = classifier.predict(features).astype(bool)
    claim_amounts = pd.Series(0.0, index=test_df.index)
    if is_nonzero.any():
        nonzero_features = features[is_nonzero]
        claim_amounts[is_nonzero] = regressor.predict(nonzero_features)
        claim_amounts = claim_amounts.clip(lower=0.0)

    output = pd.DataFrame({
        "rowIndex": row_indices,
        "ClaimAmount": claim_amounts,
    })

    output.to_csv(output_csv, index=False)

    n_nonzero = int(is_nonzero.sum())
    print(f"Predictions written to {output_csv}")
    print(f"  Total rows : {len(output):,}")
    print(f"  Non-zero   : {n_nonzero:,}  ({n_nonzero / len(output) * 100:.1f}%)")
    print(f"  Zero       : {len(output) - n_nonzero:,}")


def main():
    parser = argparse.ArgumentParser(description="Generate claim amount predictions")
    parser.add_argument(
        "--test",
        type=pathlib.Path,
        default=DATA_DIR / "testset.csv",
        help="Path to the test CSV (default: data/testset.csv)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("predictions.csv"),
        help="Output CSV path (default: predictions.csv)",
    )
    args = parser.parse_args()
    predict(args.test, args.out)


if __name__ == "__main__":
    main()
