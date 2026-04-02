"""
Reads data/trainingset.csv and produces two derived datasets:
  - data/trainbinary.csv   : all rows with ClaimAmount binarized (0 / 1)
  - data/trainnozeros.csv  : only rows where ClaimAmount > 0, raw amounts
"""

import pathlib
import pandas as pd

DATA_DIR = pathlib.Path(__file__).parent.parent / "data"
TRAIN_FILE = DATA_DIR / "trainingset.csv"
BINARY_FILE = DATA_DIR / "trainbinary.csv"
NOZEROS_FILE = DATA_DIR / "trainnozeros.csv"


def preprocess(train_path: pathlib.Path = TRAIN_FILE) -> None:
    df = pd.read_csv(train_path)

    if "ClaimAmount" not in df.columns:
        raise ValueError(f"Expected 'ClaimAmount' column in {train_path}")

    binary = df.copy()
    binary["ClaimAmount"] = (df["ClaimAmount"] > 0).astype(int)
    binary.to_csv(BINARY_FILE, index=False)
    print(f"Wrote {len(binary):,} rows -> {BINARY_FILE}")
    print(f"  Class distribution: {binary['ClaimAmount'].value_counts().to_dict()}")

    nozeros = df[df["ClaimAmount"] > 0].copy()
    nozeros.to_csv(NOZEROS_FILE, index=False)
    print(f"Wrote {len(nozeros):,} rows -> {NOZEROS_FILE}")


if __name__ == "__main__":
    preprocess()
