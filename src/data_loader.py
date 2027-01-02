
"""
Load and save the Breast Cancer Wisconsin dataset.
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer


def collect_data():
    """Load the dataset and save it as a CSV file."""

    dataset = load_breast_cancer(as_frame=True)

    df = dataset.frame.copy()

    output_dir = Path(__file__).resolve().parent.parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "breast_cancer.csv"
    df.to_csv(output_file, index=False)

    print("Dataset successfully collected!")
    print(f"Number of observations: {df.shape[0]}")
    print(f"Number of features: {len(dataset.feature_names)}")
    print(f"Classes: {list(dataset.target_names)}")
    print(f"Saved to: {output_file}")

    return df


if __name__ == "__main__":
    collect_data()

