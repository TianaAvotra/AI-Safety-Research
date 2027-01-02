
"""Explore the collected dataset."""

from pathlib import Path

import pandas as pd


def explore_data():
    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "breast_cancer.csv"
    )

    df = pd.read_csv(data_path)

    print("\n=== DATASET OVERVIEW ===")
    print("Shape:", df.shape)

    print("\n=== FIRST 5 ROWS ===")
    print(df.head())

    print("\n=== DATA TYPES ===")
    print(df.dtypes)

    print("\n=== MISSING VALUES ===")
    print(df.isnull().sum().sum())

    print("\n=== DUPLICATE ROWS ===")
    print(df.duplicated().sum())

    print("\n=== CLASS DISTRIBUTION ===")
    print(df["target"].value_counts())

    print("\n=== CLASS PROPORTIONS ===")
    print(df["target"].value_counts(normalize=True) * 100)

    print("\n=== DESCRIPTIVE STATISTICS ===")
    print(df.describe().T)


if __name__ == "__main__":
    explore_data()

