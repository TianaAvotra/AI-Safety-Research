
"""Calibration utilities for machine learning classifiers."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
CV_FOLDS = 5


def build_base_models():
    """Create the three base classifiers."""

    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            )),
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                probability=True,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def build_calibrated_models():
    """Create raw, sigmoid-calibrated and isotonic-calibrated models."""

    calibrated_models = {}

    for name, base_model in build_base_models().items():

        calibrated_models[f"{name}_raw"] = base_model

        calibrated_models[f"{name}_sigmoid"] = (
            CalibratedClassifierCV(
                estimator=base_model,
                method="sigmoid",
                cv=CV_FOLDS,
            )
        )

        calibrated_models[f"{name}_isotonic"] = (
            CalibratedClassifierCV(
                estimator=base_model,
                method="isotonic",
                cv=CV_FOLDS,
            )
        )

    return calibrated_models


def calibrate_models():
    """Fit and save all model configurations using training data."""

    project_dir = Path(__file__).resolve().parent.parent
    data_path = project_dir / "data" / "train.csv"
    models_dir = project_dir / "models"

    models_dir.mkdir(exist_ok=True)

    train_df = pd.read_csv(data_path)

    X_train = train_df.drop(columns="target")
    y_train = train_df["target"]

    models = build_calibrated_models()

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        output_path = models_dir / f"{name}.joblib"

        joblib.dump(model, output_path)

        print(f"Saved: {output_path}")

    print("\nCalibration experiments completed!")


if __name__ == "__main__":
    calibrate_models()

