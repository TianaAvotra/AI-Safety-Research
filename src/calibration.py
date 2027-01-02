
"""Calibration utilities for machine learning classifiers."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def build_calibrated_models():
    """Create raw, sigmoid and isotonic model configurations."""

    calibrated_models = {}

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    for name, base_model in build_base_models().items():

        # Original model without external calibration
        calibrated_models[f"{name}_raw"] = clone(base_model)

        # Sigmoid calibration
        calibrated_models[f"{name}_sigmoid"] = (
            CalibratedClassifierCV(
                estimator=clone(base_model),
                method="sigmoid",
                cv=cv,
                ensemble=False,
            )
        )

        # Isotonic calibration
        calibrated_models[f"{name}_isotonic"] = (
            CalibratedClassifierCV(
                estimator=clone(base_model),
                method="isotonic",
                cv=cv,
                ensemble=False,
            )
        )

    return calibrated_models


def calibrate_models():
    """Fit and save all model configurations using training data."""

    project_dir = Path(__file__).resolve().parent.parent
    data_path = project_dir / "data" / "train.csv"
    models_dir = project_dir / "models"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {data_path}"
        )

    models_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"Total models trained: {len(models)}")


if __name__ == "__main__":
    calibrate_models()
