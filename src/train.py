
"""Train three machine learning classifiers."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def train_models():
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"
    models_dir = project_dir / "models"
    models_dir.mkdir(exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv")

    X_train = train_df.drop(columns="target")
    y_train = train_df["target"]

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000)),
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),

        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(probability=True, random_state=42)),
        ]),
    }

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        model_path = models_dir / f"{name}.joblib"
        joblib.dump(model, model_path)

        print(f"Saved: {model_path}")

    print("\nAll models trained successfully!")


if __name__ == "__main__":
    train_models()

