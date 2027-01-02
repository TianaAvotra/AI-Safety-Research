
"""Evaluation metrics and final model comparison."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, log_loss


def calculate_ece(y_true, y_pred_proba, n_bins=10):
    """Calculate binary Expected Calibration Error."""

    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (
                (y_pred_proba >= lower)
                & (y_pred_proba <= upper)
            )
        else:
            mask = (
                (y_pred_proba >= lower)
                & (y_pred_proba < upper)
            )

        if np.any(mask):
            bin_accuracy = np.mean(y_true[mask])
            bin_confidence = np.mean(y_pred_proba[mask])
            bin_weight = np.mean(mask)

            ece += bin_weight * abs(
                bin_accuracy - bin_confidence
            )

    return ece


def calculate_brier_score(y_true, y_pred_proba):
    """Calculate the binary Brier Score."""

    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)

    return np.mean((y_pred_proba - y_true) ** 2)


def calculate_log_loss(y_true, y_pred_proba):
    """Calculate binary Log Loss."""

    return log_loss(y_true, y_pred_proba)


def evaluate_model(y_true, y_pred, y_pred_proba=None):
    """Evaluate classification and probability predictions."""

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "ece": np.nan,
        "brier_score": np.nan,
        "log_loss": np.nan,
    }

    if y_pred_proba is not None:
        results["ece"] = calculate_ece(
            y_true, y_pred_proba
        )

        results["brier_score"] = calculate_brier_score(
            y_true, y_pred_proba
        )

        results["log_loss"] = calculate_log_loss(
            y_true, y_pred_proba
        )

    return results


def evaluate_all_models():
    """Evaluate all saved models on the untouched test dataset."""

    project_dir = Path(__file__).resolve().parent.parent
    test_path = project_dir / "data" / "test.csv"
    models_dir = project_dir / "models"
    results_dir = project_dir / "reports"

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {test_path}"
        )

    test_df = pd.read_csv(test_path)

    X_test = test_df.drop(columns="target")
    y_test = test_df["target"]

    results = []

    model_names = [
        "logistic_regression_raw",
        "logistic_regression_sigmoid",
        "logistic_regression_isotonic",
        "random_forest_raw",
        "random_forest_sigmoid",
        "random_forest_isotonic",
        "svm_raw",
        "svm_sigmoid",
        "svm_isotonic",
    ]

    for name in model_names:

        model_path = models_dir / f"{name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        print(f"\nEvaluating {name}...")

        model = joblib.load(model_path)

        y_pred = model.predict(X_test)

        y_pred_proba = None

        if hasattr(model, "predict_proba"):
            positive_index = list(model.classes_).index(1)

            y_pred_proba = model.predict_proba(
                X_test
            )[:, positive_index]

        model_results = evaluate_model(
            y_test,
            y_pred,
            y_pred_proba,
        )

        model_results["model"] = name

        results.append(model_results)

        print(f"Accuracy: {model_results['accuracy']:.4f}")

        if y_pred_proba is not None:
            print(f"ECE: {model_results['ece']:.4f}")
            print(
                f"Brier Score: "
                f"{model_results['brier_score']:.4f}"
            )
            print(
                f"Log Loss: "
                f"{model_results['log_loss']:.4f}"
            )
        else:
            print("Probability metrics: Not available")

    results_df = pd.DataFrame(results)

    results_df = results_df[
        ["model", "accuracy", "ece", "brier_score", "log_loss"]
    ]

    results_dir.mkdir(parents=True, exist_ok=True)

    output_path = results_dir / "model_evaluation.csv"

    results_df.to_csv(output_path, index=False)

    print("\n=== FINAL MODEL COMPARISON ===")
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    evaluate_all_models()
