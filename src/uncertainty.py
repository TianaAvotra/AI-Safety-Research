
"""Predictive uncertainty analysis for calibrated classifiers."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def calculate_uncertainty(y_pred_proba):
    """Calculate confidence, predictive entropy and prediction margin."""

    # Highest predicted class probability
    confidence = np.max(y_pred_proba, axis=1)

    # Avoid log(0) when calculating entropy
    epsilon = 1e-12
    probabilities = np.clip(y_pred_proba, epsilon, 1.0)

    # Predictive entropy
    entropy = -np.sum(
        probabilities * np.log(probabilities),
        axis=1,
    )

    # Difference between the two class probabilities
    margin = np.abs(
        y_pred_proba[:, 1] - y_pred_proba[:, 0]
    )

    return {
        "confidence": confidence,
        "entropy": entropy,
        "margin": margin,
    }


def analyze_model(model, X_test, y_test, model_name):
    """Analyze predictions and uncertainty for one model."""

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    uncertainty = calculate_uncertainty(y_pred_proba)

    results = pd.DataFrame({
        "model": model_name,
        "true_label": np.asarray(y_test),
        "predicted_label": y_pred,
        "correct": np.asarray(y_test) == y_pred,
        "confidence": uncertainty["confidence"],
        "entropy": uncertainty["entropy"],
        "margin": uncertainty["margin"],
    })

    return results


def compare_correct_and_incorrect(results_df):
    """Compare uncertainty indicators for correct and incorrect predictions."""

    metrics = [
        "confidence",
        "entropy",
        "margin",
    ]

    # Calculate average uncertainty indicators
    comparison = (
        results_df
        .groupby(["model", "correct"])[metrics]
        .mean()
        .reset_index()
    )

    # Count correct and incorrect predictions
    error_counts = (
        results_df
        .groupby("model")["correct"]
        .agg(
            total_predictions="count",
            correct_predictions="sum",
        )
        .reset_index()
    )

    error_counts["incorrect_predictions"] = (
        error_counts["total_predictions"]
        - error_counts["correct_predictions"]
    )

    print("\n=== UNCERTAINTY: CORRECT VS INCORRECT ===")
    print(comparison.to_string(index=False))

    print("\n=== ERROR COUNTS ===")
    print(error_counts.to_string(index=False))

    return comparison, error_counts


def analyze_all_models():
    """Run uncertainty analysis for all probabilistic models."""

    # Define project directories
    project_dir = Path(__file__).resolve().parent.parent
    test_path = project_dir / "data" / "test.csv"
    models_dir = project_dir / "models"
    reports_dir = project_dir / "reports"

    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load test dataset
    test_df = pd.read_csv(test_path)

    X_test = test_df.drop(columns="target")
    y_test = test_df["target"]

    # SVM raw is excluded because it does not provide predict_proba()
    model_names = [
        "logistic_regression_raw",
        "logistic_regression_sigmoid",
        "logistic_regression_isotonic",
        "random_forest_raw",
        "random_forest_sigmoid",
        "random_forest_isotonic",
        "svm_sigmoid",
        "svm_isotonic",
    ]

    all_results = []

    # Analyze each model
    for name in model_names:
        print(f"\nAnalyzing {name}...")

        model_path = models_dir / f"{name}.joblib"

        if not model_path.exists():
            print(f"Model file not found: {model_path}")
            continue

        model = joblib.load(model_path)

        model_results = analyze_model(
            model,
            X_test,
            y_test,
            name,
        )

        all_results.append(model_results)

        print(
            f"Mean confidence: "
            f"{model_results['confidence'].mean():.4f}"
        )
        print(
            f"Mean entropy: "
            f"{model_results['entropy'].mean():.4f}"
        )
        print(
            f"Mean margin: "
            f"{model_results['margin'].mean():.4f}"
        )

    if not all_results:
        raise RuntimeError("No models were successfully analyzed.")

    # Combine results from all models
    final_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    # Save individual prediction results
    output_path = reports_dir / "uncertainty_analysis.csv"

    final_results.to_csv(
        output_path,
        index=False,
    )

    print(f"\nDetailed results saved to: {output_path}")

    # Compare correct and incorrect predictions
    comparison, error_counts = compare_correct_and_incorrect(
        final_results
    )

    # Save comparison results
    comparison_path = (
        reports_dir / "uncertainty_correct_vs_incorrect.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    # Save error counts
    error_counts_path = (
        reports_dir / "uncertainty_error_counts.csv"
    )

    error_counts.to_csv(
        error_counts_path,
        index=False,
    )

    print("\n=== OUTPUT FILES ===")
    print(f"1. {output_path}")
    print(f"2. {comparison_path}")
    print(f"3. {error_counts_path}")

    print("\nUncertainty analysis completed!")


if __name__ == "__main__":
    analyze_all_models()
