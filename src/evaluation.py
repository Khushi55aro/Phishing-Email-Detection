# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: evaluation.py — Model Evaluation & Metrics
# =============================================================================

"""
Evaluation Module
------------------
Evaluates all trained models using the metrics specified in IICT guidelines:

1. Accuracy
2. Precision
3. Recall
4. F1-score
5. Confusion Matrix

Results are saved as JSON files for reporting and visualization.
"""

import os
import json
import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import MaxAbsScaler


# -------------------------------------------------------------------------
# Evaluate a Single Model
# -------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, model_name="Model", label_names=None):
    """
    Evaluate a single model on the test set.

    Computes all five IICT-specified metrics:
    - Accuracy: Overall correctness
    - Precision: Of predicted positives, how many are correct
    - Recall: Of actual positives, how many were detected
    - F1-score: Harmonic mean of precision and recall
    - Confusion Matrix: 2x2 matrix of TP, TN, FP, FN

    Parameters:
        model: Trained sklearn classifier
        X_test (sparse matrix): Test feature matrix
        y_test (array): True test labels
        model_name (str): Name of the model for display
        label_names (list): Class label names (e.g., ['legitimate', 'phishing'])

    Returns:
        dict: Dictionary containing all evaluation metrics
    """
    # Handle Naive Bayes scaler
    if model_name == "Naive Bayes":
        scaler_path = os.path.join("models", "naive_bayes_scaler.pkl")
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            X_test_input = scaler.transform(X_test)
        else:
            # Fallback: create and fit a new scaler
            scaler = MaxAbsScaler()
            X_test_input = scaler.fit_transform(X_test)
    else:
        X_test_input = X_test

    # Generate predictions
    y_pred = model.predict(X_test_input)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    # Full classification report
    if label_names is None:
        label_names = ['legitimate', 'phishing']
    report = classification_report(y_test, y_pred, target_names=label_names,
                                   zero_division=0)

    # Compile results
    results = {
        "model_name": model_name,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "y_pred": y_pred.tolist(),
    }

    return results


# -------------------------------------------------------------------------
# Evaluate All Models
# -------------------------------------------------------------------------
def evaluate_all_models(trained_models, X_test, y_test, label_names=None,
                        save_dir="results/metrics"):
    """
    Evaluate all trained models and save results.

    Parameters:
        trained_models (dict): Dictionary of {model_name: trained_model}
        X_test (sparse matrix): Test feature matrix
        y_test (array): True test labels
        label_names (list): Class label names
        save_dir (str): Directory to save metric files

    Returns:
        dict: Dictionary of {model_name: results_dict}
    """
    os.makedirs(save_dir, exist_ok=True)
    all_results = {}

    print("\n[+] Evaluating all models...")
    print("=" * 60)

    for name, model in trained_models.items():
        print(f"\n--- {name} ---")
        results = evaluate_model(model, X_test, y_test, name, label_names)
        all_results[name] = results

        # Print results
        print(f"    Accuracy:  {results['accuracy']:.4f}")
        print(f"    Precision: {results['precision']:.4f}")
        print(f"    Recall:    {results['recall']:.4f}")
        print(f"    F1-Score:  {results['f1_score']:.4f}")
        print(f"    Confusion Matrix:")
        cm = results['confusion_matrix']
        print(f"      [[{cm[0][0]:4d}  {cm[0][1]:4d}]")
        print(f"       [{cm[1][0]:4d}  {cm[1][1]:4d}]]")

        # Save individual model results
        result_file = os.path.join(save_dir, f"{name.lower().replace(' ', '_')}_metrics.json")
        save_results = {k: v for k, v in results.items() if k != 'y_pred'}
        with open(result_file, 'w') as f:
            json.dump(save_results, f, indent=2)

    # Save comparison summary
    comparison = {}
    for name, results in all_results.items():
        comparison[name] = {
            "accuracy": results['accuracy'],
            "precision": results['precision'],
            "recall": results['recall'],
            "f1_score": results['f1_score'],
        }

    comparison_path = os.path.join(save_dir, "model_comparison.json")
    with open(comparison_path, 'w') as f:
        json.dump(comparison, f, indent=2)

    print("\n" + "=" * 60)
    print(f"[OK] All models evaluated! Metrics saved to: {save_dir}")

    # Print comparison table
    print("\n+----------------------+----------+-----------+--------+----------+")
    print("| Model                | Accuracy | Precision | Recall | F1-Score |")
    print("+----------------------+----------+-----------+--------+----------+")
    for name, metrics in comparison.items():
        print(f"| {name:<20s} | {metrics['accuracy']:.4f}   | {metrics['precision']:.4f}    | {metrics['recall']:.4f} | {metrics['f1_score']:.4f}   |")
    print("+----------------------+----------+-----------+--------+----------+")

    # Determine best model
    best_model = max(comparison, key=lambda k: comparison[k]['f1_score'])
    print(f"\n[BEST MODEL] {best_model} (F1-Score: {comparison[best_model]['f1_score']:.4f})")

    return all_results


# -------------------------------------------------------------------------
# Print Detailed Classification Report
# -------------------------------------------------------------------------
def print_detailed_reports(all_results):
    """
    Print detailed classification reports for all models.

    Parameters:
        all_results (dict): Results from evaluate_all_models()
    """
    print("\n" + "=" * 60)
    print("DETAILED CLASSIFICATION REPORTS")
    print("=" * 60)

    for name, results in all_results.items():
        print(f"\n{'-' * 40}")
        print(f"  {name}")
        print(f"{'-' * 40}")
        print(results['classification_report'])


# -------------------------------------------------------------------------
# Run this module directly to test evaluation
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Model Evaluation Test")
    print("IICT Summer Internship Project")
    print("=" * 60)
    print("\n[!] This module requires trained models.")
    print("    Run main.py to train models first, then evaluate.")
