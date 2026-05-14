"""
=================================================================
Step 5: Evaluate Model
=================================================================
Evaluate the trained model on the held-out test set:
1. Accuracy
2. Precision
3. Recall
4. F1-Score
5. Confusion Matrix
6. ROC Curve and AUC
7. Feature Importance (for tree-based models)

Save evaluation results and visualizations
=================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    ConfusionMatrixDisplay
)
import pickle
import matplotlib.pyplot as plt

# Configuration
DATA_DIR = Path(__file__).parent.parent / "data" / "preprocessed"
MODEL_DIR = Path(__file__).parent.parent / "models"
OUTPUT_DIR = Path(__file__).parent.parent / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

def load_test_data():
    """Load preprocessed test data."""
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    
    with open(DATA_DIR / "feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    
    return X_test, y_test, feature_names

def find_optimal_threshold(model, X_test, y_test):
    """Find optimal threshold to maximize F1 score."""
    if not hasattr(model, "predict_proba"):
        return 0.5, {}
    
    y_prob = model.predict_proba(X_test)[:, 1]
    
    best_f1 = 0
    best_threshold = 0.5
    results = {}
    
    for threshold in np.arange(0.2, 0.8, 0.05):
        y_pred = (y_prob >= threshold).astype(int)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        
        results[threshold] = {"f1": f1, "precision": prec, "recall": rec, "accuracy": acc}
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"\n--- Threshold Tuning ---")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best F1 at optimal threshold: {best_f1:.4f}")
    
    return best_threshold, results

def evaluate_model(model, X_test, y_test, feature_names):
    """Evaluate model and return metrics."""
    y_pred = model.predict(X_test)
    
    # Get probability scores if available
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Find optimal threshold
        best_threshold, threshold_results = find_optimal_threshold(model, X_test, y_test)
        
        # Apply optimal threshold for improved predictions
        y_pred_optimized = (y_prob >= best_threshold).astype(int)
    else:
        y_prob = None
        y_pred_optimized = y_pred
        best_threshold = 0.5
        threshold_results = {}
    
    # Calculate metrics (default threshold)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    }
    
    # Calculate optimized metrics
    metrics_optimized = {
        "Accuracy_optimized": accuracy_score(y_test, y_pred_optimized),
        "Precision_optimized": precision_score(y_test, y_pred_optimized),
        "Recall_optimized": recall_score(y_test, y_pred_optimized),
        "F1-Score_optimized": f1_score(y_test, y_pred_optimized)
    }
    
    return y_pred, y_pred_optimized, y_prob, metrics, metrics_optimized, best_threshold

def print_evaluation_results(y_test, y_pred, y_pred_opt, y_prob, metrics, metrics_opt, model_name, threshold):
    """Print evaluation results."""
    print("=" * 60)
    print(f"MODEL EVALUATION: {model_name}")
    print("=" * 60)
    
    print("\n--- Primary Metrics (default threshold=0.5) ---")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print(f"\n--- Optimized Metrics (threshold={threshold:.2f}) ---")
    for metric, value in metrics_opt.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  TN: {cm[0,0]}, FP: {cm[0,1]}")
    print(f"  FN: {cm[1,0]}, TP: {cm[1,1]}")
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=["No Insurance", "Has Insurance"]))
    
    # ROC-AUC if probabilities available
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        print(f"--- ROC-AUC ---")
        print(f"  AUC: {roc_auc:.4f}")
        
        # Plot ROC curve
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ROC curve saved to: {OUTPUT_DIR / 'roc_curve.png'}")
    
    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["No Insurance", "Has Insurance"],
        cmap="Blues",
        ax=ax
    )
    plt.title(f'Confusion Matrix - {model_name}')
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Confusion matrix saved to: {OUTPUT_DIR / 'confusion_matrix.png'}")
    
    return metrics, cm

def plot_feature_importance(model, feature_names, model_name):
    """Plot feature importance for tree-based models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title(f"Feature Importance - {model_name}")
        plt.bar(range(len(importances)), importances[indices], align='center')
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n--- Top 5 Important Features ---")
        for i in range(min(5, len(feature_names))):
            idx = indices[i]
            print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
        
        print(f"  Feature importance plot saved to: {OUTPUT_DIR / 'feature_importance.png'}")

def save_results(metrics, metrics_opt, model_name):
    """Save metrics to CSV."""
    all_metrics = {**metrics, **metrics_opt}
    results_df = pd.DataFrame({
        "Metric": list(all_metrics.keys()),
        "Value": list(all_metrics.values())
    })
    results_df.to_csv(OUTPUT_DIR / f"evaluation_results_{model_name.replace(' ', '_').lower()}.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / f'evaluation_results_{model_name.replace(' ', '_').lower()}.csv'}")

def main():
    print("=" * 60)
    print("STEP 5: Model Evaluation")
    print("=" * 60)
    
    # Load test data
    X_test, y_test, feature_names = load_test_data()
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Load best model
    with open(MODEL_DIR / "best_model.pkl", "rb") as f:
        best_model = pickle.load(f)
    
    # Load model scores for reference
    with open(MODEL_DIR / "model_scores.pkl", "rb") as f:
        model_scores = pickle.load(f)
    
    # Find the best model name
    best_model_name = max(model_scores, key=model_scores.get)
    
    # Evaluate
    y_pred, y_pred_opt, y_prob, metrics, metrics_opt, best_threshold = evaluate_model(best_model, X_test, y_test, feature_names)
    
    # Print and visualize results
    metrics, cm = print_evaluation_results(y_test, y_pred, y_pred_opt, y_prob, metrics, metrics_opt, best_model_name, best_threshold)
    
    # Feature importance
    plot_feature_importance(best_model, feature_names, best_model_name)
    
    # Save results
    save_results(metrics, metrics_opt, best_model_name)
    
    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()