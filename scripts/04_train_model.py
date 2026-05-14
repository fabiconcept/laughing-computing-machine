"""
=================================================================
Step 4: Train Model
=================================================================
Train and compare multiple ML models:
1. Logistic Regression (baseline)
2. Random Forest Classifier
3. (Optional) Gradient Boosting

Select best model based on cross-validation performance
Save the trained model and training results
=================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings("ignore")

# Configuration
DATA_DIR = Path(__file__).parent.parent / "data" / "preprocessed"
OUTPUT_DIR = Path(__file__).parent.parent / "models"
OUTPUT_DIR.mkdir(exist_ok=True)

def load_preprocessed_data():
    """Load preprocessed train/test data."""
    X_train = np.load(DATA_DIR / "X_train.npy")
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    
    with open(DATA_DIR / "feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    
    print(f"Loaded data: Train {X_train.shape}, Test {X_test.shape}")
    return X_train, X_test, y_train, y_test, feature_names

def train_logistic_regression(X_train, y_train):
    """Train Logistic Regression with cross-validation."""
    print("\n" + "="*50)
    print("Training: Logistic Regression")
    print("="*50)
    
    model = LogisticRegression(max_iter=1000, random_state=42)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Fit on full training set
    model.fit(X_train, y_train)
    train_score = model.score(X_train, y_train)
    print(f"Training accuracy: {train_score:.4f}")
    
    return model, cv_scores.mean()

def train_random_forest(X_train, y_train):
    """Train Random Forest with hyperparameter tuning and class balancing."""
    print("\n" + "="*50)
    print("Training: Random Forest (with class balancing)")
    print("="*50)
    
    # Extended GridSearchCV with class_weight and more parameters
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "class_weight": ["balanced", "balanced_subsample"]
    }
    
    base_model = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(base_model, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV F1 score: {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    train_score = model.score(X_train, y_train)
    print(f"Training accuracy: {train_score:.4f}")
    
    return model, grid_search.best_score_

def train_gradient_boosting(X_train, y_train):
    """Train Gradient Boosting Classifier."""
    print("\n" + "="*50)
    print("Training: Gradient Boosting")
    print("="*50)
    
    model = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    model.fit(X_train, y_train)
    train_score = model.score(X_train, y_train)
    print(f"Training accuracy: {train_score:.4f}")
    
    return model, cv_scores.mean()

def select_best_model(models_scores: dict):
    """Select the best model based on CV accuracy."""
    best_model_name = max(models_scores, key=models_scores.get)
    best_score = models_scores[best_model_name]
    print(f"\n{'='*50}")
    print(f"Best Model: {best_model_name} (CV Accuracy: {best_score:.4f})")
    print(f"{'='*50}")
    return best_model_name

def main():
    print("=" * 60)
    print("STEP 4: Model Training")
    print("=" * 60)
    
    # Load data
    X_train, X_test, y_train, y_test, feature_names = load_preprocessed_data()
    
    # Train models
    models = {}
    scores = {}
    
    # Logistic Regression
    lr_model, lr_score = train_logistic_regression(X_train, y_train)
    models["Logistic Regression"] = lr_model
    scores["Logistic Regression"] = lr_score
    
    # Random Forest
    rf_model, rf_score = train_random_forest(X_train, y_train)
    models["Random Forest"] = rf_model
    scores["Random Forest"] = rf_score
    
    # Gradient Boosting
    gb_model, gb_score = train_gradient_boosting(X_train, y_train)
    models["Gradient Boosting"] = gb_model
    scores["Gradient Boosting"] = gb_score
    
    # Select best model
    best_model_name = select_best_model(scores)
    best_model = models[best_model_name]
    
    # Save the best model and all models
    with open(OUTPUT_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    
    with open(OUTPUT_DIR / "all_models.pkl", "wb") as f:
        pickle.dump(models, f)
    
    with open(OUTPUT_DIR / "model_scores.pkl", "wb") as f:
        pickle.dump(scores, f)
    
    print(f"\nBest model saved to: {OUTPUT_DIR / 'best_model.pkl'}")
    print(f"Test set accuracy: {best_model.score(X_test, y_test):.4f}")

if __name__ == "__main__":
    main()