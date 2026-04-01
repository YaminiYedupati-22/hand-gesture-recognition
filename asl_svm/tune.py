"""
tune.py - GridSearchCV hyperparameter tuning for SVM.
Usage: python tune.py --data <path_to_dataset_root>

Note: Uses a subset of data for speed. Adjust --sample-size as needed.
"""

import argparse
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from preprocess import load_dataset

MODEL_PATH = "asl_svm_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"


def main(data_path: str, sample_size: int):
    X, y_raw, _ = load_dataset(data_path)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # Subsample for faster grid search
    if sample_size and sample_size < len(X):
        idx = np.random.choice(len(X), sample_size, replace=False)
        X, y = X[idx], y[idx]
        print(f"Using {sample_size} samples for grid search")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=150, whiten=True)),
        ("svm", SVC(probability=True)),
    ])

    param_grid = {
        "svm__C": [1, 10, 100],
        "svm__gamma": ["scale", "auto"],
        "svm__kernel": ["rbf", "linear"],
    }

    print("Running GridSearchCV (this will take a while)...")
    grid = GridSearchCV(pipeline, param_grid, cv=3, n_jobs=-1, verbose=2)
    grid.fit(X_train, y_train)

    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV score: {grid.best_score_ * 100:.2f}%")

    test_acc = grid.best_estimator_.score(X_test, y_test)
    print(f"Test accuracy with best model: {test_acc * 100:.2f}%")

    joblib.dump(grid.best_estimator_, MODEL_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"\nBest model saved to {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for ASL SVM")
    parser.add_argument("--data", required=True, help="Path to dataset root folder")
    parser.add_argument(
        "--sample-size", type=int, default=5000,
        help="Number of samples to use for grid search (default: 5000)"
    )
    args = parser.parse_args()
    main(args.data, args.sample_size)
