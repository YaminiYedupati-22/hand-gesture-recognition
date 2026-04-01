"""
train.py - Train SVM on HOG features extracted from ASL dataset.
Usage: python train.py --data <path_to_dataset_root>
"""

import argparse
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import load_dataset

MODEL_PATH = "asl_svm_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"


def plot_confusion_matrix(cm, classes, save_path="confusion_matrix.png"):
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes
    )
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def main(data_path: str, use_pca: bool, n_components: int, test_size: float):
    # 1. Load dataset
    X, y_raw, classes = load_dataset(data_path)
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features each")

    # 2. Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # 4. Build pipeline: scaler -> (optional PCA) -> SVM
    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=n_components, whiten=True)))
        print(f"PCA enabled: {n_components} components")
    steps.append(("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True)))

    pipeline = Pipeline(steps)

    # 5. Train
    print("Training SVM... (this may take a few minutes)")
    pipeline.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 7. Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, le.classes_)

    # 8. Save model and encoder
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Label encoder saved to {LABEL_ENCODER_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ASL SVM classifier")
    parser.add_argument(
        "--data", required=True,
        help="Path to dataset root folder (contains A/, B/, ... subfolders)"
    )
    parser.add_argument(
        "--pca", action="store_true",
        help="Use PCA for dimensionality reduction (speeds up training)"
    )
    parser.add_argument(
        "--pca-components", type=int, default=150,
        help="Number of PCA components (default: 150)"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction of data for testing (default: 0.2)"
    )
    args = parser.parse_args()
    main(args.data, args.pca, args.pca_components, args.test_size)
