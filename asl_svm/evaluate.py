"""
evaluate.py - Detailed evaluation and visualization of the trained model.
Usage: python evaluate.py --data <path_to_dataset_root>
"""

import argparse
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

from preprocess import load_dataset

MODEL_PATH = "asl_svm_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"


def main(data_path: str):
    pipeline = joblib.load(MODEL_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)

    X, y_raw, _ = load_dataset(data_path)
    y = le.transform(y_raw)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Per-class accuracy bar chart
    cm = confusion_matrix(y_test, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    plt.figure(figsize=(16, 5))
    plt.bar(le.classes_, per_class_acc * 100, color="steelblue")
    plt.xlabel("Class")
    plt.ylabel("Accuracy (%)")
    plt.title("Per-Class Accuracy")
    plt.ylim(0, 105)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("per_class_accuracy.png")
    print("Per-class accuracy chart saved to per_class_accuracy.png")
    plt.close()

    # Normalized confusion matrix
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(16, 14))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=le.classes_)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=".2f")
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix_normalized.png")
    print("Normalized confusion matrix saved to confusion_matrix_normalized.png")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained ASL SVM model")
    parser.add_argument("--data", required=True, help="Path to dataset root folder")
    args = parser.parse_args()
    main(args.data)
