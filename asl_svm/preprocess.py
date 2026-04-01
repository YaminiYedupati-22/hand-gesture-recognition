"""
preprocess.py - Load, preprocess, and extract HOG features from ASL dataset.
"""

import os
import cv2
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

IMG_SIZE = 64
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def extract_hog(img_gray):
    """Extract HOG features from a grayscale image."""
    return hog(img_gray, **HOG_PARAMS)


def load_dataset(dataset_path: str):
    """
    Walk through dataset_path/<class_label>/ folders,
    load each image, preprocess, and extract HOG features.

    Returns:
        X (np.ndarray): feature matrix, shape (N, feature_dim)
        y (np.ndarray): label array, shape (N,)
        classes (list): sorted list of class names
    """
    classes = sorted(
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    )
    print(f"Found {len(classes)} classes: {classes}")

    X, y = [], []

    for label in tqdm(classes, desc="Loading classes"):
        class_dir = os.path.join(dataset_path, label)
        for fname in os.listdir(class_dir):
            fpath = os.path.join(class_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            features = extract_hog(gray)
            X.append(features)
            y.append(label)

    return np.array(X), np.array(y), classes
