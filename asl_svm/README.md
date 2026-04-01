# ASL Alphabet Recognition — SVM + HOG

Classifies American Sign Language (A–Z, SPACE, DELETE, NOTHING) from images using HOG features + SVM.

## Setup

```bash
pip install -r requirements.txt
```

## Project Structure

```
asl_svm/
├── preprocess.py     # Image loading + HOG feature extraction
├── train.py          # Train SVM pipeline
├── evaluate.py       # Detailed metrics + charts
├── tune.py           # GridSearchCV hyperparameter tuning
├── predict.py        # Single image or webcam prediction
└── requirements.txt
```

## Workflow

### 1. Train

```bash
# Basic (RBF SVM, no PCA)
python train.py --data /path/to/asl_alphabet_train

# With PCA (faster, recommended for large dataset)
python train.py --data /path/to/asl_alphabet_train --pca --pca-components 150
```

Outputs: `asl_svm_model.pkl`, `label_encoder.pkl`, `confusion_matrix.png`

### 2. Evaluate

```bash
python evaluate.py --data /path/to/asl_alphabet_train
```

Outputs: `per_class_accuracy.png`, `confusion_matrix_normalized.png`

### 3. Hyperparameter Tuning (optional)

```bash
python tune.py --data /path/to/asl_alphabet_train --sample-size 5000
```

### 4. Predict

```bash
# Single image
python predict.py --image /path/to/image.jpg

# Real-time webcam
python predict.py --webcam
```

## Architecture

```
Input Image
    ↓ Resize to 64×64, Grayscale
    ↓ HOG Feature Extraction (9 orientations, 8×8 cells)
    ↓ StandardScaler
    ↓ (Optional) PCA
    ↓ SVM (RBF kernel, C=10)
    ↓ Predicted ASL Alphabet
```

## Expected Results

| Setup              | Accuracy  |
|--------------------|-----------|
| HOG + SVM (RBF)    | ~85–92%   |
| HOG + PCA + SVM    | ~80–88%   |
| After GridSearchCV | ~88–95%   |

## Dataset

Download from: https://www.kaggle.com/datasets/rupaal007/american-sign-language-alphabet

Expected folder structure after extraction:
```
asl_alphabet_train/
    A/  B/  C/ ... Z/  SPACE/  DELETE/  NOTHING/
```
