"""
predict.py - Predict ASL alphabet from a single image or webcam feed.
Usage:
    Single image:  python predict.py --image path/to/image.jpg
    Webcam:        python predict.py --webcam
"""

import argparse
import cv2
import joblib
import numpy as np
from preprocess import extract_hog, IMG_SIZE

MODEL_PATH = "asl_svm_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"


def load_model():
    pipeline = joblib.load(MODEL_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)
    return pipeline, le


def preprocess_frame(frame):
    """Resize and extract HOG features from a BGR frame."""
    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    features = extract_hog(gray)
    return features.reshape(1, -1)


def predict_image(image_path: str):
    pipeline, le = load_model()
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not read image: {image_path}")
        return

    features = preprocess_frame(img)
    pred_idx = pipeline.predict(features)[0]
    proba = pipeline.predict_proba(features)[0]
    label = le.inverse_transform([pred_idx])[0]
    confidence = proba[pred_idx] * 100

    print(f"Predicted: {label}  (confidence: {confidence:.1f}%)")

    # Display result
    display = cv2.resize(img, (400, 400))
    cv2.putText(
        display, f"{label} ({confidence:.1f}%)",
        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2
    )
    cv2.imshow("ASL Prediction", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def predict_webcam():
    pipeline, le = load_model()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    print("Webcam started. Press 'q' to quit.")
    # ROI box where user places their hand
    ROI_TOP, ROI_LEFT, ROI_BOTTOM, ROI_RIGHT = 100, 100, 400, 400

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]

        features = preprocess_frame(roi)
        pred_idx = pipeline.predict(features)[0]
        proba = pipeline.predict_proba(features)[0]
        label = le.inverse_transform([pred_idx])[0]
        confidence = proba[pred_idx] * 100

        # Draw ROI rectangle
        cv2.rectangle(frame, (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM), (0, 255, 0), 2)
        cv2.putText(
            frame, f"Prediction: {label} ({confidence:.1f}%)",
            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
        )
        cv2.putText(
            frame, "Place hand in green box | Press 'q' to quit",
            (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1
        )

        cv2.imshow("ASL Real-Time Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASL prediction")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to input image")
    group.add_argument("--webcam", action="store_true", help="Use webcam for real-time prediction")
    args = parser.parse_args()

    if args.image:
        predict_image(args.image)
    else:
        predict_webcam()
