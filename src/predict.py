"""
Iris Classifier — Inference Script
====================================
Load the saved best model and predict species for new flower measurements.

Usage:
  python src/predict.py --sl 5.1 --sw 3.5 --pl 1.4 --pw 0.2
"""

import os
import sys
import argparse
import numpy as np
import joblib

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_artifacts():
    model   = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler  = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    return model, scaler, encoder


def predict(sepal_length: float, sepal_width: float,
            petal_length: float, petal_width: float) -> dict:
    model, scaler, encoder = load_artifacts()

    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    X_scaled = scaler.transform(X)

    label  = model.predict(X_scaled)[0]
    proba  = model.predict_proba(X_scaled)[0]
    species = encoder.inverse_transform([label])[0]

    return {
        "species":      species,
        "confidence":   float(proba.max()),
        "probabilities": {
            cls: float(p) for cls, p in zip(encoder.classes_, proba)
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Predict Iris species from measurements.")
    parser.add_argument("--sl", type=float, required=True, help="Sepal length (cm)")
    parser.add_argument("--sw", type=float, required=True, help="Sepal width  (cm)")
    parser.add_argument("--pl", type=float, required=True, help="Petal length (cm)")
    parser.add_argument("--pw", type=float, required=True, help="Petal width  (cm)")
    args = parser.parse_args()

    result = predict(args.sl, args.sw, args.pl, args.pw)

    print("\n" + "─" * 40)
    print("  🌸 IRIS SPECIES PREDICTION")
    print("─" * 40)
    print(f"  Measurements  : SL={args.sl}, SW={args.sw}, PL={args.pl}, PW={args.pw}")
    print(f"  Predicted     : {result['species']}")
    print(f"  Confidence    : {result['confidence']*100:.1f}%")
    print("\n  Class probabilities:")
    for cls, p in result["probabilities"].items():
        bar = "█" * int(p * 30)
        print(f"    {cls:<22} {p:.4f}  {bar}")
    print("─" * 40 + "\n")


if __name__ == "__main__":
    main()
