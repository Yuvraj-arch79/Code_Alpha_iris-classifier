"""
Tests for Iris Classifier
"""
import os
import sys
import pytest
import numpy as np

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import load_data, preprocess, get_models, evaluate_model
from sklearn.model_selection import StratifiedKFold

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "Iris.csv")


@pytest.fixture(scope="module")
def preprocessed():
    df = load_data(DATA_PATH)
    return preprocess(df)


def test_data_loads():
    df = load_data(DATA_PATH)
    assert df.shape == (150, 5), f"Expected (150,5), got {df.shape}"
    assert "Species" in df.columns


def test_no_missing_values():
    df = load_data(DATA_PATH)
    assert df.isnull().sum().sum() == 0


def test_class_balance():
    df = load_data(DATA_PATH)
    counts = df["Species"].value_counts()
    assert all(counts == 50), "Each species should have exactly 50 samples"


def test_train_test_split(preprocessed):
    X_train, X_test, y_train, y_test, _ = preprocessed
    assert X_train.shape[0] == 120
    assert X_test.shape[0]  == 30


def test_feature_scaling(preprocessed):
    X_train, X_test, _, _, _ = preprocessed
    # Training set should be approx zero-mean, unit-variance
    assert abs(X_train.mean()) < 0.01
    assert abs(X_train.std() - 1.0) < 0.05


def test_all_models_above_90pct(preprocessed):
    X_train, X_test, y_train, y_test, class_names = preprocessed
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in get_models().items():
        res = evaluate_model(name, model, X_train, X_test, y_train, y_test, class_names, cv)
        assert res["accuracy"] >= 0.90, (
            f"{name} test accuracy {res['accuracy']:.4f} is below 90 %"
        )


def test_best_model_above_95pct(preprocessed):
    X_train, X_test, y_train, y_test, class_names = preprocessed
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for name, model in get_models().items():
        results.append(evaluate_model(name, model, X_train, X_test, y_train, y_test, class_names, cv))
    best_acc = max(r["accuracy"] for r in results)
    assert best_acc >= 0.95, f"Best accuracy {best_acc:.4f} is below 95 %"
