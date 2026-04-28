"""
Iris Flower Species Classification
===================================
Train, evaluate, and save multiple ML classifiers on the Iris dataset.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, precision_recall_fscore_support
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────
RANDOM_STATE   = 42
TEST_SIZE      = 0.20
CV_FOLDS       = 5
DATA_PATH      = os.path.join(os.path.dirname(__file__), "..", "data", "Iris.csv")
MODELS_DIR     = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR    = os.path.join(os.path.dirname(__file__), "..", "reports")

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
TARGET_COL   = "Species"

# ─────────────────────────────────────────────────────────────
# 2. DATA LOADING & EDA
# ─────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Id" in df.columns:
        df.drop(columns=["Id"], inplace=True)
    return df


def run_eda(df: pd.DataFrame) -> None:
    print("\n" + "═" * 60)
    print("   EXPLORATORY DATA ANALYSIS")
    print("═" * 60)
    print(f"\nShape           : {df.shape}")
    print(f"Missing values  : {df.isnull().sum().sum()}")
    print(f"\nClass distribution:\n{df[TARGET_COL].value_counts()}")
    print(f"\nDescriptive statistics:\n{df[FEATURE_COLS].describe().round(3)}")

    # Correlation heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    corr = df[FEATURE_COLS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes[0], linewidths=0.5)
    axes[0].set_title("Feature Correlation Heatmap", fontweight="bold")

    # Pairplot as scatter matrix
    colors = {"Iris-setosa": "#2196F3", "Iris-versicolor": "#4CAF50", "Iris-virginica": "#FF5722"}
    for species, grp in df.groupby(TARGET_COL):
        axes[1].scatter(grp["PetalLengthCm"], grp["PetalWidthCm"],
                        label=species, alpha=0.7, color=colors[species], s=60)
    axes[1].set_xlabel("Petal Length (cm)")
    axes[1].set_ylabel("Petal Width  (cm)")
    axes[1].set_title("Petal Length vs Width by Species", fontweight="bold")
    axes[1].legend()

    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "eda_overview.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n[✔] EDA plot saved → {out}")


# ─────────────────────────────────────────────────────────────
# 3. PRE-PROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    le = LabelEncoder()
    df = df.copy()
    df["label"] = le.fit_transform(df[TARGET_COL])

    X = df[FEATURE_COLS].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Save artefacts
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(le,     os.path.join(MODELS_DIR, "label_encoder.pkl"))

    return X_train_s, X_test_s, y_train, y_test, le.classes_


# ─────────────────────────────────────────────────────────────
# 4. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────
def get_models() -> dict:
    return {
        "Logistic Regression":       LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "K-Nearest Neighbours":      KNeighborsClassifier(n_neighbors=5),
        "Decision Tree":             DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        "Random Forest":             RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "Support Vector Machine":    SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "Gradient Boosting":         GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }


# ─────────────────────────────────────────────────────────────
# 5. TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────
def evaluate_model(name, model, X_train, X_test, y_train, y_test, class_names, cv):
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    acc   = accuracy_score(y_test, y_pred)
    cv_sc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")

    roc_auc = None
    if y_proba is not None and len(class_names) > 2:
        roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")

    return {
        "model":       model,
        "name":        name,
        "accuracy":    acc,
        "cv_mean":     cv_sc.mean(),
        "cv_std":      cv_sc.std(),
        "precision":   p,
        "recall":      r,
        "f1":          f1,
        "roc_auc":     roc_auc,
        "y_pred":      y_pred,
        "report":      classification_report(y_test, y_pred, target_names=class_names),
        "cm":          confusion_matrix(y_test, y_pred),
    }


def train_all(X_train, X_test, y_train, y_test, class_names) -> list:
    cv      = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models  = get_models()
    results = []

    print("\n" + "═" * 60)
    print("   MODEL TRAINING & CROSS-VALIDATION")
    print("═" * 60)

    for name, model in models.items():
        res = evaluate_model(name, model, X_train, X_test, y_train, y_test, class_names, cv)
        results.append(res)
        print(f"\n  {name}")
        print(f"    Test Accuracy  : {res['accuracy']:.4f}")
        print(f"    CV  Accuracy   : {res['cv_mean']:.4f} ± {res['cv_std']:.4f}")
        print(f"    Precision      : {res['precision']:.4f}")
        print(f"    Recall         : {res['recall']:.4f}")
        print(f"    F1-Score       : {res['f1']:.4f}")
        if res["roc_auc"]:
            print(f"    ROC-AUC (OvR)  : {res['roc_auc']:.4f}")

    return results


# ─────────────────────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrices(results, class_names) -> None:
    n   = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()

    for i, res in enumerate(results):
        sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names,
                    ax=axes[i], linewidths=0.5)
        axes[i].set_title(res["name"], fontweight="bold")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")

    plt.suptitle("Confusion Matrices — All Models", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "confusion_matrices.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✔] Confusion matrices saved → {out}")


def plot_model_comparison(results) -> None:
    names  = [r["name"] for r in results]
    accs   = [r["accuracy"] for r in results]
    cv_m   = [r["cv_mean"]  for r in results]
    cv_e   = [r["cv_std"]   for r in results]
    f1s    = [r["f1"]       for r in results]

    x = np.arange(len(names))
    w = 0.28

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Bar chart — accuracy vs F1
    bars1 = axes[0].bar(x - w/2, accs, w, label="Test Accuracy", color="#2196F3", alpha=0.85)
    bars2 = axes[0].bar(x + w/2, f1s,  w, label="F1-Score (wt.)", color="#4CAF50", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    axes[0].set_ylim(0.85, 1.02)
    axes[0].set_title("Test Accuracy vs Weighted F1-Score", fontweight="bold")
    axes[0].legend()
    axes[0].set_ylabel("Score")
    for bar in bars1: axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
    for bar in bars2: axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)

    # Cross-validation mean ± std
    axes[1].barh(names, cv_m, xerr=cv_e, color="#FF5722", alpha=0.8,
                 height=0.5, capsize=4)
    axes[1].set_xlim(0.85, 1.02)
    axes[1].set_title(f"{CV_FOLDS}-Fold Cross-Validation Accuracy (mean ± std)", fontweight="bold")
    axes[1].set_xlabel("CV Accuracy")
    for i, (m, e) in enumerate(zip(cv_m, cv_e)):
        axes[1].text(m + e + 0.002, i, f"{m:.3f}±{e:.3f}", va="center", fontsize=8)

    plt.suptitle("Model Comparison Dashboard", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "model_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✔] Model comparison plot saved → {out}")


def plot_feature_importance(results) -> None:
    rf_res = next((r for r in results if "Random Forest" in r["name"]), None)
    if rf_res is None:
        return
    rf  = rf_res["model"]
    imp = rf.feature_importances_
    idx = np.argsort(imp)[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(np.array(FEATURE_COLS)[idx], imp[idx],
                  color=["#2196F3","#4CAF50","#FF5722","#9C27B0"], alpha=0.85)
    ax.set_title("Random Forest — Feature Importances", fontweight="bold")
    ax.set_ylabel("Importance Score")
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "feature_importance.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[✔] Feature importance plot saved → {out}")


# ─────────────────────────────────────────────────────────────
# 7. SAVE BEST MODEL & SUMMARY REPORT
# ─────────────────────────────────────────────────────────────
def save_best_model(results) -> dict:
    best = max(results, key=lambda r: r["f1"])
    path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(best["model"], path)
    print(f"\n[✔] Best model ({best['name']}) saved → {path}")
    return best


def write_text_report(results, best) -> None:
    lines = []
    lines.append("=" * 62)
    lines.append("   IRIS CLASSIFICATION — MODEL EVALUATION REPORT")
    lines.append("=" * 62)
    lines.append(f"\n{'Model':<28} {'Acc':>7} {'CV Acc':>10} {'F1':>7} {'ROC-AUC':>9}")
    lines.append("-" * 62)
    for r in sorted(results, key=lambda x: x["accuracy"], reverse=True):
        roc = f"{r['roc_auc']:.4f}" if r["roc_auc"] else "  N/A  "
        lines.append(f"{r['name']:<28} {r['accuracy']:>7.4f} "
                     f"{r['cv_mean']:>6.4f}±{r['cv_std']:.3f} "
                     f"{r['f1']:>7.4f} {roc:>9}")
    lines.append("-" * 62)
    lines.append(f"\n★  Best model : {best['name']}")
    lines.append(f"   Test Acc   : {best['accuracy']:.4f}")
    lines.append(f"   CV Acc     : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")
    lines.append(f"   F1-Score   : {best['f1']:.4f}\n")
    lines.append("\nDetailed classification reports:\n")
    for r in results:
        lines.append(f"── {r['name']} ──")
        lines.append(r["report"])
        lines.append("")

    out = os.path.join(REPORTS_DIR, "evaluation_report.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"[✔] Text report saved → {out}")
    print("\n" + "\n".join(lines[:20]))   # preview in console


# ─────────────────────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("\n" + "█" * 60)
    print("   🌸  IRIS FLOWER SPECIES CLASSIFIER  🌸")
    print("█" * 60)

    df = load_data(DATA_PATH)
    run_eda(df)

    X_train, X_test, y_train, y_test, class_names = preprocess(df)
    results = train_all(X_train, X_test, y_train, y_test, class_names)

    print("\n" + "═" * 60)
    print("   GENERATING VISUALISATIONS")
    print("═" * 60)
    plot_confusion_matrices(results, class_names)
    plot_model_comparison(results)
    plot_feature_importance(results)

    best = save_best_model(results)
    write_text_report(results, best)

    print("\n" + "█" * 60)
    print("   ✅  PIPELINE COMPLETE")
    print("█" * 60)


if __name__ == "__main__":
    main()
