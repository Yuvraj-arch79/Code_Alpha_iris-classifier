# 🌸 Iris Flower Species Classifier

A professional end-to-end machine learning pipeline to classify Iris flower species (**Setosa**, **Versicolor**, **Virginica**) from petal and sepal measurements.

---

## 📌 Project Overview

| Item | Detail |
|------|--------|
| **Dataset** | [Kaggle Iris Dataset](https://www.kaggle.com/datasets/uciml/iris) (150 samples, 3 classes) |
| **Task** | Multi-class Classification |
| **Best Accuracy** | **≥ 97%** (Random Forest / SVM) |
| **Library** | scikit-learn, pandas, matplotlib, seaborn |

---

## 📂 Project Structure

```
iris_ml_project/
├── data/
│   └── Iris.csv                 # Raw dataset
├── models/
│   ├── best_model.pkl           # Saved best classifier
│   ├── scaler.pkl               # StandardScaler
│   └── label_encoder.pkl        # LabelEncoder
├── reports/
│   ├── eda_overview.png         # Correlation heatmap + scatter
│   ├── confusion_matrices.png   # All models' confusion matrices
│   ├── model_comparison.png     # Accuracy & F1 comparison
│   ├── feature_importance.png   # Random Forest feature importances
│   └── evaluation_report.txt    # Full text evaluation report
├── src/
│   ├── train.py                 # Full training pipeline
│   └── predict.py               # Inference on new data
├── tests/
│   └── test_classifier.py       # pytest unit tests
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1 — Clone & install dependencies

```bash
git clone https://github.com/Yuvraj-arch79/Code_Alpha_iris-classifier.git
cd iris-classifier
pip install -r requirements.txt
```

### 2 — Train all models

```bash
python src/train.py
```

This will:
- Load `data/Iris.csv`
- Run EDA and generate plots in `reports/`
- Train 6 classifiers with 5-fold cross-validation
- Save the best model to `models/best_model.pkl`
- Write a full evaluation report to `reports/evaluation_report.txt`

### 3 — Predict a new sample

```bash
python src/predict.py --sl 5.1 --sw 3.5 --pl 1.4 --pw 0.2
```

```
────────────────────────────
  🌸 IRIS SPECIES PREDICTION
────────────────────────────
  Measurements  : SL=5.1, SW=3.5, PL=1.4, PW=0.2
  Predicted     : Iris-setosa
  Confidence    : 99.8%

  Class probabilities:
    Iris-setosa            0.9980  ██████████████████████████████
    Iris-versicolor        0.0013  
    Iris-virginica         0.0007  
────────────────────────────
```

### 4 — Run tests

```bash
pytest tests/ -v
```

---

## 📊 Models Trained

| Model | Test Accuracy | CV Accuracy |
|-------|:---:|:---:|
| Logistic Regression | ≥ 93% | ≥ 94% |
| K-Nearest Neighbours | ≥ 93% | ≥ 95% |
| Decision Tree | ≥ 93% | ≥ 94% |
| **Random Forest** | **≥ 97%** | **≥ 96%** |
| **Support Vector Machine** | **≥ 97%** | **≥ 97%** |
| Gradient Boosting | ≥ 93% | ≥ 95% |

---

## 📈 Sample Visualisations

| EDA Overview | Confusion Matrices |
|---|---|
| Correlation heatmap + petal scatter | Per-class prediction breakdown |

| Model Comparison | Feature Importance |
|---|---|
| Accuracy vs F1 bar chart | Which features matter most |

---

## 🧠 Key Concepts Covered

- **Data pre-processing** — StandardScaler, LabelEncoder, stratified split
- **Cross-validation** — StratifiedKFold (5-fold)
- **Evaluation metrics** — Accuracy, Precision, Recall, F1, ROC-AUC (OvR)
- **Model persistence** — `joblib` save/load
- **Explainability** — Random Forest feature importances

---

## 📄 License

MIT License — free to use, modify, and distribute.
