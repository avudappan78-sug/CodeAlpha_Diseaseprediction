"""
CodeAlpha Internship - Task 4: Disease Prediction from Medical Data
--------------------------------------------------------------------
Predicts the possibility of disease from structured patient data using
classification algorithms:

    * Support Vector Machine (SVM)
    * Logistic Regression
    * Random Forest
    * XGBoost  (falls back to sklearn HistGradientBoosting if xgboost is not installed)

Datasets (UCI ML Repository):
    1. Heart Disease      (Cleveland)         - target: heart disease present / absent
    2. Diabetes           (Pima Indians)      - target: diabetic / non-diabetic
    3. Breast Cancer      (Wisconsin, sklearn)- target: malignant / benign

Usage:
    python disease_prediction.py                      # all datasets
    python disease_prediction.py --datasets heart     # one dataset
    python disease_prediction.py --datasets heart diabetes breast_cancer
"""

import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:  # keeps the script runnable everywhere
    HAS_XGB = False

RANDOM_STATE = 42
OUTPUT_DIR = "outputs"

# ----------------------------------------------------------------------------
# 1. DATA LOADING
# ----------------------------------------------------------------------------
HEART_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
HEART_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

# Pima Indians Diabetes (UCI / NIDDK). Mirror of the original file.
DIABETES_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)
DIABETES_COLS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "target",
]


def load_heart(path=None):
    """Heart disease (Cleveland). Target: 0 = no disease, 1 = disease."""
    df = pd.read_csv(path or HEART_URL, header=None, names=HEART_COLS, na_values="?")
    df["target"] = (df["target"] > 0).astype(int)  # 1-4 -> 1
    return df


def load_diabetes(path=None):
    """Pima Indians diabetes. Zeros in some columns really mean 'missing'."""
    df = pd.read_csv(path or DIABETES_URL, header=None, names=DIABETES_COLS)
    cols_with_hidden_nan = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols_with_hidden_nan] = df[cols_with_hidden_nan].replace(0, np.nan)
    return df


def load_breast_cancer_df():
    """Breast cancer Wisconsin (built into scikit-learn, no download needed).
    Target in sklearn: 0 = malignant, 1 = benign. We flip it so 1 = malignant (disease)."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df["target"] = 1 - df["target"]
    return df


DATASETS = {
    "heart": ("Heart Disease", load_heart),
    "diabetes": ("Diabetes", load_diabetes),
    "breast_cancer": ("Breast Cancer", load_breast_cancer_df),
}

# ----------------------------------------------------------------------------
# 2. MODELS
# ----------------------------------------------------------------------------


def build_models():
    models = {
        "SVM": SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE,
        )
    else:
        print("[!] xgboost not installed -> using HistGradientBoosting as a stand-in.")
        print("    Run `pip install xgboost` to use the real XGBoost.")
        models["XGBoost (fallback: HistGB)"] = HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
        )
    return models


def make_pipeline(model, numeric_cols):
    """Impute missing values + scale features, then classify."""
    pre = ColumnTransformer(
        [("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_cols)]
    )
    return Pipeline([("prep", pre), ("clf", model)])


# ----------------------------------------------------------------------------
# 3. TRAIN + EVALUATE
# ----------------------------------------------------------------------------


def evaluate_dataset(key, df, out_dir):
    title = DATASETS[key][0]
    print("\n" + "=" * 70)
    print(f"DATASET: {title}   shape={df.shape}")
    print("=" * 70)
    print("Missing values per column:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.sum() else "  none")
    print("Class balance:\n", df["target"].value_counts(normalize=True).round(3).to_string())

    X = df.drop(columns="target")
    y = df["target"]
    num_cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, probas = [], {}, {}

    for name, model in build_models().items():
        pipe = make_pipeline(model, num_cols)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
            "CV ROC-AUC (5-fold)": cv_auc,
        })
        fitted[name], probas[name] = pipe, proba

        print(f"\n--- {name} ---")
        print(classification_report(y_test, pred, target_names=["Healthy", "Disease"]))

    results = pd.DataFrame(rows).set_index("Model").round(4)
    print("\nRESULTS SUMMARY -", title)
    print(results.to_string())
    results.to_csv(os.path.join(out_dir, f"{key}_results.csv"))

    best = results["ROC-AUC"].idxmax()
    print(f"\n>>> Best model by ROC-AUC: {best}")

    # ---- plots ----
    # ROC curves
    plt.figure(figsize=(6, 5))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results.loc[name, 'ROC-AUC']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves - {title}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{key}_roc.png"), dpi=150)
    plt.close()

    # Confusion matrix of best model
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        fitted[best], X_test, y_test,
        display_labels=["Healthy", "Disease"], cmap="Blues", ax=ax,
    )
    ax.set_title(f"{best}\n{title}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{key}_confusion_matrix.png"), dpi=150)
    plt.close()

    # Feature importance from Random Forest
    rf = fitted["Random Forest"].named_steps["clf"]
    imp = pd.Series(rf.feature_importances_, index=num_cols).sort_values().tail(12)
    plt.figure(figsize=(6, 5))
    imp.plot(kind="barh", color="steelblue")
    plt.title(f"Top Features (Random Forest) - {title}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{key}_feature_importance.png"), dpi=150)
    plt.close()

    return results


def main():
    parser = argparse.ArgumentParser(description="Disease prediction from medical data")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS), help="which datasets to run")
    parser.add_argument("--heart-csv", help="local path to processed.cleveland.data")
    parser.add_argument("--diabetes-csv", help="local path to pima-indians-diabetes csv")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")

    local_paths = {"heart": args.heart_csv, "diabetes": args.diabetes_csv}
    summary = {}

    for key in args.datasets:
        try:
            loader = DATASETS[key][1]
            df = loader(local_paths[key]) if key in local_paths else loader()
        except Exception as e:  # e.g. no internet
            print(f"\n[!] Could not load '{key}': {e}")
            print("    Download the file manually and pass --heart-csv / --diabetes-csv.")
            continue
        summary[key] = evaluate_dataset(key, df, OUTPUT_DIR)

    if summary:
        print("\n" + "#" * 70)
        print("FINAL COMPARISON (ROC-AUC on test set)")
        print("#" * 70)
        final = pd.DataFrame({DATASETS[k][0]: r["ROC-AUC"] for k, r in summary.items()})
        print(final.round(4).to_string())
        final.to_csv(os.path.join(OUTPUT_DIR, "final_comparison.csv"))
        print(f"\nPlots and CSVs saved in ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
