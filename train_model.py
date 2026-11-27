"""
train_model.py - trains CreditWise and saves the model to creditwise_model.pkl.

Run once (and again whenever you change the data or your scikit-learn version):
    python train_model.py

It follows your notebook: same split (80/20, random_state=42), same encoding,
same squared features, StandardScaler, and the three models (Logistic Regression,
KNN, Gaussian Naive Bayes). Gaussian Naive Bayes is the deployed model.

Differences from the notebook (both prevent data leakage):
  * Imputers / encoders / scaler are fitted on the TRAINING split only.
  * Rows whose Loan_Approved label is missing are dropped instead of being
    filled with the most frequent label (inventing labels is not valid training data).
"""
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from ml_utils import (CATEGORICAL_COLS, EDUCATION_COL, EDUCATION_ORDER,
                      FEATURE_COLUMNS, NUMERIC_COLS, TARGET_COL, build_pipeline)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_approval_data.csv"
MODEL_PATH = BASE_DIR / "creditwise_model.pkl"


def main():
    # 1. Load data -------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows from {DATA_PATH.name}")

    # Applicant_ID is not a feature (notebook cell 17)
    df = df.drop(columns=["Applicant_ID"])

    # Drop rows with an unknown label, then encode target: No=0, Yes=1
    before = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows with missing {TARGET_COL}")
    y = df[TARGET_COL].map({"No": 0, "Yes": 1})
    X = df[FEATURE_COLUMNS]  # Loan_Approved / Applicant_ID can never enter here

    # 2. Split BEFORE any fitting (no leakage) ---------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    # 3. Train & compare the three models from the notebook --------------------
    candidates = {
        "Logistic Regression": LogisticRegression(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Gaussian Naive Bayes": GaussianNB(),
    }
    fitted, metrics = {}, {}
    for name, clf in candidates.items():
        pipe = build_pipeline(clf).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        metrics[name] = {
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1 Score": f1_score(y_test, pred),
            "Accuracy": accuracy_score(y_test, pred),
        }
        print(f"\n{name}")
        for k, v in metrics[name].items():
            print(f"  {k:<10}: {v:.4f}")
        print("  Confusion matrix:\n", confusion_matrix(y_test, pred))

    best_by_precision = max(metrics, key=lambda m: metrics[m]["Precision"])
    print(f"\nHighest precision on this run: {best_by_precision}")

    # 4. Deployed model = Gaussian Naive Bayes (your choice) -------------------
    final_name = "Gaussian Naive Bayes"
    final_model = fitted[final_name]
    print(f"Deploying: {final_name}")

    # 5. Save everything the app needs -----------------------------------------
    category_options = {
        col: sorted(X_train[col].dropna().unique().tolist())
        for col in CATEGORICAL_COLS if col != EDUCATION_COL
    }
    category_options[EDUCATION_COL] = EDUCATION_ORDER
    numeric_ranges = {
        col: (float(X_train[col].min()), float(X_train[col].max()))
        for col in NUMERIC_COLS
    }

    artifact = {
        "model": final_model,                 # full pipeline (preprocessing + GaussianNB)
        "model_name": final_name,
        "feature_columns": FEATURE_COLUMNS,
        "category_options": category_options,  # dropdown values come from the data
        "numeric_ranges": numeric_ranges,      # used for "outside training range" hints
        "metrics": metrics,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "sklearn_version": sklearn.__version__,
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    try:
        joblib.dump(artifact, MODEL_PATH)
        print(f"\nSaved model to {MODEL_PATH.name}")
    except OSError as exc:  # e.g. read-only hosting folder: the app can still use the in-memory model
        print(f"\nCould not save {MODEL_PATH.name} ({exc}); returning the model in memory only.")
    return artifact


if __name__ == "__main__":
    main()
