"""
ml_utils.py - shared machine-learning code for CreditWise.

Both train_model.py (training) and app.py (prediction) import from here, so the
preprocessing used to train the model and the preprocessing applied to a single
user's input are guaranteed to be IDENTICAL. The whole workflow from your
notebook lives inside ONE scikit-learn Pipeline:

    raw input row
      -> 1. Impute missing values        (mean for numbers, most-frequent for text)
      -> 2. Feature engineering          (DTI_Ratio_sq, Credit_Score_sq; drop originals)
      -> 3. Encode categoricals          (Education: label/ordinal, others: one-hot drop-first)
      -> 4. StandardScaler
      -> 5. GaussianNB
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Column definitions (Applicant_ID and Loan_Approved are deliberately NOT here)
# ----------------------------------------------------------------------------
TARGET_COL = "Loan_Approved"

NUMERIC_COLS = [
    "Applicant_Income", "Coapplicant_Income", "Age", "Dependents",
    "Credit_Score", "Existing_Loans", "DTI_Ratio", "Savings",
    "Collateral_Value", "Loan_Amount", "Loan_Term",
]

EDUCATION_COL = "Education_Level"
# Same mapping your notebook's LabelEncoder produced (alphabetical): Graduate=0, Not Graduate=1
EDUCATION_ORDER = ["Graduate", "Not Graduate"]

OHE_COLS = [
    "Employment_Status", "Marital_Status", "Loan_Purpose",
    "Property_Area", "Gender", "Employer_Category",
]

CATEGORICAL_COLS = [EDUCATION_COL] + OHE_COLS
FEATURE_COLUMNS = NUMERIC_COLS + CATEGORICAL_COLS  # the 18 raw model inputs

# Numeric columns that exist AFTER feature engineering
ENGINEERED_NUMERIC_COLS = [
    c for c in NUMERIC_COLS if c not in ("Credit_Score", "DTI_Ratio")
] + ["DTI_Ratio_sq", "Credit_Score_sq"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Notebook cell 41: add squared features and drop the original columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["DTI_Ratio_sq"] = X["DTI_Ratio"].astype(float) ** 2
        X["Credit_Score_sq"] = X["Credit_Score"].astype(float) ** 2
        return X.drop(columns=["Credit_Score", "DTI_Ratio"])


def build_pipeline(classifier):
    """Build the full preprocessing + model pipeline around `classifier`."""
    imputer = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="mean"), NUMERIC_COLS),
            ("cat", SimpleImputer(strategy="most_frequent"), CATEGORICAL_COLS),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    encoder = ColumnTransformer(
        [
            ("edu", OrdinalEncoder(categories=[EDUCATION_ORDER]), [EDUCATION_COL]),
            ("ohe", OneHotEncoder(drop="first", sparse_output=False,
                                  handle_unknown="ignore"), OHE_COLS),
            ("num", "passthrough", ENGINEERED_NUMERIC_COLS),
        ]
    )

    return Pipeline(
        [
            ("impute", imputer),
            ("features", FeatureEngineer()),
            ("encode", encoder),
            ("scale", StandardScaler()),
            ("model", classifier),
        ]
    )


def predict_single(model, inputs: dict):
    """
    Predict for ONE applicant.

    inputs : dict with the 18 keys in FEATURE_COLUMNS (raw, un-engineered values).
    Returns (approved: bool, prob_approved: float between 0 and 1).
    """
    missing = [c for c in FEATURE_COLUMNS if c not in inputs]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")

    row = pd.DataFrame([{c: inputs[c] for c in FEATURE_COLUMNS}])  # fixed column order
    proba = model.predict_proba(row)[0]
    approved_idx = list(model.classes_).index(1)  # 1 == "Yes"
    prob_approved = float(proba[approved_idx])
    return bool(model.predict(row)[0] == 1), prob_approved
