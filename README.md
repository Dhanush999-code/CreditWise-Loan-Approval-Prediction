# CreditWise – Loan Approval Prediction System

A Streamlit web app that predicts loan approval using a **Gaussian Naive Bayes** model
built from the `credit_wise.ipynb` workflow.

## Project structure

```
CreditWise/
├── app.py                    # Streamlit app: login page, dashboard, prediction form, About page
├── train_model.py            # Trains the model and saves creditwise_model.pkl
├── ml_utils.py               # Shared preprocessing pipeline + single-row predict helper
├── loan_approval_data.csv    # Training dataset
├── requirements.txt          # Python dependencies
├── README.md
├── .streamlit/config.toml    # Blue/white theme
└── creditwise_model.pkl      # Created by train_model.py (not shipped on purpose)
```

| File | Purpose |
|------|---------|
| `ml_utils.py` | Defines the exact column lists, the feature engineering (`DTI_Ratio_sq`, `Credit_Score_sq`) and ONE scikit-learn `Pipeline` (impute → engineer → encode → scale → GaussianNB). Used by both training and the app, so preprocessing can never drift apart. |
| `train_model.py` | Loads the CSV, splits 80/20 (`random_state=42`), trains Logistic Regression, KNN and Gaussian NB, prints their metrics, and saves the Gaussian NB pipeline plus metadata with Joblib. |
| `app.py` | Loads the saved model (never trains). Login → dashboard → prediction form → result with confidence. |

## How to run

```bash
# 1. (Recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (creates creditwise_model.pkl)
python train_model.py

# 4. Launch the app
streamlit run app.py
```

The app opens at http://localhost:8501. Log in with any valid email (e.g. `you@gmail.com`).

> Why is the `.pkl` not included? A pickled model only loads reliably with the same
> scikit-learn version it was trained with. Step 3 builds it for *your* installation in a few seconds.

## ML details

* **Inputs (18):** Applicant_Income, Coapplicant_Income, Age, Dependents, Credit_Score, Existing_Loans, DTI_Ratio, Savings, Collateral_Value, Loan_Amount, Loan_Term, Employment_Status, Marital_Status, Loan_Purpose, Property_Area, Education_Level, Gender, Employer_Category.
* **Never used as features:** `Applicant_ID`, `Loan_Approved`.
* **Feature engineering:** `Credit_Score` and `DTI_Ratio` are replaced by `Credit_Score_sq` and `DTI_Ratio_sq` (as in your final notebook cell).
* **Encoding:** Education_Level → Graduate=0 / Not Graduate=1; other categoricals → one-hot (drop first). Target: No=0, Yes=1.
* **No data leakage:** imputers, encoders and the scaler are fitted on the training split only.
* **Confidence:** the model's `predict_proba`. Naive Bayes probabilities tend to be extreme (close to 0% or 100%), so treat them as a rough indication, not a calibrated probability.

### Two intentional differences from the notebook
1. The notebook fits imputers/encoders on the whole dataset *before* splitting; here they are fitted on training data only.
2. The notebook fills the 50 missing `Loan_Approved` labels with the most common label ("No"); here those rows are dropped, because invented labels shouldn't be used for training or testing.

Because of this, your metrics may differ slightly from the notebook's.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "Trained model not found" | Run `python train_model.py` first |
| "Saved model could not be loaded" | Re-run `python train_model.py` (scikit-learn version changed) |
| `streamlit` not recognised | Activate your virtual environment, or use `python -m streamlit run app.py` |
