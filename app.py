"""
app.py - CreditWise: Loan Approval Prediction System (Streamlit front-end).

Run with:  streamlit run app.py
The app loads the model saved by train_model.py. It only re-trains (using the same code)
if the saved model is missing or was built with a different scikit-learn version.
"""
import html as html_lib
import re
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

from ml_utils import CATEGORICAL_COLS, EDUCATION_COL, NUMERIC_COLS, TARGET_COL, predict_single

MODEL_PATH = Path(__file__).resolve().parent / "creditwise_model.pkl"
DATA_PATH = Path(__file__).resolve().parent / "loan_approval_data.csv"
DISCLAIMER = ("CreditWise is an academic machine learning project. Predictions are experimental "
              "and should not be considered actual banking or financial decisions.")
EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}$")

st.set_page_config(page_title="CreditWise | Loan Approval Prediction",
                   page_icon="💳", layout="wide")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1150px;}
h1, h2, h3, h4 {color: #0b2a5b; letter-spacing: -0.01em;}

/* Full-width, rounded buttons (works across Streamlit versions) */
.stButton > button, [data-testid="stFormSubmitButton"] > button {
    width: 100%; border-radius: 10px; padding: 0.7rem 1rem; font-weight: 600;
}
button[kind^="primary"], button[data-testid^="stBaseButton-primary"] {
    background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    border: none !important; color: #ffffff !important;
    box-shadow: 0 6px 16px rgba(29,78,216,0.28);
}
button[kind^="primary"]:hover, button[data-testid^="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #1e40af, #1d4ed8) !important;
}

/* Cards */
[data-testid="stForm"] {
    background: #ffffff; border: 1px solid #e3eaf5; border-radius: 16px;
    padding: 1.5rem; box-shadow: 0 8px 24px rgba(11,42,91,0.06);
}
[data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e3eaf5;}

/* Login hero */
.hero {
    background: linear-gradient(145deg, #0b2a5b 0%, #1d4ed8 70%, #2f7de1 100%);
    color: #ffffff; border-radius: 20px; padding: 2.6rem 2.2rem; min-height: 430px;
    box-shadow: 0 16px 36px rgba(11,42,91,0.25);
}
.brand {font-size: 2.3rem; font-weight: 800; letter-spacing: -0.02em; color: #ffffff;}
.brand span {color: #6ee7a8;}
.hero p {color: #dbe7ff; font-size: 1.05rem; line-height: 1.6;}
.hero ul {list-style: none; padding: 0; margin-top: 1.6rem;}
.hero li {color: #ffffff; margin-bottom: 0.8rem; font-size: 1rem;}
.hero li::before {content: "\\2713"; color: #6ee7a8; font-weight: 800; margin-right: 0.6rem;}
.login-title {font-size: 1.7rem; font-weight: 700; color: #0b2a5b; margin-bottom: 0.2rem;}
.muted {color: #5b6b86; font-size: 0.95rem;}

/* Dashboard banner */
.banner {
    background: linear-gradient(135deg, #0b2a5b, #1d4ed8); color: #ffffff;
    border-radius: 16px; padding: 1.4rem 1.8rem; margin-bottom: 1.4rem;
}
.banner h2 {color: #ffffff; margin: 0 0 0.2rem 0; font-size: 1.7rem;}
.banner p {color: #dbe7ff; margin: 0;}

/* Sidebar brand + user chip */
.side-brand {background: linear-gradient(135deg, #0b2a5b, #1d4ed8); color: #fff;
    border-radius: 14px; padding: 1rem 1.1rem; margin-bottom: 1rem;}
.side-brand .t {font-size: 1.5rem; font-weight: 800; color: #ffffff;}
.side-brand .t span {color: #6ee7a8;}
.side-brand .s {font-size: 0.8rem; color: #cfe0ff;}
.user-chip {background: #eef4ff; border: 1px solid #d6e4ff; color: #0b2a5b;
    border-radius: 10px; padding: 0.55rem 0.8rem; font-size: 0.85rem;
    margin-bottom: 1rem; word-break: break-all;}

/* Result cards */
.result {border-radius: 16px; padding: 1.6rem 1.8rem; margin-top: 1rem;}
.result.ok  {background: #ecfdf3; border: 1.5px solid #34d399;}
.result.bad {background: #fef2f2; border: 1.5px solid #f87171;}
.result .title {font-size: 2rem; font-weight: 800; margin: 0;}
.result.ok .title {color: #047857;}
.result.bad .title {color: #b91c1c;}
.result .sub {color: #44546f; margin-top: 0.3rem;}
.metric-box {background: #ffffff; border: 1px solid #e3eaf5; border-radius: 12px;
    padding: 0.9rem 1.1rem; text-align: center;}
.metric-box .v {font-size: 1.9rem; font-weight: 800; color: #0b2a5b;}
.metric-box .l {font-size: 0.82rem; color: #5b6b86;}
.disclaimer {color: #6b7a93; font-size: 0.82rem; margin-top: 1rem;}

/* Warning / error message boxes (explicit colours so they are readable in any theme) */
.notice {border-radius: 12px; padding: 0.9rem 1.2rem; margin: 0.6rem 0; font-size: 0.95rem; line-height: 1.55;}
.notice.warn {background: #fffbeb; border: 1px solid #f5c451; color: #7a4b00;}
.notice.err  {background: #fef2f2; border: 1px solid #f87171; color: #991b1b;}
.notice b {font-weight: 700;}

/* ===== Theme-proofing: stays readable in BOTH light and dark Streamlit themes ===== */
html {color-scheme: light;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background: #f4f7fb !important;}
[data-testid="stHeader"] {background: transparent !important;}
[data-testid="stHeader"] svg, [data-testid="stSidebarCollapseButton"] svg,
[data-testid="stExpandSidebarButton"] svg, [data-testid="collapsedControl"] svg {
    color: #0b2a5b !important; fill: #0b2a5b !important;
}
[data-testid="stAppDeployButton"] {display: none;}

/* Headings, paragraphs, lists, inline code */
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4, [data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6 {color: #0b2a5b !important;}
[data-testid="stMarkdownContainer"] > p, [data-testid="stMarkdownContainer"] > ol li,
[data-testid="stMarkdownContainer"] > ul li {color: #1f2f4d !important;}
[data-testid="stMarkdownContainer"] code {color: #1d4ed8 !important; background: #eef4ff !important;}

/* Keep text inside the coloured banner / hero / result cards as designed */
[data-testid="stMarkdownContainer"] .banner h2 {color: #ffffff !important;}
[data-testid="stMarkdownContainer"] .banner p {color: #dbe7ff !important;}
[data-testid="stMarkdownContainer"] .hero p {color: #dbe7ff !important;}
[data-testid="stMarkdownContainer"] .result .sub {color: #44546f !important;}

/* Field labels (Age, Gender, Credit Score, ...) */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {color: #0f1f3d !important; font-weight: 500;}

/* Sidebar navigation text */
[data-testid="stSidebar"] [data-testid="stRadio"] label p {color: #0b2a5b !important; font-weight: 500;}

/* Buttons: primary = white text on blue, secondary (Logout) = navy text on white */
button[kind^="primary"] p, button[data-testid^="stBaseButton-primary"] p {color: #ffffff !important;}
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {
    background: #ffffff !important; border: 1px solid #c9d7ef !important; color: #0b2a5b !important;
}
button[kind="secondary"] p, button[data-testid="stBaseButton-secondary"] p {color: #0b2a5b !important;}
button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover {
    background: #eef4ff !important; border-color: #1d4ed8 !important;
}

/* Input boxes, dropdowns and number steppers -> light style */
[data-baseweb="input"], [data-baseweb="select"] > div:first-child {
    background-color: #f5f8fd !important; border: 1px solid #d6e0f0 !important; border-radius: 10px !important;
}
[data-baseweb="base-input"] {background: transparent !important;}
[data-baseweb="input"] input, [data-baseweb="base-input"] input, textarea {
    color: #0f1f3d !important; -webkit-text-fill-color: #0f1f3d !important; caret-color: #0f1f3d !important;
}
input::placeholder {color: #8a99b3 !important; -webkit-text-fill-color: #8a99b3 !important;}
[data-baseweb="select"] div, [data-baseweb="select"] span {color: #0f1f3d !important;}
[data-baseweb="select"] svg, [data-testid="stNumberInput"] button svg {fill: #0b2a5b !important; color: #0b2a5b !important;}
[data-testid="stNumberInput"] button {background-color: #e8f0fc !important; color: #0b2a5b !important;}

/* Dropdown option list */
[data-baseweb="menu"], [data-baseweb="menu"] ul {background: #ffffff !important;}
[data-baseweb="menu"] li, [data-baseweb="menu"] li * {color: #0f1f3d !important;}
[data-baseweb="menu"] li:hover, [data-baseweb="menu"] li[aria-selected="true"] {background: #eef4ff !important;}

/* Captions, expanders, tables, alerts, progress */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #5b6b86 !important;}
[data-testid="stExpander"] details {background: #ffffff !important; border: 1px solid #e3eaf5 !important; border-radius: 12px !important;}
[data-testid="stExpander"] summary svg {color: #0b2a5b !important; fill: #0b2a5b !important;}
[data-testid="stTable"] table {background: #ffffff !important;}
[data-testid="stTable"] th {background: #eef4ff !important; color: #0b2a5b !important; border-color: #e3eaf5 !important;}
[data-testid="stTable"] td {background: #ffffff !important; color: #0f1f3d !important; border-color: #e3eaf5 !important;}
[data-testid="stProgress"] p {color: #0f1f3d !important;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(markup: str):
    """Render HTML safely inside markdown (strips indentation that would turn into code blocks)."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def notice(kind: str, message: str):
    """Readable warning/error box. kind = 'warn' or 'err'. `message` may contain simple HTML."""
    icon = "⚠️" if kind == "warn" else "⛔"
    html(f'<div class="notice {kind}">{icon} {message}</div>')


# ----------------------------------------------------------------------------
# Session state + model loading
# ----------------------------------------------------------------------------
st.session_state.setdefault("logged_in", False)
st.session_state.setdefault("user_email", "")


@st.cache_resource(show_spinner="Preparing the model for this environment (one-time, a few seconds)...")
def load_artifact():
    """
    Load the saved model. If it is missing, unreadable, or was built with a different
    scikit-learn version than the one installed here (a common cause of errors such as
    "'SimpleImputer' object has no attribute '_fill_dtype'"), rebuild it from the CSV
    using the same train_model.py code. The preprocessing and Gaussian NB model are identical.
    """
    artifact = None
    if MODEL_PATH.exists():
        try:
            artifact = joblib.load(MODEL_PATH)
        except Exception:
            artifact = None
    if not isinstance(artifact, dict) or artifact.get("sklearn_version") != sklearn.__version__:
        import train_model  # imported only when a rebuild is needed
        result = train_model.main()  # trains + saves creditwise_model.pkl
        # newer train_model.py returns the model; older versions only save it to disk
        artifact = result if isinstance(result, dict) else joblib.load(MODEL_PATH)
    return artifact


def get_artifact_or_stop():
    try:
        return load_artifact()
    except Exception as exc:
        notice("err", "The model could not be loaded or rebuilt. Make sure "
                      "<code>loan_approval_data.csv</code> is in the project folder, then refresh.")
        st.caption(f"Technical details: {exc}")
        st.stop()


# ----------------------------------------------------------------------------
# Stage 1 - Login page
# ----------------------------------------------------------------------------
def login_page():
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        html("""
        <div class="hero">
          <div class="brand">Credit<span>Wise</span></div>
          <p>Loan Approval Prediction System</p>
          <p>Smart, data-driven loan decisions powered by machine learning.</p>
          <ul>
            <li>Instant approval prediction</li>
            <li>Trained on real applicant data</li>
            <li>Transparent confidence score</li>
          </ul>
        </div>
        """)

    with right:
        st.write("")
        html('<div class="login-title">Welcome back 👋</div>'
             '<div class="muted">Sign in with your email to open the CreditWise dashboard.</div>')
        with st.form("login_form"):
            email = st.text_input("Gmail / Email address", placeholder="yourname@gmail.com")
            submitted = st.form_submit_button("Login", type="primary")
        st.caption("Demo login for an academic project - no password or database is used.")

        if submitted:
            email = email.strip()
            if not email:
                notice("err", "Please enter your email address.")
            elif not EMAIL_REGEX.match(email):
                notice("err", "That doesn't look like a valid email address. Example: name@gmail.com")
            else:
                st.session_state.logged_in = True
                st.session_state.user_email = email
                st.rerun()


# ----------------------------------------------------------------------------
# Stage 2 - Dashboard
# ----------------------------------------------------------------------------
def sidebar():
    with st.sidebar:
        html('<div class="side-brand"><div class="t">Credit<span>Wise</span></div>'
             '<div class="s">Loan Approval Prediction</div></div>')
        html(f'<div class="user-chip">Signed in as<br><b>{html_lib.escape(st.session_state.user_email)}</b></div>')
        page = st.radio("Navigation", ["Loan Prediction", "About Project"],
                        label_visibility="collapsed")
        st.write("")
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.user_email = ""
            st.rerun()
    return page


def welcome_banner():
    name = re.split(r"[._\-+0-9]+", st.session_state.user_email.split("@")[0])[0] or "there"
    html(f'<div class="banner"><h2>Welcome, {html_lib.escape(name.title())}!</h2>'
         '<p>Enter the applicant details below to get an instant loan approval prediction.</p></div>')


def validate(inputs: dict):
    errors = []
    if inputs["Applicant_Income"] <= 0:
        errors.append("Applicant Income must be greater than 0.")
    if inputs["Loan_Amount"] <= 0:
        errors.append("Loan Amount must be greater than 0.")
    if inputs["Loan_Term"] <= 0:
        errors.append("Loan Term must be greater than 0 months.")
    if inputs["Age"] < 18:
        errors.append("Applicant must be at least 18 years old.")
    return errors


@st.cache_resource(show_spinner=False)
def get_training_ranges(fallback_ranges: dict):
    """
    Actual min / max of every numerical input in the dataset the model is built from
    (rows with a known Loan_Approved label). Falls back to the ranges stored in the
    model file if the CSV is not available.
    """
    try:
        df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET_COL])
        return {c: (float(df[c].min()), float(df[c].max())) for c in NUMERIC_COLS}
    except Exception:
        return fallback_ranges


def fmt_value(col: str, value: float) -> str:
    return f"{value:.2f}" if col == "DTI_Ratio" else f"{value:,.0f}"


def find_out_of_range(inputs: dict, ranges: dict):
    """Return [(column, entered_value, (min, max))] for every numeric input outside the training range."""
    tol = 1e-9
    return [(col, inputs[col], (lo, hi))
            for col, (lo, hi) in ranges.items()
            if inputs[col] < lo - tol or inputs[col] > hi + tol]


def show_result(approved: bool, prob_approved: float):
    confidence = prob_approved if approved else 1 - prob_approved
    if approved:
        html('<div class="result ok"><p class="title">✅ Loan Approved</p>'
             '<p class="sub">Based on the details provided, the model predicts this application '
             'would be approved.</p></div>')
    else:
        html('<div class="result bad"><p class="title">❌ Loan Not Approved</p>'
             '<p class="sub">Based on the details provided, the model predicts this application '
             'would not be approved.</p></div>')

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        html(f'<div class="metric-box"><div class="v">{confidence:.1%}</div>'
             '<div class="l">Model confidence in this decision</div></div>')
    with c2:
        html(f'<div class="metric-box"><div class="v">{prob_approved:.1%}</div>'
             '<div class="l">Estimated probability of approval</div></div>')
    st.write("")
    st.progress(min(max(prob_approved, 0.0), 1.0), text="Approval probability")


def prediction_page():
    artifact = get_artifact_or_stop()
    model, opts = artifact["model"], artifact["category_options"]
    welcome_banner()

    with st.form("loan_form"):
        st.markdown("#### 👤 Applicant Profile")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (years)", 18, 80, 35, 1)
        gender = c2.selectbox("Gender", opts["Gender"])
        marital = c3.selectbox("Marital Status", opts["Marital_Status"])
        education = c1.selectbox("Education Level", opts[EDUCATION_COL])
        employment = c2.selectbox("Employment Status", opts["Employment_Status"], index=opts["Employment_Status"].index("Salaried") if "Salaried" in opts["Employment_Status"] else 0)
        employer = c3.selectbox("Employer Category", opts["Employer_Category"])
        dependents = c1.number_input("Dependents", 0, 10, 1, 1, help="People financially dependent on the applicant")

        st.markdown("#### 💰 Financial Profile")
        c1, c2, c3 = st.columns(3)
        app_income = c1.number_input("Applicant Income", 0, 10_000_000, 10000, 500)
        co_income = c2.number_input("Co-applicant Income", 0, 10_000_000, 4000, 500)
        savings = c3.number_input("Savings", 0, 100_000_000, 10000, 500)
        credit = c1.number_input("Credit Score", 300, 900, 700, 1, help="Typical range 300 - 900")
        dti = c2.number_input("DTI Ratio", 0.0, 1.0, 0.35, 0.01, format="%.2f",
                              help="Debt-to-income ratio, e.g. 0.35 = 35%")
        existing = c3.number_input("Existing Loans", 0, 20, 1, 1)
        collateral = c1.number_input("Collateral Value", 0, 100_000_000, 25000, 1000)

        st.markdown("#### 🏦 Loan Request")
        c1, c2, c3, c4 = st.columns(4)
        loan_amount = c1.number_input("Loan Amount", 0, 100_000_000, 20000, 500)
        loan_term = c2.number_input("Loan Term (months)", 6, 360, 48, 6)
        purpose = c3.selectbox("Loan Purpose", opts["Loan_Purpose"])
        area = c4.selectbox("Property Area", opts["Property_Area"])

        submitted = st.form_submit_button("Predict Loan Approval", type="primary")

    if submitted:
        inputs = {
            "Applicant_Income": app_income, "Coapplicant_Income": co_income, "Age": age,
            "Dependents": dependents, "Credit_Score": credit, "Existing_Loans": existing,
            "DTI_Ratio": dti, "Savings": savings, "Collateral_Value": collateral,
            "Loan_Amount": loan_amount, "Loan_Term": loan_term,
            "Employment_Status": employment, "Marital_Status": marital, "Loan_Purpose": purpose,
            "Property_Area": area, "Education_Level": education, "Gender": gender,
            "Employer_Category": employer,
        }
        run_prediction(artifact, model, inputs)

    html(f'<div class="disclaimer">{DISCLAIMER}</div>')


def run_prediction(artifact: dict, model, inputs: dict):
    errors = validate(inputs)
    if errors:
        for e in errors:
            notice("err", html_lib.escape(e))
        return

    # Block predictions for values the model was never trained on (inputs are NOT modified or clipped)
    ranges = get_training_ranges(artifact["numeric_ranges"])
    violations = find_out_of_range(inputs, ranges)
    if violations:
        for col, value, (lo, hi) in violations:
            notice("warn", f"<b>{col.replace('_', ' ')}</b>: you entered {fmt_value(col, value)}, but the model was "
                           f"trained only on values from {fmt_value(col, lo)} to {fmt_value(col, hi)}. "
                           "It has not been trained on such values, so a prediction would be unreliable.")
        notice("err", "<b>Prediction blocked.</b> Please change the values listed above to fall within the "
                      "training range and try again.")
        with st.expander("View accepted value ranges"):
            st.table(pd.DataFrame({
                "Feature": [c.replace("_", " ") for c in ranges],
                "Minimum": [fmt_value(c, lo) for c, (lo, hi) in ranges.items()],
                "Maximum": [fmt_value(c, hi) for c, (lo, hi) in ranges.items()],
            }))
        return

    try:
        approved, prob = predict_single(model, inputs)
    except Exception as exc:
        notice("err", "Something went wrong while making the prediction. Please check your inputs.")
        st.caption(f"Technical details: {exc}")
        return

    st.markdown("### 📊 Prediction Result")
    show_result(approved, prob)

    with st.expander("View submitted details"):
        st.table(pd.DataFrame({"Field": [k.replace("_", " ") for k in inputs],
                               "Value": [str(v) for v in inputs.values()]}))


def about_page():
    artifact = get_artifact_or_stop()
    html('<div class="banner"><h2>About CreditWise</h2>'
         '<p>Loan Approval Prediction System - a machine-learning academic project</p></div>')

    st.markdown("### 🎯 Objective")
    st.write("CreditWise predicts whether a loan application is likely to be approved, using "
             "applicant, financial and loan details. It turns a Jupyter-notebook workflow into "
             "an interactive web application.")

    st.markdown("### ⚙️ Machine-Learning Workflow")
    st.markdown(
        "1. **Data cleaning** - mean imputation (numbers) and most-frequent imputation (categories)\n"
        "2. **Feature engineering** - `DTI_Ratio_sq` and `Credit_Score_sq` replace the original columns\n"
        "3. **Encoding** - Education Level label-encoded; other categories one-hot encoded\n"
        "4. **Scaling** - `StandardScaler`\n"
        "5. **Model** - **Gaussian Naive Bayes**, chosen for the highest precision among "
        "Logistic Regression, KNN and Naive Bayes\n"
        "6. **No data leakage** - every preprocessing step is fitted on the training split only"
    )

    st.markdown("### 📈 Model Comparison (held-out test set)")
    rows = []
    for name, m in artifact["metrics"].items():
        rows.append({"Model": name + (" (deployed)" if name == artifact["model_name"] else ""),
                     **{k: f"{v:.3f}" for k, v in m.items()}})
    st.table(pd.DataFrame(rows))
    st.caption(f"Trained on {artifact['n_train']} applicants, tested on {artifact['n_test']}. "
               f"Model built {artifact['trained_on']} with scikit-learn {artifact['sklearn_version']}.")

    st.markdown("### 🧰 Tech Stack")
    st.write("Python, pandas, scikit-learn, Joblib, Streamlit.")
    html(f'<div class="disclaimer">{DISCLAIMER}</div>')


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------
if not st.session_state.logged_in:
    login_page()
else:
    selected = sidebar()
    if selected == "Loan Prediction":
        prediction_page()
    else:
        about_page()
