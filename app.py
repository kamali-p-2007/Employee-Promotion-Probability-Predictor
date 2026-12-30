"""
Employee Promotion Probability Predictor
----------------------------------------
An interactive Streamlit web application that trains a scikit-learn machine learning
pipeline on HR performance data to estimate an employee's probability of promotion,
explain key driving factors, and support batch CSV scoring.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Promotion Probability Predictor",
    page_icon="📈",
    layout="wide",
)

DATA_PATH = os.path.join("data", "employees.csv")

CATEGORICAL_COLS = ["department", "region", "education"]
NUMERIC_COLS = [
    "age",
    "length_of_service",
    "no_of_trainings",
    "previous_year_rating",
    "kpis_met_80",
    "awards_won",
    "avg_training_score",
    "projects_completed",
    "overtime_hours_monthly",
    "manager_feedback_score",
]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "is_promoted"


# ---------------------------------------------------------------------------
# Data Loading & Model Training
# ---------------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Load employee dataset from CSV."""
    return pd.read_csv(path)


@st.cache_resource
def train_model(df: pd.DataFrame, model_type: str = "Random Forest"):
    """Build and train a scikit-learn preprocessing + classification pipeline."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Preprocessor handles both numeric scaling and categorical encoding
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )

    if model_type == "Logistic Regression":
        classifier = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )
    else:
        classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    pipeline.fit(X_train, y_train)

    # Evaluate on hold-out test set
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        "cm": confusion_matrix(y_test, y_pred),
    }

    # Extract feature names and global importances / coefficients
    feature_names = (
        NUMERIC_COLS
        + list(
            pipeline.named_steps["preprocessor"]
            .named_transformers_["cat"]
            .get_feature_names_out(CATEGORICAL_COLS)
        )
    )
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    else:
        importances = np.abs(clf.coef_[0])

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    return pipeline, metrics, importance_df


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Model Settings")
model_choice = st.sidebar.selectbox(
    "Select Classifier",
    ["Random Forest", "Logistic Regression"],
    help="Choose the machine learning algorithm used to estimate promotion probability.",
)

threshold = st.sidebar.slider(
    "Promotion Decision Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Employees with predicted probability above this threshold are flagged as 'Likely Promoted'.",
)

if not os.path.exists(DATA_PATH):
    st.error(
        f"Dataset not found at `{DATA_PATH}`. Run `python generate_data.py` first to create it."
    )
    st.stop()

df = load_data(DATA_PATH)
pipeline, metrics, importance_df = train_model(df, model_choice)

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Snapshot")
st.sidebar.metric("Total Employees", f"{len(df):,}")
st.sidebar.metric("Historical Promotion Rate", f"{df[TARGET_COL].mean():.1%}")
st.sidebar.metric("Model ROC-AUC", f"{metrics['roc_auc']:.3f}")

# ---------------------------------------------------------------------------
# Main Header & Navigation Tabs
# ---------------------------------------------------------------------------
st.title("📈 Employee Promotion Probability Predictor")
st.caption(
    "Interactive HR analytics tool to estimate promotion likelihood, inspect key performance drivers, and score employee batches."
)

tab_predict, tab_batch, tab_insights = st.tabs(
    ["🎯 Single Employee Predictor", "📂 Batch CSV Prediction", "📊 Model & Data Insights"]
)

# ---------------------------------------------------------------------------
# Tab 1: Single Employee Predictor
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Enter Employee Profile")

    with st.form("employee_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            department = st.selectbox("Department", sorted(df["department"].unique()))
            region = st.selectbox("Region", sorted(df["region"].unique()))
            education = st.selectbox(
                "Education Level",
                ["Below Bachelor's", "Bachelor's", "Master's", "PhD"],
                index=1,
            )
            age = st.number_input("Age", min_value=18, max_value=70, value=31)
            length_of_service = st.number_input(
                "Length of Service (Years)", min_value=0, max_value=45, value=4
            )

        with col2:
            previous_year_rating = st.slider(
                "Previous Year Rating (1–5)", min_value=1, max_value=5, value=4
            )
            manager_feedback_score = st.slider(
                "Manager Feedback Score (1.0–5.0)",
                min_value=1.0,
                max_value=5.0,
                value=4.0,
                step=0.1,
            )
            avg_training_score = st.slider(
                "Average Training Score", min_value=30, max_value=100, value=78
            )
            no_of_trainings = st.number_input(
                "Trainings Completed (Past Year)", min_value=1, max_value=10, value=2
            )

        with col3:
            projects_completed = st.number_input(
                "Major Projects Completed", min_value=0, max_value=25, value=6
            )
            overtime_hours_monthly = st.number_input(
                "Avg. Monthly Overtime (Hours)", min_value=0.0, max_value=60.0, value=12.0, step=0.5
            )
            kpis_met_80 = st.selectbox(
                "KPIs Met > 80%?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No"
            )
            awards_won = st.selectbox(
                "Awards Won?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
            )

        submitted = st.form_submit_button("Predict Promotion Probability", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "department": department,
                    "region": region,
                    "education": education,
                    "age": age,
                    "length_of_service": length_of_service,
                    "no_of_trainings": no_of_trainings,
                    "previous_year_rating": previous_year_rating,
                    "kpis_met_80": kpis_met_80,
                    "awards_won": awards_won,
                    "avg_training_score": avg_training_score,
                    "projects_completed": projects_completed,
                    "overtime_hours_monthly": overtime_hours_monthly,
                    "manager_feedback_score": manager_feedback_score,
                }
            ]
        )

        probability = float(pipeline.predict_proba(input_df)[0, 1])
        is_likely = probability >= threshold

        st.markdown("---")
        res_col1, res_col2, res_col3 = st.columns([1.2, 1.2, 1.6])

        with res_col1:
            st.metric("Promotion Probability", f"{probability:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))

        with res_col2:
            if is_likely:
                st.success(f"**Likely Promoted** (≥ {threshold:.0%} threshold)")
            else:
                st.warning(f"**Not Yet Likely** (< {threshold:.0%} threshold)")

        with res_col3:
            # Simple actionable guidance based on employee profile
            tips = []
            if kpis_met_80 == 0:
                tips.append("Meeting **>80% of KPIs** strongly increases promotion odds.")
            if avg_training_score < 75:
                tips.append("Raising **average training score** above 75 boosts readiness.")
            if previous_year_rating < 4:
                tips.append("Aiming for a **4+ performance rating** is a top driver.")
            if awards_won == 0:
                tips.append("Winning a **recognition award** has a high positive impact.")
            if not tips:
                tips.append("Strong profile across core promotion drivers. Maintain momentum!")
            st.markdown("**Key Recommendations:**")
            for tip in tips:
                st.markdown(f"- {tip}")

# ---------------------------------------------------------------------------
# Tab 2: Batch CSV Prediction
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Score Multiple Employees via CSV")
    st.write(
        "Upload a CSV containing employee records to generate promotion probabilities for the entire team."
    )

    sample_template = df[FEATURE_COLS].head(5)
    st.download_button(
        label="⬇️ Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="employee_batch_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Employee CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in FEATURE_COLS if c not in batch_df.columns]

        if missing_cols:
            st.error(f"Uploaded file is missing required columns: `{missing_cols}`")
        else:
            probs = pipeline.predict_proba(batch_df[FEATURE_COLS])[:, 1]
            result_df = batch_df.copy()
            result_df["promotion_probability"] = np.round(probs, 4)
            result_df["predicted_status"] = np.where(
                probs >= threshold, "Likely Promoted", "Hold / Develop"
            )
            result_df = result_df.sort_values("promotion_probability", ascending=False)

            st.success(
                f"Scored **{len(result_df)}** employees. "
                f"**{(probs >= threshold).sum()}** flagged as likely promoted."
            )
            st.dataframe(result_df, use_container_width=True)

            st.download_button(
                label="⬇️ Download Predictions CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="promotion_predictions.csv",
                mime="text/csv",
            )

# ---------------------------------------------------------------------------
# Tab 3: Model & Data Insights
# ---------------------------------------------------------------------------
with tab_insights:
    st.subheader(f"Model Evaluation — {model_choice}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    m2.metric("F1-Score", f"{metrics['f1']:.3f}")
    m3.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    chart_col1, chart_col2 = st.columns(2)

    # Feature Importance Chart
    with chart_col1:
        st.markdown("**Top Feature Drivers**")
        fig_imp, ax_imp = plt.subplots(figsize=(6, 4))
        plot_df = importance_df.sort_values("importance", ascending=True)
        ax_imp.barh(plot_df["feature"], plot_df["importance"], color="#2E86AB")
        ax_imp.set_xlabel("Relative Importance / |Coefficient|")
        ax_imp.spines["top"].set_visible(False)
        ax_imp.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_imp)

    # ROC Curve
    with chart_col2:
        st.markdown("**ROC Curve (Hold-out Test Set)**")
        fpr, tpr, _ = roc_curve(metrics["y_test"], metrics["y_proba"])
        fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
        ax_roc.plot(fpr, tpr, color="#E07A5F", lw=2, label=f"ROC (AUC = {metrics['roc_auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right")
        ax_roc.spines["top"].set_visible(False)
        ax_roc.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_roc)

    st.markdown("**Dataset Preview**")
    st.dataframe(df.head(10), use_container_width=True)
