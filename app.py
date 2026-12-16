"""CreditWise AI — Streamlit alternative-credit intelligence demo."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.agents import optional_llm_summary, run_specialist_agents
from core.data import FEATURES, FEATURE_LABELS, generate_synthetic_applicants
from core.scoring import MODEL_NAMES, score_applicant, train_models

st.set_page_config(
    page_title="CreditWise AI | Alternative Credit Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_workspace():
    dataset = generate_synthetic_applicants(n_samples=1200, random_state=42)
    training = train_models(dataset, random_state=42)
    return dataset, training


def money(value: float) -> str:
    return f"₹{value:,.0f}"


def show_header():
    st.title("💳 CreditWise AI")
    st.caption("Alternative Credit Intelligence · Explainable ML · Human-centred review")
    st.divider()


dataset, training = load_workspace()

with st.sidebar:
    st.title("CreditWise AI")
    st.caption("Synthetic-data research workspace")
    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Credit Assessment",
            "Agentic Analysis",
            "Data Explorer",
            "Model Insights",
            "Applicant Dashboard",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Demo dataset")
    st.metric("Synthetic applicants", f"{len(dataset):,}")
    st.caption("No real credit bureau or applicant data is used.")

show_header()

if page == "Overview":
    st.subheader("Understand financial behaviour beyond a traditional credit file")
    st.write(
        "CreditWise AI demonstrates an alternative-credit workflow using payment "
        "patterns, income stability, cash flow, savings, and debt indicators. "
        "The platform combines machine-learning estimates with transparent specialist reviews."
    )
    metrics = training["metrics"]
    best_name = max(metrics, key=lambda name: metrics[name]["roc_auc"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applicants in demo", f"{len(dataset):,}")
    c2.metric("Models evaluated", str(len(training["models"])))
    c3.metric("Best holdout ROC-AUC", f"{metrics[best_name]['roc_auc']:.3f}")
    c4.metric("Specialist reviews", "6")
    st.markdown("### How the workflow works")
    steps = st.columns(4)
    for column, number, heading, description in zip(
        steps,
        ["01", "02", "03", "04"],
        ["Applicant profile", "ML assessment", "Specialist review", "Human decision"],
        [
            "Capture income, savings, payment and debt indicators.",
            "Compare three classifiers on a held-out synthetic dataset.",
            "Review six evidence-based perspectives and limitations.",
            "Use the output as decision support only, never as an automatic verdict.",
        ],
    ):
        with column:
            st.markdown(f"**{number} · {heading}**")
            st.write(description)
    st.info(
        "Research prototype only: all records and outcomes are synthetic. "
        "Model probabilities are not calibrated real-world credit probabilities."
    )
    st.markdown("### Model comparison")
    comparison = pd.DataFrame(
        [
            {"Model": name, **{key: value for key, value in values.items() if key != "confusion_matrix"}}
            for name, values in metrics.items()
        ]
    ).set_index("Model")
    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)

elif page == "Credit Assessment":
    st.subheader("Applicant financial profile")
    st.write("Enter illustrative values to run a sample assessment. All fields are required.")
    with st.form("applicant_assessment"):
        left, right = st.columns(2)
        with left:
            monthly_income = st.number_input("Monthly income (₹)", min_value=1.0, value=42000.0, step=1000.0)
            savings_balance = st.number_input("Savings balance (₹)", min_value=0.0, value=90000.0, step=5000.0)
            monthly_expenses = st.number_input("Monthly expenses (₹)", min_value=0.0, value=22000.0, step=1000.0)
            monthly_debt = st.number_input("Monthly debt obligations (₹)", min_value=0.0, value=6000.0, step=500.0)
        with right:
            on_time_payment_pct = st.slider("On-time payment rate (%)", 0, 100, 92)
            recurring_bill_payment_pct = st.slider("Recurring bill payment rate (%)", 0, 100, 95)
            employment_stability_months = st.number_input(
                "Income stability (months)", min_value=0.0, value=30.0, step=1.0
            )
            credit_utilization_pct = st.slider("Credit utilization (%)", 0, 100, 25)
        model_name = st.selectbox("Scoring model", MODEL_NAMES, index=1)
        submitted = st.form_submit_button("Run credit assessment", type="primary", use_container_width=True)

    if submitted:
        applicant = {
            "monthly_income": monthly_income,
            "savings_balance": savings_balance,
            "monthly_expenses": monthly_expenses,
            "on_time_payment_pct": on_time_payment_pct,
            "employment_stability_months": employment_stability_months,
            "recurring_bill_payment_pct": recurring_bill_payment_pct,
            "monthly_debt": monthly_debt,
            "credit_utilization_pct": credit_utilization_pct,
        }
        try:
            result = score_applicant(applicant, model_name, training)
            st.session_state["current_applicant"] = applicant
            st.session_state["current_score"] = result
            st.success("Assessment completed. Continue to Agentic Analysis for the six specialist reviews.")
        except ValueError as error:
            st.error(str(error))

    if "current_score" in st.session_state:
        result = st.session_state["current_score"]
        st.markdown("### Latest assessment")
        a, b, c = st.columns(3)
        a.metric("Estimated repayment probability", f"{result['repayment_probability']:.1%}")
        b.metric("Risk band", result["risk_band"])
        c.metric("Model", result["model"])
        st.progress(result["repayment_probability"])
        st.caption(
            "This is an uncalibrated model output trained on simulated labels. "
            "It is not a lending recommendation."
        )

elif page == "Agentic Analysis":
    st.subheader("Six-agent review workspace")
    if "current_applicant" not in st.session_state or "current_score" not in st.session_state:
        st.info("Run a Credit Assessment first. The specialist agents will then review that profile.")
    else:
        applicant = st.session_state["current_applicant"]
        score = st.session_state["current_score"]
        reviews = run_specialist_agents(applicant, score)
        st.metric("Modelled repayment probability", f"{score['repayment_probability']:.1%}")
        for review in reviews:
            with st.expander(f"{review['agent']} · {review['status']}", expanded=True):
                st.write(review["finding"])
                st.caption(review["signal"])
        st.markdown("### Optional narrative summary")
        st.caption("Uses Gemini or Groq only when a corresponding API key is configured.")
        if st.button("Generate optional LLM explanation"):
            try:
                summary = optional_llm_summary(applicant, score, reviews)
                if summary:
                    st.write(summary)
                else:
                    st.info("No LLM key found. The six deterministic specialist reviews above are fully available without one.")
            except Exception as error:
                st.error(f"Could not generate the optional narrative: {error}")
        st.warning(
            "These are transparent demo rules, not autonomous financial agents. "
            "They do not approve, reject, or price a real applicant."
        )

elif page == "Data Explorer":
    st.subheader("Synthetic applicant dataset")
    st.write("Explore the generated sample. No personal or real financial records are present.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(dataset):,}")
    c2.metric("Features", str(len(FEATURES)))
    c3.metric("Simulated repayment rate", f"{dataset['repaid'].mean():.1%}")
    selected = st.multiselect(
        "Choose features to inspect",
        FEATURES,
        default=["monthly_income", "on_time_payment_pct", "monthly_debt"],
        format_func=lambda value: FEATURE_LABELS[value],
    )
    if selected:
        st.dataframe(dataset[selected + ["repaid"]].head(100), use_container_width=True)
        feature = st.selectbox("Distribution", selected, format_func=lambda value: FEATURE_LABELS[value])
        fig = px.histogram(dataset, x=feature, color="repaid", nbins=35, barmode="overlay",
                           labels={"repaid": "Simulated repayment", feature: FEATURE_LABELS[feature]})
        st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download synthetic dataset (CSV)",
        data=dataset.to_csv(index=False).encode("utf-8"),
        file_name="creditwise_synthetic_applicants.csv",
        mime="text/csv",
    )

elif page == "Model Insights":
    st.subheader("Model evaluation and explainability")
    st.caption("Metrics use a stratified 75/25 holdout split of synthetic records.")
    metric_rows = []
    for name, values in training["metrics"].items():
        metric_rows.append({
            "Model": name,
            "Accuracy": values["accuracy"],
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1": values["f1"],
            "ROC-AUC": values["roc_auc"],
        })
    st.dataframe(pd.DataFrame(metric_rows).set_index("Model").style.format("{:.3f}"),
                 use_container_width=True)
    chosen = st.selectbox("Inspect model", MODEL_NAMES, index=1)
    importance = training["feature_importance"][chosen]
    importance = importance.copy()
    importance["label"] = importance["feature"].map(FEATURE_LABELS)
    fig = px.bar(importance.sort_values("importance"), x="importance", y="label",
                 orientation="h", title=f"Permutation feature importance · {chosen}",
                 labels={"importance": "Relative importance", "label": "Input feature"})
    st.plotly_chart(fig, use_container_width=True)
    matrix = training["metrics"][chosen]["confusion_matrix"]
    st.markdown("#### Confusion matrix")
    st.dataframe(pd.DataFrame(matrix, index=["Actual: not repaid", "Actual: repaid"],
                              columns=["Predicted: not repaid", "Predicted: repaid"]),
                 use_container_width=True)
    st.caption("Permutation importance is dataset-specific and does not establish causality.")

elif page == "Applicant Dashboard":
    st.subheader("Portfolio-level synthetic snapshot")
    repaid_rate = dataset["repaid"].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sample applicants", f"{len(dataset):,}")
    c2.metric("Simulated repaid", f"{repaid_rate:.1%}")
    c3.metric("Median monthly income", money(dataset["monthly_income"].median()))
    c4.metric("Median monthly debt", money(dataset["monthly_debt"].median()))
    left, right = st.columns(2)
    with left:
        fig = px.histogram(dataset, x="monthly_income", nbins=35, title="Monthly income distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.box(dataset, x="repaid", y="on_time_payment_pct",
                     title="Payment behaviour by simulated outcome",
                     labels={"repaid": "Simulated repayment", "on_time_payment_pct": "On-time payment rate (%)"})
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Sample records")
    st.dataframe(dataset.head(20), use_container_width=True)

st.divider()
st.caption(
    "CreditWise AI · Educational prototype · Synthetic data only · "
    "Not for real credit underwriting or automated decisions."
)
