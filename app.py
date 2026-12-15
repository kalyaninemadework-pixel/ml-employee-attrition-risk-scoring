"""Streamlit Dashboard: ML-Based Employee Attrition Prediction & Risk Scoring System."""

from __future__ import annotations

import streamlit as st

from src.charts import (
    chart_department_role_risk,
    chart_feature_importance,
    chart_probability_histogram,
    chart_risk_distribution,
    chart_roc_curves,
)
from src.data_loader import load_and_engineer_features
from src.ml_pipeline import (
    score_employees,
    score_single_what_if,
    train_and_evaluate_models,
)

st.set_page_config(
    page_title="HR Attrition ML | Risk Scoring & Retention Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.55rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_trained_system():
    df, dq = load_and_engineer_features()
    bundle = train_and_evaluate_models(df)
    return df, dq, bundle


def main() -> None:
    st.title("🛡️ Employee Attrition Prediction & Risk Scoring System")
    st.caption(
        "Predictive HR decision-intelligence platform for Palo Alto Networks: multi-model attrition "
        "probability scoring, risk segmentation, individual reason codes, and what-if retention simulations."
    )

    raw_df, dq_report, bundle = get_trained_system()

    # Sidebar User Capabilities
    st.sidebar.header("Model & HR Controls")

    model_options = bundle.metrics_df["Model"].tolist()
    selected_model = st.sidebar.selectbox(
        "Scoring Model",
        options=model_options,
        index=0,
        help="Sorted by Stratified Test ROC-AUC (Logistic Regression leads at 0.810 AUC).",
    )

    high_risk_pct = st.sidebar.slider(
        "High-Risk Threshold (%)",
        min_value=40,
        max_value=85,
        value=60,
        step=5,
    )
    med_risk_pct = st.sidebar.slider(
        "Medium-Risk Threshold (%)",
        min_value=15,
        max_value=high_risk_pct - 5,
        value=30,
        step=5,
    )

    all_depts = sorted(raw_df["Department"].unique().tolist())
    selected_depts = st.sidebar.multiselect(
        "Department Filter",
        options=all_depts,
        default=all_depts,
    )

    role_pool = sorted(
        raw_df[raw_df["Department"].isin(selected_depts)]["JobRole"].unique().tolist()
    )
    selected_roles = st.sidebar.multiselect(
        "Job Role Filter",
        options=role_pool,
        default=role_pool,
    )

    scored_all = score_employees(
        raw_df,
        bundle.pipelines[selected_model],
        medium_cutoff=med_risk_pct / 100.0,
        high_cutoff=high_risk_pct / 100.0,
    )

    df = scored_all[
        (scored_all["Department"].isin(selected_depts))
        & (scored_all["JobRole"].isin(selected_roles))
    ].copy()

    if df.empty:
        st.warning("No employees match the current Department/Role filters.")
        return

    selected_emp_id = st.sidebar.selectbox(
        "Employee ID Selector",
        options=df.sort_values("Attrition_Probability", ascending=False)["Employee_ID"].tolist(),
        index=0,
        help="Sorted from highest attrition risk to lowest.",
    )

    # Top KPIs
    high_cnt = int((df["Risk_Category"] == "High Risk").sum())
    med_cnt = int((df["Risk_Category"] == "Medium Risk").sum())
    model_row = bundle.metrics_df[bundle.metrics_df["Model"] == selected_model].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Employees / Historical Exit", f"{len(df):,} ({df['Attrition'].mean()*100:.1f}%)")
    c2.metric("High-Risk Employees", f"{high_cnt:,}", f"{high_cnt/len(df)*100:.1f}% of slice")
    c3.metric("Medium-Risk Watchlist", f"{med_cnt:,}")
    c4.metric(f"{selected_model} AUC", f"{model_row['ROC_AUC']:.3f}", f"Recall {model_row['Recall']*100:.1f}%")
    c5.metric("Avg Risk Probability", f"{df['Attrition_Risk_Pct'].mean():.1f}%")

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Attrition Risk Dashboard",
            "2. Employee Risk Profile",
            "3. Department & Role Risk",
            "4. Explainability & What-If",
            "5. Data Audit & Export",
        ]
    )

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(chart_risk_distribution(df), use_container_width=True)
        with col2:
            st.plotly_chart(
                chart_probability_histogram(df, med_risk_pct / 100.0, high_risk_pct / 100.0),
                use_container_width=True,
            )

        col_m1, col_m2 = st.columns([1.15, 1.0])
        with col_m1:
            st.subheader("Model Benchmark Comparison (Stratified 80/20 Split)")
            st.dataframe(
                bundle.metrics_df.style.format(
                    {
                        "Accuracy": "{:.2%}",
                        "Precision": "{:.2%}",
                        "Recall": "{:.2%}",
                        "F1_Score": "{:.3f}",
                        "ROC_AUC": "{:.3f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        with col_m2:
            st.plotly_chart(chart_roc_curves(bundle.roc_curves), use_container_width=True)

    with tab2:
        emp_row = df[df["Employee_ID"] == selected_emp_id].iloc[0]
        st.subheader(f"Individual Risk Profile — {emp_row['Employee_ID']} ({emp_row['JobRole']})")

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Attrition Probability", f"{emp_row['Attrition_Risk_Pct']:.1f}%", emp_row["Risk_Category"])
        p2.metric("Monthly Income", f"${int(emp_row['MonthlyIncome']):,}", f"Job Level {int(emp_row['JobLevel'])}")
        p3.metric("OverTime / Travel", emp_row["OverTime"], emp_row["BusinessTravel"])
        p4.metric("Engagement Composite", f"{emp_row['Engagement_Composite_Score']:.2f} / 4.0", f"Stock Level {int(emp_row['StockOptionLevel'])}")

        st.warning(f"**Individual Risk Reason Codes:** {emp_row['Reason_Codes']}")

        st.subheader("Top 25 Highest-Risk Active/Historical Employees in Selection")
        cols_show = [
            "Employee_ID",
            "Department",
            "JobRole",
            "JobLevel",
            "MonthlyIncome",
            "OverTime",
            "StockOptionLevel",
            "Engagement_Composite_Score",
            "Attrition_Risk_Pct",
            "Risk_Category",
            "Attrition",
            "Reason_Codes",
        ]
        st.dataframe(
            df.sort_values("Attrition_Probability", ascending=False)[cols_show]
            .head(25)
            .style.format(
                {
                    "MonthlyIncome": "${:,.0f}",
                    "Engagement_Composite_Score": "{:.2f}",
                    "Attrition_Risk_Pct": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab3:
        st.plotly_chart(chart_department_role_risk(df), use_container_width=True)

        st.subheader("Department & OverTime Risk Aggregation")
        dept_agg = (
            df.groupby(["Department", "OverTime"], as_index=False)
            .agg(
                Employees=("Employee_ID", "count"),
                High_Risk=("Risk_Category", lambda s: (s == "High Risk").sum()),
                Avg_Risk_Pct=("Attrition_Risk_Pct", "mean"),
                Actual_Exit_Pct=("Attrition", lambda s: s.mean() * 100.0),
                Avg_Income=("MonthlyIncome", "mean"),
            )
        )
        st.dataframe(
            dept_agg.style.format(
                {
                    "Avg_Risk_Pct": "{:.1f}%",
                    "Actual_Exit_Pct": "{:.1f}%",
                    "Avg_Income": "${:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab4:
        col_x1, col_x2 = st.columns([1.2, 1.0])
        with col_x1:
            st.plotly_chart(
                chart_feature_importance(bundle.feature_importances[selected_model], selected_model),
                use_container_width=True,
            )
        with col_x2:
            st.subheader(f"What-If Retention Simulator ({emp_row['Employee_ID']})")
            st.caption("Simulate HR retention actions and observe live probability impact.")

            sim_overtime = st.selectbox(
                "What-If OverTime",
                options=["No", "Yes"],
                index=0 if emp_row["OverTime"] == "No" else 1,
            )
            sim_stock = st.slider("What-If StockOptionLevel", 0, 3, int(emp_row["StockOptionLevel"]))
            sim_income = st.slider(
                "What-If MonthlyIncome ($)",
                min_value=1000,
                max_value=20000,
                value=int(emp_row["MonthlyIncome"]),
                step=250,
            )
            sim_wlb = st.slider("What-If WorkLifeBalance (1-4)", 1, 4, int(emp_row["WorkLifeBalance"]))
            sim_jobsat = st.slider("What-If JobSatisfaction (1-4)", 1, 4, int(emp_row["JobSatisfaction"]))

            new_prob = score_single_what_if(
                emp_row,
                {
                    "OverTime": sim_overtime,
                    "StockOptionLevel": sim_stock,
                    "MonthlyIncome": sim_income,
                    "WorkLifeBalance": sim_wlb,
                    "JobSatisfaction": sim_jobsat,
                },
                bundle.pipelines[selected_model],
            )
            delta_pp = (new_prob - emp_row["Attrition_Probability"]) * 100.0
            st.metric(
                "Simulated Attrition Probability",
                f"{new_prob * 100:.1f}%",
                f"{delta_pp:+.1f} pp vs baseline ({emp_row['Attrition_Risk_Pct']:.1f}%)",
                delta_color="inverse",
            )

    with tab5:
        st.subheader("Data Quality & Feature Engineering Audit")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Raw / Clean Employees", f"{dq_report.raw_rows:,} / {dq_report.clean_rows:,}")
        q2.metric("Missing / Duplicates", f"{dq_report.null_values} / {dq_report.duplicate_rows}")
        q3.metric("Historical Attrition", f"{dq_report.attrition_count} ({dq_report.attrition_rate_pct:.2f}%)")
        q4.metric("Engineered Features", f"{len(dq_report.engineered_features)}")

        st.info(
            "**Pipeline & Engineering Notes:**\n"
            f"- Engineered domain features: `{', '.join(dq_report.engineered_features)}`.\n"
            "- Handled 16.12% minority class imbalance using `class_weight='balanced'` (Logistic Regression & Random Forest) and balanced `sample_weight` (Gradient Boosting).\n"
            "- Generated deterministic `Employee_ID` (`EMP-0001`..`EMP-1470`) to enable individual risk profiling and HR action tracking."
        )

        high_risk_csv = (
            df[df["Risk_Category"] == "High Risk"]
            .sort_values("Attrition_Probability", ascending=False)
            .to_csv(index=False)
            .encode("utf-8")
        )
        st.download_button(
            label="Download High-Risk Employees Watchlist CSV",
            data=high_risk_csv,
            file_name="palo_alto_high_risk_employees.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
