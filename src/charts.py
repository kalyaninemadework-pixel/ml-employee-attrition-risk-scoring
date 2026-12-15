"""Reusable Plotly charts for ML Employee Attrition Prediction & Risk Scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


RISK_COLORS = {
    "Low Risk": "#10B981",
    "Medium Risk": "#F59E0B",
    "High Risk": "#EF4444",
}


def chart_risk_distribution(scored_df: pd.DataFrame) -> go.Figure:
    counts = (
        scored_df.groupby("Risk_Category", as_index=False)
        .agg(
            Employees=("Employee_ID", "count"),
            Actual_Exits=("Attrition", "sum"),
            Actual_Attrition_Pct=("Attrition", lambda s: s.mean() * 100.0),
        )
    )
    order = {"Low Risk": 1, "Medium Risk": 2, "High Risk": 3}
    counts["Sort"] = counts["Risk_Category"].map(order).fillna(9)
    counts = counts.sort_values("Sort")
    fig = px.bar(
        counts,
        x="Risk_Category",
        y="Employees",
        color="Risk_Category",
        color_discrete_map=RISK_COLORS,
        text=counts.apply(lambda r: f"{int(r['Employees'])} ({r['Actual_Attrition_Pct']:.1f}% actual)", axis=1),
        title="Employee Risk Category Distribution & Validated Actual Attrition (%)",
    )
    fig.update_layout(
        xaxis_title="Risk Category",
        yaxis_title="Number of Employees",
        showlegend=False,
        height=410,
        margin=dict(l=10, r=10, t=50, b=20),
    )
    fig.update_traces(textposition="outside")
    return fig


def chart_probability_histogram(scored_df: pd.DataFrame, med_cut: float, high_cut: float) -> go.Figure:
    fig = px.histogram(
        scored_df,
        x="Attrition_Risk_Pct",
        color="Risk_Category",
        color_discrete_map=RISK_COLORS,
        nbins=25,
        title="Predicted Attrition Probability (%) Distribution",
    )
    fig.add_vline(x=med_cut * 100, line_dash="dash", line_color="#F59E0B", annotation_text="Medium")
    fig.add_vline(x=high_cut * 100, line_dash="dash", line_color="#EF4444", annotation_text="High")
    fig.update_layout(
        xaxis_title="Predicted Attrition Probability (%)",
        yaxis_title="Employee Count",
        height=410,
        margin=dict(l=10, r=10, t=50, b=20),
    )
    return fig


def chart_roc_curves(roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> go.Figure:
    fig = go.Figure()
    for name, (fpr, tpr, auc) in roc_curves.items():
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {auc:.3f})"))
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(dash="dash", color="#94A3B8"),
        )
    )
    fig.update_layout(
        title="Model Comparison: Stratified Test ROC–AUC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        height=420,
        margin=dict(l=10, r=10, t=50, b=20),
    )
    return fig


def chart_department_role_risk(scored_df: pd.DataFrame) -> go.Figure:
    grp = (
        scored_df.groupby(["Department", "JobRole"], as_index=False)
        .agg(
            Employees=("Employee_ID", "count"),
            Avg_Risk_Pct=("Attrition_Risk_Pct", "mean"),
            High_Risk_Count=("Risk_Category", lambda s: (s == "High Risk").sum()),
            Actual_Attrition_Pct=("Attrition", lambda s: s.mean() * 100.0),
        )
        .sort_values("Avg_Risk_Pct", ascending=True)
    )
    fig = px.bar(
        grp,
        x="Avg_Risk_Pct",
        y="JobRole",
        color="Department",
        orientation="h",
        text=grp["Avg_Risk_Pct"].map(lambda v: f"{v:.1f}%"),
        hover_data={"Employees": True, "High_Risk_Count": True, "Actual_Attrition_Pct": ":.1f%"},
        title="Average Predicted Attrition Risk (%) by Job Role & Department",
    )
    fig.update_layout(
        xaxis_title="Average Predicted Risk (%)",
        yaxis_title="",
        height=460,
        margin=dict(l=10, r=20, t=50, b=20),
    )
    fig.update_traces(textposition="outside")
    return fig


def chart_feature_importance(imp_df: pd.DataFrame, model_name: str, top_n: int = 15) -> go.Figure:
    top = imp_df.head(top_n).sort_values("Importance", ascending=True)
    fig = px.bar(
        top,
        x="Importance",
        y="Feature",
        color="Signed_Effect",
        color_continuous_scale="RdBu_r" if model_name == "Logistic Regression" else "Tealgrn",
        orientation="h",
        title=f"Top {min(top_n, len(top))} Attrition Drivers ({model_name})",
    )
    fig.update_layout(
        xaxis_title="Feature Importance / |Coefficient|",
        yaxis_title="",
        height=480,
        margin=dict(l=10, r=20, t=50, b=20),
    )
    return fig
