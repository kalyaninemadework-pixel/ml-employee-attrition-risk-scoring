"""Data ingestion, validation, and HR domain feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "Employee_Attrition.csv"


@dataclass(frozen=True)
class DataQualityReport:
    raw_rows: int
    clean_rows: int
    null_values: int
    duplicate_rows: int
    attrition_count: int
    attrition_rate_pct: float
    engineered_features: tuple[str, ...]


def load_and_engineer_features(
    csv_path: Path | str = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load HR attrition dataset, validate records, and compute domain features."""
    df = pd.read_csv(csv_path)
    raw_rows = len(df)
    null_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    df = df.dropna().drop_duplicates().copy().reset_index(drop=True)
    df["Employee_ID"] = [f"EMP-{i + 1:04d}" for i in range(len(df))]
    df["Attrition"] = pd.to_numeric(df["Attrition"], errors="coerce").fillna(0).astype(int)

    # Required Feature Engineering
    df["Income_to_Experience_Ratio"] = (
        df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1.0)
    ).round(2)
    df["Promotion_Delay_Ratio"] = (
        df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1.0)
    ).round(3)
    df["Promotion_Stagnation_Flag"] = (df["YearsSinceLastPromotion"] >= 4).astype(int)
    df["Engagement_Composite_Score"] = (
        df[
            [
                "EnvironmentSatisfaction",
                "JobSatisfaction",
                "RelationshipSatisfaction",
                "JobInvolvement",
                "WorkLifeBalance",
            ]
        ]
        .mean(axis=1)
        .round(2)
    )
    df["Workload_Stress_Flag"] = (
        (df["OverTime"] == "Yes")
        & ((df["WorkLifeBalance"] <= 2) | (df["BusinessTravel"] == "Travel_Frequently"))
    ).astype(int)

    engineered = (
        "Income_to_Experience_Ratio",
        "Promotion_Delay_Ratio",
        "Promotion_Stagnation_Flag",
        "Engagement_Composite_Score",
        "Workload_Stress_Flag",
    )

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        null_values=null_values,
        duplicate_rows=duplicate_rows,
        attrition_count=int(df["Attrition"].sum()),
        attrition_rate_pct=float(df["Attrition"].mean() * 100.0),
        engineered_features=engineered,
    )
    return df, report
