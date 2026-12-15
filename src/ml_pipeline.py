"""Model training, class-imbalance handling, evaluation, risk scoring, and explainability."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


CATEGORICAL_FEATURES = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

NUMERIC_FEATURES = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "Income_to_Experience_Ratio",
    "Promotion_Delay_Ratio",
    "Promotion_Stagnation_Flag",
    "Engagement_Composite_Score",
    "Workload_Stress_Flag",
]

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


@dataclass
class ModelBundle:
    metrics_df: pd.DataFrame
    pipelines: dict[str, Pipeline]
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]]
    confusion_matrices: dict[str, np.ndarray]
    feature_importances: dict[str, pd.DataFrame]


def _extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    pre: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = pre.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in names]

    if model_name == "Logistic Regression":
        raw_vals = clf.coef_[0]
        imp_df = pd.DataFrame(
            {"Feature": clean_names, "Importance": np.abs(raw_vals), "Signed_Effect": raw_vals}
        )
    else:
        raw_vals = clf.feature_importances_
        imp_df = pd.DataFrame(
            {"Feature": clean_names, "Importance": raw_vals, "Signed_Effect": raw_vals}
        )
    return imp_df.sort_values("Importance", ascending=False).reset_index(drop=True)


def train_and_evaluate_models(df: pd.DataFrame) -> ModelBundle:
    """Train Logistic Regression, Random Forest, and Gradient Boosting with class balancing."""
    X = df[ALL_MODEL_FEATURES]
    y = df["Attrition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    def _make_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ]
        )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42, C=0.5
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=42,
        ),
    }

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    metrics_rows = []
    pipelines: dict[str, Pipeline] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    feature_importances: dict[str, pd.DataFrame] = {}

    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", _make_preprocessor()), ("classifier", clf)])
        if name == "Gradient Boosting":
            pipe.fit(X_train, y_train, classifier__sample_weight=sample_weights)
        else:
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, y_prob))
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": float(accuracy_score(y_test, y_pred)),
                "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "F1_Score": float(f1_score(y_test, y_pred, zero_division=0)),
                "ROC_AUC": auc,
            }
        )
        pipelines[name] = pipe
        roc_curves[name] = (fpr, tpr, auc)
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        feature_importances[name] = _extract_feature_importance(pipe, name)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    return ModelBundle(
        metrics_df=metrics_df,
        pipelines=pipelines,
        roc_curves=roc_curves,
        confusion_matrices=confusion_matrices,
        feature_importances=feature_importances,
    )


def generate_reason_codes(row: pd.Series) -> str:
    """Create human-readable HR retention risk reason codes for an individual employee."""
    reasons = []
    if row["OverTime"] == "Yes":
        reasons.append("Works Overtime")
    if row["Workload_Stress_Flag"] == 1:
        reasons.append("High Workload Stress")
    if row["StockOptionLevel"] == 0:
        reasons.append("No Stock Options (Level 0)")
    if row["Engagement_Composite_Score"] <= 2.4:
        reasons.append(f"Low Engagement ({row['Engagement_Composite_Score']:.1f}/4)")
    if row["JobLevel"] == 1:
        reasons.append("Entry-Level Role (Level 1)")
    if row["BusinessTravel"] == "Travel_Frequently":
        reasons.append("Frequent Business Travel")
    if row["MaritalStatus"] == "Single":
        reasons.append("Single Demographic Cohort")
    if row["Promotion_Stagnation_Flag"] == 1:
        reasons.append(f"Promotion Delay ({int(row['YearsSinceLastPromotion'])} yrs)")
    if row["YearsWithCurrManager"] <= 1:
        reasons.append("New Manager Tenure (<=1 yr)")
    if not reasons:
        reasons.append("Balanced Profile / Low Behavioral Risk")
    return " | ".join(reasons[:4])


def score_employees(
    df: pd.DataFrame,
    pipeline: Pipeline,
    medium_cutoff: float = 0.30,
    high_cutoff: float = 0.60,
) -> pd.DataFrame:
    """Predict attrition probability (0-1), risk tier, and reason codes for all employees."""
    scored = df.copy()
    probs = pipeline.predict_proba(scored[ALL_MODEL_FEATURES])[:, 1]
    scored["Attrition_Probability"] = np.round(probs, 4)
    scored["Attrition_Risk_Pct"] = np.round(probs * 100.0, 2)
    scored["Risk_Category"] = np.where(
        scored["Attrition_Probability"] > high_cutoff,
        "High Risk",
        np.where(scored["Attrition_Probability"] >= medium_cutoff, "Medium Risk", "Low Risk"),
    )
    scored["Reason_Codes"] = scored.apply(generate_reason_codes, axis=1)
    return scored


def score_single_what_if(base_row: pd.Series, overrides: dict, pipeline: Pipeline) -> float:
    """Re-score a single employee row after HR what-if intervention overrides."""
    sim = base_row.copy()
    for k, v in overrides.items():
        sim[k] = v

    # Recompute derived features
    sim["Income_to_Experience_Ratio"] = sim["MonthlyIncome"] / (sim["TotalWorkingYears"] + 1.0)
    sim["Promotion_Delay_Ratio"] = sim["YearsSinceLastPromotion"] / (sim["YearsAtCompany"] + 1.0)
    sim["Promotion_Stagnation_Flag"] = int(sim["YearsSinceLastPromotion"] >= 4)
    sim["Engagement_Composite_Score"] = float(
        np.mean(
            [
                sim["EnvironmentSatisfaction"],
                sim["JobSatisfaction"],
                sim["RelationshipSatisfaction"],
                sim["JobInvolvement"],
                sim["WorkLifeBalance"],
            ]
        )
    )
    sim["Workload_Stress_Flag"] = int(
        (sim["OverTime"] == "Yes")
        and ((sim["WorkLifeBalance"] <= 2) or (sim["BusinessTravel"] == "Travel_Frequently"))
    )

    sim_df = pd.DataFrame([sim[ALL_MODEL_FEATURES]])
    return float(pipeline.predict_proba(sim_df)[0, 1])
