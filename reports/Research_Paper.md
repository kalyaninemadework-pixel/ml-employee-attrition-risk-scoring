# Machine Learning–Based Employee Attrition Prediction and Risk Scoring System

**Author:** Kalyani Gajanan Nemade (Data Analyst Intern, Unified Mentor Pvt. Ltd.)  
**Dataset:** Palo Alto Networks HR Employee Attrition Ledger (`N = 1,470` employees, `31` raw features, `16.12%` attrition rate)  

---

## Abstract
Unanticipated resignations—particularly among high-performing or client-facing talent—impose steep replacement costs and operational disruption. Analyzing **1,470 employee records** (`237` exits; **16.12% attrition rate**), this study builds an end-to-end machine learning attrition prediction and risk-scoring platform for Palo Alto Networks. We engineer five HR domain features (`Income_to_Experience_Ratio`, `Promotion_Delay_Ratio`, `Promotion_Stagnation_Flag`, `Engagement_Composite_Score`, `Workload_Stress_Flag`) and benchmark three class-balanced classifiers (`Logistic Regression`, `Random Forest`, and `Gradient Boosting`) on a stratified 80/20 split. **Balanced Logistic Regression achieves the highest ranking power (`ROC-AUC = 0.810`) and highest attrition recall (`63.83%`)**, outperforming Random Forest (`0.795 AUC`, `36.17% recall`) and Gradient Boosting (`0.748 AUC`, `44.68% recall`) on minority-class detection. Using probability cutoffs (`<30%` Low, `30–60%` Medium, `>60%` High Risk), the **High-Risk tier (`326` employees, `22.18%` of workforce)** captures **70.46% of all historical exits (`167 / 237`, `51.23%` tier attrition rate)** versus **3.19%** in the Low-Risk tier (`753` employees).

---

## 1. Introduction & Problem Statement
Standard HR reporting reacts *after* resignations occur via counter-offers. Palo Alto Networks requires:
1. Predictive attrition probabilities (`0–1`) and clear `Low / Medium / High` risk tiers.
2. Accurate detection of the minority attrition class (`16.12%`) without hiding behind raw accuracy.
3. Explainable individual reason codes and interactive what-if retention simulation for HR leaders.

---

## 2. Data Validation & Feature Engineering
Audit of `Employee_Attrition.csv` confirmed **1,470 rows**, **31 columns**, **0 missing values**, and **0 duplicates**. We assigned deterministic IDs (`EMP-0001`–`EMP-1470`) and engineered:
- **Income-to-Experience Ratio:** `MonthlyIncome / (TotalWorkingYears + 1)`
- **Promotion Delay & Stagnation:** `YearsSinceLastPromotion / (YearsAtCompany + 1)` and binary flag `YearsSinceLastPromotion >= 4`
- **Engagement Composite Score:** Mean of `EnvironmentSatisfaction`, `JobSatisfaction`, `RelationshipSatisfaction`, `JobInvolvement`, and `WorkLifeBalance`
- **Workload Stress Flag:** `OverTime == 'Yes'` paired with `WorkLifeBalance <= 2` or `BusinessTravel == 'Travel_Frequently'`

---

## 3. Exploratory Attrition Drivers
| Risk Segment | Employees | Attrition Rate (%) | Risk Multiplier |
|---|---:|---:|---:|
| **OverTime = Yes** vs No | 416 vs 1,054 | **30.53%** vs 10.44% | **2.93x** |
| **JobRole: Sales Representative** vs Research Director | 83 vs 80 | **39.76%** vs 2.50% | **15.90x** |
| **StockOptionLevel = 0** vs Level 2 | 631 vs 158 | **24.41%** vs 7.59% | **3.22x** |
| **BusinessTravel: Frequently** vs Non-Travel | 277 vs 150 | **24.91%** vs 8.00% | **3.11x** |
| **MaritalStatus: Single** vs Divorced | 470 vs 327 | **25.53%** vs 10.09% | **2.53x** |
| **Department: Sales** vs R&D | 446 vs 961 | **20.63%** vs 13.84% | **1.49x** |

---

## 4. Model Benchmark & Risk Calibration

### 4.1 Stratified Test-Set Evaluation (20% Holdout)
| Model (Class-Balanced) | Accuracy | Precision | Recall | F1-Score | ROC–AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 76.19% | 36.14% | **63.83%** | **0.462** | **0.810** |
| Random Forest | **83.67%** | **48.57%** | 36.17% | 0.415 | 0.795 |
| Gradient Boosting | 79.59% | 38.18% | 44.68% | 0.412 | 0.748 |

**Key Modeling Finding:** Raw accuracy favors `Random Forest` (`83.67%`) due to the `83.88%` majority class, yet it misses **63.83%** of actual leavers (`36.17%` recall). Regularized **Logistic Regression (`C = 0.5`, `class_weight="balanced"`)** achieves the highest **ROC–AUC (`0.810`)**, **F1 (`0.462`)**, and **Recall (`63.83%`)** while providing direct signed coefficients for HR explainability.

### 4.2 Risk Tier Calibration (Logistic Regression)
| Risk Tier | Cutoff | Employees | Historical Exits | Actual Tier Attrition (%) |
|---|---|---:|---:|---:|
| **High Risk** | `> 60%` | 326 | 167 | **51.23%** |
| Medium Risk | `30%–60%` | 391 | 46 | 11.76% |
| Low Risk | `< 30%` | 753 | 24 | **3.19%** |

The **High-Risk tier** concentrates **70.46% of total company exits (`167 / 237`)** into just **22.18% of headcount**.

### 4.3 Top Predictive Drivers (Signed Logistic Coefficients)
- **Risk-Increasing (+):** `JobRole_Laboratory Technician` (`+1.05`), `JobRole_Sales Representative` (`+0.86`), `BusinessTravel_Travel_Frequently` (`+0.80`), `OverTime_Yes` (`+0.78`), `EducationField_Human Resources` (`+0.58`).
- **Retention-Protective (−):** `JobRole_Research Director` (`-1.04`), `BusinessTravel_Non-Travel` (`-0.92`), `OverTime_No` (`-0.78`), `MonthlyIncome` (`-0.58`).

---

## 5. Strategic HR Recommendations
1. **Target Overtime Burnout Immediately:** Employees working overtime exit at **30.53%** (nearly 3x higher). Rebalance shift loads and cap travel for `Sales Representatives` (`39.76%` attrition) and `Laboratory Technicians` (`23.94%`).
2. **Expand Entry-Level Equity & Career Pathing:** `JobLevel 1` (`26.34%` exit) and `StockOptionLevel 0` (`24.41%` exit) show acute vulnerability; introduce milestone-based equity grants at 12 months.
3. **Operationalize Monthly Risk Scoring & What-If Interventions:** Deploy the Streamlit **High-Risk Watchlist (`>60%`)** in monthly HRBP reviews so managers test overtime reduction or pay adjustments before resignations occur.

---

## 6. Conclusion
Combining domain-engineered HR indicators, class-balanced machine learning (`0.810 ROC-AUC`), transparent reason codes, and interactive what-if simulation transforms attrition management from late counter-offers into proactive retention intelligence.
