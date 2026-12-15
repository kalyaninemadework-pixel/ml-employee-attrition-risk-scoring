# Executive Summary: ML-Based Employee Attrition & Risk Scoring System

**Prepared by:** Kalyani Gajanan Nemade, Data Analyst Intern (Unified Mentor Pvt. Ltd.)  
**Target Organization:** Palo Alto Networks HR Leadership | `1,470` Employees | `16.12%` Baseline Attrition

---

## Headline Takeaways
- **High-Accuracy Minority Detection:** Balanced **Logistic Regression** achieved **0.810 ROC–AUC** and **63.83% Attrition Recall** (outperforming Random Forest's 36.17% recall and Gradient Boosting's 44.68% recall).
- **70.5% of Exits Captured in Top 22% Risk Tier:** Scoring employees into `Low (<30%)`, `Medium (30–60%)`, and `High (>60%)` tiers isolates **326 High-Risk employees** accounting for **167 of 237 exits (51.23% attrition)** versus just **3.19%** in Low Risk.
- **Top 3 Structural Drivers of Exit:**
  1. **OverTime (`30.53%` vs `10.44%`):** Nearly **3x higher** resignation rate.
  2. **Role Vulnerability:** `Sales Representatives` (**39.76%**) and `Lab Technicians` (**23.94%**) drive disproportionate turnover.
  3. **Lack of Equity (`StockOptionLevel = 0`):** **24.41%** attrition vs **7.59%** at `Level 2`.

---

## Immediate HR Action Plan
| Priority | Cohort | Empirical Risk | Action |
|---|---|---|---|
| **P0** | High-Risk Tier (`>60%` prob, `OverTime = Yes`) | 51.23% exit rate | Mandatory HRBP check-in + workload/overtime rebalance |
| **P1** | `Sales Representatives` & `Lab Technicians` | 39.76% & 23.94% exit | Entry-level compensation review & structured promotion paths |
| **P1** | Zero-Equity Employees (`StockOptionLevel = 0`) | 24.41% exit rate | Introduce 1-year retention stock grants |
| **P2** | Frequent Business Travelers | 24.91% exit rate | Travel rotation & hybrid work flexibility |
