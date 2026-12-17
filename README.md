# Machine Learning–Based Employee Attrition Prediction and Risk Scoring System

> **[Live Interactive Dashboard](https://ml-employee-attrition-risk-scoring-27mznacxgkwiyfqmsr9aps.streamlit.app)** | **[Project Walkthrough Video](https://youtube.com/shorts/obOEMTSbq5w?si=e6Rz_ttbuO_o2aEQ)** | **[Research Paper](reports/Research_Paper.md)**


End-to-end HR predictive analytics pipeline, model benchmark study, and interactive **Streamlit** decision-intelligence dashboard built on **1,470 employee records** (`16.12%` attrition rate).

## Key Results & Benchmarks
- **Model Selection (Stratified 80/20 Split, Class-Balanced):**
  - **Logistic Regression:** **0.810 ROC–AUC** | **63.83% Recall** | **0.462 F1** | 76.19% Accuracy
  - **Random Forest:** 0.795 ROC–AUC | 36.17% Recall | 0.415 F1 | 83.67% Accuracy
  - **Gradient Boosting:** 0.748 ROC–AUC | 44.68% Recall | 0.412 F1 | 79.59% Accuracy
- **Risk Calibration:** The `High Risk (>60%)` cohort (`326` employees, `22.18%` of staff) captures **70.46% of all historical exits (`167 / 237`, `51.23%` tier attrition)** vs. **3.19%** in `Low Risk (<30%)`.
- **Top Drivers:** `OverTime = Yes` (`30.53%` vs `10.44%`), `Sales Representative` (`39.76%`), `StockOptionLevel = 0` (`24.41%`), and `Travel_Frequently` (`24.91%`).
- **Interactive Capabilities:** Department/Role filters, customizable Risk Threshold sliders, Individual Employee Risk Profile with Reason Codes, and Live What-If Retention Simulator.

## Repository Structure
```text
ml-employee-attrition-risk-scoring/
├── app.py                          # Streamlit 5-tab ML risk scoring & What-If app
├── requirements.txt
├── data/
│   └── Employee_Attrition.csv
├── src/
│   ├── data_loader.py              # Validation & 5 HR engineered features
│   ├── ml_pipeline.py              # 3 class-balanced models, risk scoring & reason codes
│   └── charts.py                   # Risk distribution, ROC curves & explainability plots
├── scripts/
│   └── eda_summary.py              # CLI EDA & segmentation check
└── reports/
    ├── Research_Paper.md
    ├── Executive_Summary.md
    └── Short_Video_Script.md
```

## Quick Start
```bash
pip install -r requirements.txt
python scripts/eda_summary.py
streamlit run app.py
```
