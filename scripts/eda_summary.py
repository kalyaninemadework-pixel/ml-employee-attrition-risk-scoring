import pandas as pd
import numpy as np
from pathlib import Path

CSV = Path(r"C:\Users\Lenovo\.gemini\antigravity\scratch\ml-employee-attrition-risk-scoring\data\Employee_Attrition.csv")
df = pd.read_csv(CSV)

print("SHAPE:", df.shape)
print("NULLS:", int(df.isna().sum().sum()))
print("DUPLICATES:", int(df.duplicated().sum()))
print("ATTRITION COUNTS:", df["Attrition"].value_counts().to_dict(), "| Rate (%):", round(df["Attrition"].mean() * 100, 2))
print("CONSTANT COLUMNS:", [c for c in df.columns if df[c].nunique() <= 1])

print("\nDEPARTMENT ATTRITION:")
print(df.groupby("Department").agg(employees=("Attrition","count"), exits=("Attrition","sum"), attrition_pct=("Attrition", lambda s: s.mean()*100), avg_income=("MonthlyIncome","mean")).to_string())

print("\nJOB ROLE ATTRITION:")
print(df.groupby("JobRole").agg(employees=("Attrition","count"), exits=("Attrition","sum"), attrition_pct=("Attrition", lambda s: s.mean()*100), avg_income=("MonthlyIncome","mean")).sort_values("attrition_pct", ascending=False).to_string())

print("\nOVERTIME ATTRITION:")
print(df.groupby("OverTime").agg(employees=("Attrition","count"), exits=("Attrition","sum"), attrition_pct=("Attrition", lambda s: s.mean()*100)).to_string())

print("\nMARITAL STATUS ATTRITION:")
print(df.groupby("MaritalStatus").agg(employees=("Attrition","count"), exits=("Attrition","sum"), attrition_pct=("Attrition", lambda s: s.mean()*100)).to_string())

print("\nSTOCK OPTION LEVEL ATTRITION:")
print(df.groupby("StockOptionLevel").agg(employees=("Attrition","count"), exits=("Attrition","sum"), attrition_pct=("Attrition", lambda s: s.mean()*100)).to_string())

print("\nBUSINESS TRAVEL ATTRITION:")
print(df.groupby("BusinessTravel").agg(employees=("Attrition","count"), exits=("Attrition","sum"), attrition_pct=("Attrition", lambda s: s.mean()*100)).to_string())

print("\nJOB LEVEL ATTRITION:")
print(df.groupby("JobLevel").agg(employees=("Attrition","count"), exits=("Attrition","sum"), attrition_pct=("Attrition", lambda s: s.mean()*100)).to_string())
