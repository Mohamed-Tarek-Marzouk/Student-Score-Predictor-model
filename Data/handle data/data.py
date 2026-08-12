import pandas as pd
import numpy  as np

df = pd.read_csv("Students Performance Dataset.csv")

print("--- Initial Data Check ---")
print(f"Rows before cleaning: {len(df)}")

df = df.drop_duplicates(subset=["Student_ID"])

numeric_cols = [
    "Attendance (%)", "Midterm_Score", "Final_Score", "Assignments_Avg",
    "Quizzes_Avg", "Participation_Score", "Projects_Score", "Total_Score",
    "Study_Hours_per_Week", "Sleep_Hours_per_Night", "Age", "Stress_Level (1-10)"
]

for col in numeric_cols:
    if col in df.columns:
        mean_value = df[col].mean()
        df[col] = df[col].fillna(mean_value)

text_cols = [
    "First_Name", "Last_Name", "Email", "Gender", "Department",
    "Grade", "Extracurricular_Activities", "Internet_Access_at_Home",
    "Parent_Education_Level", "Family_Income_Level"
]
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].fillna("Unknown")



score_cols = [
    "Attendance (%)", "Midterm_Score", "Final_Score",
    "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score"
]
for col in score_cols:
    if col in df.columns:
        df.loc[df[col] > 100, col] = 100
        df.loc[df[col] < 0, col] = 0

if "Sleep_Hours_per_Night" in df.columns:
    df.loc[df["Sleep_Hours_per_Night"] > 24, "Sleep_Hours_per_Night"] = 8
    df.loc[df["Sleep_Hours_per_Night"] < 0, "Sleep_Hours_per_Night"] = 0

if "Total_Score" in df.columns:
    df.loc[df["Total_Score"] > 100, "Total_Score"] = 100
    df.loc[df["Total_Score"] < 0, "Total_Score"] = 0

print("\n--- Data Check After Cleaning ---")
print(f"Rows after cleaning: {len(df)}")
print(f"Total missing values left: {df.isnull().sum().sum()}")

df.to_csv("Cleaned_Students_Performance_Dataset.csv", index=False)
print("\nCleaned file saved successfully as: Cleaned_Students_Performance_Dataset.csv")