import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("../../Data/handle data/Cleaned_Students_Performance_Dataset.csv")


exclude_cols = [
    "Final_Score", "Total_Score", "Grade", "Student_ID",
    "First_Name", "Last_Name", "Email",
    "Gender", "Department", "Extracurricular_Activities",
    "Internet_Access_at_Home", "Parent_Education_Level", "Family_Income_Level"
]
feature_cols = [col for col in df.columns if col not in exclude_cols]

X = df[feature_cols]
y = df["Final_Score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

importances = model.coef_
feature_importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance (%)': importances * 100
})

feature_importance_df = feature_importance_df.sort_values(by='Importance (%)', ascending=False).reset_index(drop=True)

print("\n--- Feature Importance Results ---")
print(feature_importance_df.to_string(index=False, formatters={'Importance (%)': '{:,.2f}%'.format}))
