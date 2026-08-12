import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("../Data/handle data/Cleaned_Students_Performance_Dataset.csv")

feature_cols = ["Midterm_Score", "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score"]

X = df[feature_cols]
y = df["Final_Score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print("--- Data Splitting Details ---")
print(f"Total rows in dataset: {len(df)}")
print(f"Training set rows (80%): {len(X_train)}")
print(f"Testing set rows (20%): {len(X_test)}")

print("\n--- Training the Model ---")
model = LinearRegression()
model.fit(X_train, y_train)
print("Model training completed successfully!")

predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("\n--- Model Evaluation Results ---")
print(f"R-squared Score (Accuracy Measure): {r2:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
