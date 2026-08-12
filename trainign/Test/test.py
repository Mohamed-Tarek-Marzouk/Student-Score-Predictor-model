import pandas as pd
from sklearn.linear_model import LinearRegression


df = pd.read_csv("../../Data/handle data/Cleaned_Students_Performance_Dataset.csv")

feature_cols = ["Midterm_Score", "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score"]

X = df[feature_cols]
y = df["Final_Score"]

model = LinearRegression()
model.fit(X, y)

print("=== Model Training Done & Ready for User Input ===")
print("Please enter the student details below:\n")

midterm = float(input("Enter Midterm Score [0-100]: "))
assignments = float(input("Enter Assignments Average [0-100]: "))
quizzes = float(input("Enter Quizzes Average [0-100]: "))
participation = float(input("Enter Participation Score [0-100]: "))
projects = float(input("Enter Projects Score [0-100]: "))

user_data = {
    "Midterm_Score": [midterm],
    "Assignments_Avg": [assignments],
    "Quizzes_Avg": [quizzes],
    "Participation_Score": [participation],
    "Projects_Score": [projects]
}

user_df = pd.DataFrame(user_data)

predicted_score = model.predict(user_df)

print("\n========================================")
print(f"Predicted Final Score for this student is: {predicted_score[0]:.2f}")
print("========================================")
