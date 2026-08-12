import pandas as pd
from sklearn.linear_model import LinearRegression
import streamlit as st

st.set_page_config(page_title="Student Score Predictor", layout="centered")

st.title("🎓 Student Final Score Predictor")
st.write("Enter the student details below to predict the **Final Score** using the trained model.")
st.markdown("---")

df = pd.read_csv("Data/handle data/Cleaned_Students_Performance_Dataset.csv")

feature_cols = [
    "Midterm_Score", "Assignments_Avg",
    "Quizzes_Avg", "Participation_Score", "Projects_Score"
]

X = df[feature_cols]
y = df["Final_Score"]

model = LinearRegression()
model.fit(X, y)

st.subheader("📊 Input Features")

col1, col2 = st.columns(2)

with col1:
    midterm = st.number_input("Midterm Score", min_value=0.0, max_value=100.0, value=75.0, step=0.1)
    assignments = st.number_input("Assignments Average", min_value=0.0, max_value=100.0, value=80.0, step=0.1)
    quizzes = st.number_input("Quizzes Average", min_value=0.0, max_value=100.0, value=75.0, step=0.1)

with col2:
    participation = st.number_input("Participation Score", min_value=0.0, max_value=100.0, value=85.0, step=0.1)
    projects = st.number_input("Projects Score", min_value=0.0, max_value=100.0, value=80.0, step=0.1)

st.markdown("---")

if st.button("🔮 Predict Final Score", use_container_width=True):
    user_data = {
        "Midterm_Score": [midterm],
        "Assignments_Avg": [assignments],
        "Quizzes_Avg": [quizzes],
        "Participation_Score": [participation],
        "Projects_Score": [projects]
    }

    user_df = pd.DataFrame(user_data)

    predicted_score = model.predict(user_df)

    st.success(f"### 📈 Predicted Final Score: **{predicted_score[0]:.2f}**")
