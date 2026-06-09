import streamlit as st
import joblib
import pandas as pd

# Load Model and Encoder
model = joblib.load("score_model.pkl")
team_encoder = joblib.load("team_encoder.pkl")

# Page Config
st.set_page_config(
    page_title="IPL Analytics & Prediction Hub",
    page_icon="🏏"
)

# Title
st.title("🏏 IPL Analytics & Prediction Hub")
st.markdown("Predict the final IPL score using Machine Learning")

# Sidebar
st.sidebar.title("About Project")

st.sidebar.info("""
IPL Score Prediction using Machine Learning

Model: Decision Tree Regressor
Dataset: IPL Ball-by-Ball Dataset

Developed for College Project
""")

# Teams List
teams = list(team_encoder.classes_)

# Team Selection
batting_team = st.selectbox(
    "Select Batting Team",
    teams
)

bowling_team = st.selectbox(
    "Select Bowling Team",
    teams
)

# Validation
if batting_team == bowling_team:
    st.error("❌ Batting Team and Bowling Team cannot be the same.")
    st.stop()

# Match Situation
st.subheader("🏏 Match Situation")

current_score = st.number_input(
    "Current Score",
    min_value=0,
    max_value=300,
    value=80
)

current_wickets = st.slider(
    "Current Wickets",
    0,
    10,
    2
)

overs = st.number_input(
    "Overs Completed",
    min_value=5,
    max_value=19,
    value=10
)

balls = st.selectbox(
    "Balls",
    [0, 1, 2, 3, 4, 5]
)

# Same format as training data
over_ball = overs + (balls / 10)

runs_last_5 = st.number_input(
    "Runs in Last 5 Overs",
    min_value=0,
    max_value=100,
    value=40
)

wickets_last_5 = st.slider(
    "Wickets in Last 5 Overs",
    0,
    5,
    1
)

# Prediction
if st.button("Predict Final Score"):

    batting_team_enc = team_encoder.transform([batting_team])[0]
    bowling_team_enc = team_encoder.transform([bowling_team])[0]

    input_df = pd.DataFrame({
        "batting_team": [batting_team_enc],
        "bowling_team": [bowling_team_enc],
        "current_score": [current_score],
        "current_wickets": [current_wickets],
        "over_ball": [over_ball],
        "runs_last_5": [runs_last_5],
        "wickets_last_5": [wickets_last_5]
    })

    prediction = model.predict(input_df)

    st.success(
        f"🏏 Predicted Final Score: {int(prediction[0])}"
    )

# Footer
st.markdown("---")
st.markdown("Developed by Malleboina Prasad")