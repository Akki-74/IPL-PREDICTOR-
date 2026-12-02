from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd
import streamlit as st

from ipl_utils import (
    DEFAULT_CSV_PATH,
    MODEL_BP_PATH,
    MODEL_WP_PATH,
    build_match_row,
    canonicalize_dataframe,
    compute_inference_context,
    predict_target_runs,
)

st.set_page_config(page_title="IPL Predictor", layout="centered")

best_pipeline = joblib.load(MODEL_BP_PATH)
winner_pipeline = joblib.load(MODEL_WP_PATH)
raw_df = canonicalize_dataframe(pd.read_csv(DEFAULT_CSV_PATH)) if DEFAULT_CSV_PATH.exists() else None
ctx = compute_inference_context(raw_df)

st.title("IPL Match Predictor")

team1 = st.text_input("Team 1", "Mumbai Indians")
team2 = st.text_input("Team 2", "Chennai Super Kings")
venue = st.text_input("Venue", "Wankhede Stadium")
city = st.text_input("City", "Mumbai")
toss_winner = st.selectbox("Toss Winner", [team1, team2] if team1 != team2 else [team1])
toss_decision = st.selectbox("Toss Decision", ["bat", "field"])

if st.button("Predict"):
    if team1.strip() == team2.strip():
        st.error("Team 1 and Team 2 must be different.")
    else:
        match = build_match_row(
            team1,
            team2,
            venue,
            city=city,
            toss_winner=toss_winner,
            toss_decision=toss_decision,
            context=ctx,
        )
        df = pd.DataFrame([match])
        pred_target = float(predict_target_runs(best_pipeline, df)[0])
        proba = winner_pipeline.predict_proba(df)[0]
        winner_flag = int(winner_pipeline.predict(df)[0])
        predicted_winner = match["team1"] if winner_flag == 1 else match["team2"]

        st.subheader("Predicted Target Score")
        st.write(f"**{int(round(pred_target))} runs**")

        st.subheader("Predicted Winner")
        st.write(f"**{predicted_winner}**")

        st.subheader("Win Probability")
        st.write(f"{match['team1']}: **{proba[1]*100:.1f}%**")
        st.write(f"{match['team2']}: **{proba[0]*100:.1f}%**")
