from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd

from ipl_utils import (
    DEFAULT_CSV_PATH,
    MODEL_BP_PATH,
    MODEL_WP_PATH,
    build_match_row,
    canonicalize_dataframe,
    compute_inference_context,
    predict_target_runs,
)

best_pipeline = joblib.load(MODEL_BP_PATH)
winner_pipeline = joblib.load(MODEL_WP_PATH)
raw_df = canonicalize_dataframe(pd.read_csv(DEFAULT_CSV_PATH)) if DEFAULT_CSV_PATH.exists() else None
ctx = compute_inference_context(raw_df)


def predict(match):
    df = pd.DataFrame([match])
    pred_target = float(predict_target_runs(best_pipeline, df)[0])
    proba = winner_pipeline.predict_proba(df)[0]
    winner_flag = int(winner_pipeline.predict(df)[0])

    team1 = match["team1"]
    team2 = match["team2"]
    predicted_winner = team1 if winner_flag == 1 else team2

    print("\n----- MATCH PREDICTION -----")
    print(f"Match: {team1} vs {team2}")
    print(f"Venue: {match['venue']} ({match['city']})")
    print(f"Predicted Target Score: {int(round(pred_target))} runs")
    print(f"Predicted Winner: {predicted_winner}")
    print("\nWin Probability:")
    print(f"{team1}: {proba[1]*100:.1f}%")
    print(f"{team2}: {proba[0]*100:.1f}%")
    print("------------------------------\n")


if __name__ == "__main__":
    print("IPL MATCH PREDICTOR - CLI MODE")
    t1 = input("Enter Team 1: ").strip() or "Mumbai Indians"
    t2 = input("Enter Team 2: ").strip() or "Chennai Super Kings"
    venue = input("Enter Venue: ").strip() or "Wankhede Stadium"
    city = input("Enter City (optional, auto-detected if blank): ").strip() or None
    toss_winner = input(f"Toss Winner (default {t1}): ").strip() or t1
    toss_decision = input("Toss Decision (bat/field): ").strip() or "field"

    match_data = build_match_row(
        t1,
        t2,
        venue,
        city=city,
        toss_winner=toss_winner,
        toss_decision=toss_decision,
        context=ctx,
    )
    predict(match_data)
