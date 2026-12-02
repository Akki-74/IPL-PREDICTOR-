import html
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from flask import Flask, request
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

app = Flask(__name__)

best_pipeline = joblib.load(MODEL_BP_PATH)
winner_pipeline = joblib.load(MODEL_WP_PATH)
raw_df = canonicalize_dataframe(pd.read_csv(DEFAULT_CSV_PATH)) if DEFAULT_CSV_PATH.exists() else None
ctx = compute_inference_context(raw_df)

FORM = """
<h1>IPL Predictor</h1>
<form method='post'>
Team 1: <input name='team1' value='Mumbai Indians'><br>
Team 2: <input name='team2' value='Chennai Super Kings'><br>
Venue: <input name='venue' value='Wankhede Stadium'><br>
City: <input name='city' value='Mumbai'><br>
Toss winner: <input name='toss_winner' value='Mumbai Indians'><br>
Toss decision:
<select name="toss_decision">
    <option value="field">Field</option>
    <option value="bat">Bat</option>
</select><br><br>
<input type='submit' value='Predict'>
</form>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        team1 = request.form.get("team1", "Mumbai Indians")
        team2 = request.form.get("team2", "Chennai Super Kings")
        venue = request.form.get("venue", "Wankhede Stadium")
        city = request.form.get("city", "")
        toss_winner = request.form.get("toss_winner", team1)
        toss_decision = request.form.get("toss_decision", "field")

        match = build_match_row(
            team1,
            team2,
            venue,
            city=city or None,
            toss_winner=toss_winner,
            toss_decision=toss_decision,
            context=ctx,
        )
        df = pd.DataFrame([match])
        pred_target = float(predict_target_runs(best_pipeline, df)[0])
        proba = winner_pipeline.predict_proba(df)[0]
        winner_flag = int(winner_pipeline.predict(df)[0])
        winner = match["team1"] if winner_flag == 1 else match["team2"]

        return f"""
        <h2>Prediction Result</h2>
        <p>Target Score: {int(round(pred_target))} runs</p>
        <p>Predicted Winner: {html.escape(winner)}</p>
        <p>Win Probability:</p>
        <p>{html.escape(match['team1'])}: {proba[1]*100:.1f}%</p>
        <p>{html.escape(match['team2'])}: {proba[0]*100:.1f}%</p>
        <br><a href='/'>Back</a>
        """

    return FORM


if __name__ == "__main__":
    app.run(debug=False)
