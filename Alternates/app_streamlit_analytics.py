from pathlib import Path
import random
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ipl_utils import (
    DEFAULT_CSV_PATH,
    DEFAULT_TEAMS,
    MODEL_BP_PATH,
    MODEL_WP_PATH,
    build_match_row,
    canonicalize_dataframe,
    compute_inference_context,
    extract_feature_importances,
    infer_bat_bowl_teams,
    predict_target_runs,
)

st.set_page_config(page_title="IPL Predictor — Analytics", layout="wide")


@st.cache_resource
def load_models(bp_path=str(MODEL_BP_PATH), wp_path=str(MODEL_WP_PATH)):
    if not Path(bp_path).exists() or not Path(wp_path).exists():
        raise FileNotFoundError(f"Missing model files: {bp_path} or {wp_path}. Run ipl.py first.")
    return joblib.load(bp_path), joblib.load(wp_path)


@st.cache_data
def load_context(csv_path=str(DEFAULT_CSV_PATH)):
    p = Path(csv_path)
    if not p.exists():
        return compute_inference_context(None)
    try:
        df = canonicalize_dataframe(pd.read_csv(p))
        return compute_inference_context(df)
    except Exception:
        return compute_inference_context(None)


def monte_carlo_simulate(best_pipeline, winner_pipeline, base_match, n=500, noise_level=0.02):
    base = base_match.copy()
    rows = []
    for _ in range(n):
        r = base.copy()
        for k in ["team1_win_ratio", "team2_win_ratio"]:
            val = float(r.get(k, 0.5))
            r[k] = min(1.0, max(0.0, val + np.random.normal(scale=noise_level * max(0.05, val))))
        r["win_ratio_diff"] = r["team1_win_ratio"] - r["team2_win_ratio"]

        if random.random() < 0.12:
            r["toss_decision"] = "bat" if r.get("toss_decision", "field") == "field" else "field"
        if random.random() < 0.05:
            r["toss_winner"] = r["team2"] if r.get("toss_winner") == r["team1"] else r["team1"]

        bf, bw = infer_bat_bowl_teams(r["team1"], r["team2"], r["toss_winner"], r["toss_decision"])
        r["bat_first_team"] = bf
        r["bowl_first_team"] = bw
        rows.append(r)

    df_sim = pd.DataFrame(rows)
    target_preds = predict_target_runs(best_pipeline, df_sim)
    wp = winner_pipeline.predict_proba(df_sim)
    wp_choice = winner_pipeline.predict(df_sim)

    targets = [int(round(float(x))) for x in target_preds]
    winners_choices = [int(v) for v in wp_choice]
    team1 = base["team1"]
    team2 = base["team2"]
    cnt_team1 = int(sum(1 for v in winners_choices if v == 1))
    cnt_team2 = len(winners_choices) - cnt_team1

    a = np.array(targets, dtype=float)
    target_stats = {
        "count": int(a.size),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "std": float(np.std(a, ddof=0)),
        "p5": float(np.percentile(a, 5)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
    }
    return {
        "targets": targets,
        "winner_counts": {team1: cnt_team1, team2: cnt_team2},
        "winner_mean_prob_team1": float(np.mean([p[1] for p in wp])),
        "stats": {"target": target_stats},
        "feature_importances": extract_feature_importances(winner_pipeline, top_n=15),
    }


st.title("IPL Predictor — Visual Analytics")

try:
    best_pipeline, winner_pipeline = load_models()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

ctx = load_context()
teams = ctx["teams"] or list(DEFAULT_TEAMS)

with st.sidebar:
    st.header("Match settings")
    team1 = st.selectbox("Team 1", teams, index=teams.index("Mumbai Indians") if "Mumbai Indians" in teams else 0)
    team2 = st.selectbox("Team 2", teams, index=teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else (1 if len(teams) > 1 else 0))
    venue = st.text_input("Venue", "Wankhede Stadium")
    city = st.text_input("City", ctx["venue_to_city"].get(venue, "Unknown"))
    toss_winner = st.selectbox("Toss Winner", [team1, team2] if team1 != team2 else [team1])
    toss_decision = st.selectbox("Toss Decision", ["field", "bat"])
    season = st.number_input("Season", min_value=2008, max_value=2050, value=2024)
    month = st.slider("Month", 1, 12, 4)
    n_sim = st.slider("Monte-Carlo simulations", min_value=50, max_value=2000, value=500, step=50)
    noise_level = st.slider("Simulation noise", 0.0, 0.2, 0.02, 0.01)
    run_button = st.button("Predict & Simulate")

same_teams = team1 == team2
if same_teams:
    st.warning("Please select two different teams.")

base_match = build_match_row(
    team1,
    team2,
    venue,
    city=city,
    season=season,
    month=month,
    toss_winner=toss_winner,
    toss_decision=toss_decision,
    context=ctx,
)

if st.button("Quick predict (single)") and not same_teams:
    df = pd.DataFrame([base_match])
    pred_target = float(predict_target_runs(best_pipeline, df)[0])
    proba = winner_pipeline.predict_proba(df)[0]
    winner_flag = int(winner_pipeline.predict(df)[0])
    predicted_winner = team1 if winner_flag == 1 else team2
    st.metric("Predicted target (runs)", int(round(pred_target)))
    st.write(f"Predicted winner: **{predicted_winner}**")
    st.write(f"Win probability — {team1}: {proba[1]*100:.1f}%, {team2}: {proba[0]*100:.1f}%")

st.markdown("---")

if run_button and not same_teams:
    with st.spinner(f"Running {n_sim} simulations..."):
        sim = monte_carlo_simulate(best_pipeline, winner_pipeline, base_match, n=n_sim, noise_level=noise_level)

    df = pd.DataFrame([base_match])
    pred_target = float(predict_target_runs(best_pipeline, df)[0])
    proba = winner_pipeline.predict_proba(df)[0]
    winner_flag = int(winner_pipeline.predict(df)[0])
    predicted_winner = team1 if winner_flag == 1 else team2

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Single-point prediction")
        st.write(f"**Predicted target:** {int(round(pred_target))} runs")
        st.write(f"**Predicted winner:** {predicted_winner}")
        st.write(f"**Win probability:** {team1}: {proba[1]*100:.1f}%, {team2}: {proba[0]*100:.1f}%")
        tstats = sim["stats"]["target"]
        st.write(
            {
                "target_mean": round(tstats["mean"], 1),
                "target_median": round(tstats["median"], 1),
                "target_std": round(tstats["std"], 1),
            }
        )
    with col2:
        st.subheader("Win % (sim)")
        counts = sim["winner_counts"]
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=[team1, team2],
                    values=[counts[team1], counts[team2]],
                    hole=0.5,
                    sort=False,
                    marker=dict(colors=["#0d6efd", "#198754"]),
                )
            ]
        )
        fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), showlegend=True)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Target Runs Distribution (simulations)")
    fig_t = px.histogram(pd.DataFrame({"target": sim["targets"]}), x="target", nbins=30, title="Predicted Target (runs)")
    fig_t.update_layout(margin=dict(t=40, b=20))
    st.plotly_chart(fig_t, width="stretch")

    st.subheader("Winner Classifier Feature Importances")
    if sim["feature_importances"]:
        df_fi = pd.DataFrame(sim["feature_importances"])
        total_imp = df_fi["importance"].sum()
        df_fi["importance_pct"] = df_fi["importance"] / total_imp * 100 if total_imp > 0 else 0
        fig_f = px.bar(df_fi.iloc[::-1], x="importance_pct", y="feature", orientation="h", height=400, title="Top features")
        fig_f.update_layout(margin=dict(t=40, b=20))
        st.plotly_chart(fig_f, width="stretch")
    else:
        st.info("Feature importances not available for this pipeline.")

    st.success("Simulation complete.")
elif not run_button:
    st.info("Fill the settings in the sidebar and click **Predict & Simulate** to run Monte-Carlo and see visual analytics.")
