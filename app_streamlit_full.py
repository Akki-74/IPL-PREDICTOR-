import json
from pathlib import Path
import random
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit as st

from ipl_utils import (
    DEFAULT_CSV_PATH,
    DEFAULT_TEAMS,
    MODEL_BP_PATH,
    MODEL_RESULTS_PATH,
    MODEL_WP_PATH,
    REGRESSION_CAT_COLS,
    REGRESSION_NUM_COLS,
    build_causal_dataset,
    build_match_row,
    canonicalize_dataframe,
    compute_inference_context,
    extract_feature_importances,
    infer_bat_bowl_teams,
    is_home_match,
    predict_target_runs,
)

st.set_page_config(page_title="IPL Predictor + Analytics", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource
def load_models(bp_path=str(MODEL_BP_PATH), wp_path=str(MODEL_WP_PATH)):
    bp = None
    wp = None
    if Path(bp_path).exists() and Path(wp_path).exists():
        bp = joblib.load(bp_path)
        wp = joblib.load(wp_path)
    return bp, wp


@st.cache_data
def load_csv(path_or_buffer):
    df = pd.read_csv(path_or_buffer)
    df = canonicalize_dataframe(df)
    if "date" in df.columns:
        try:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["year"] = df["date"].dt.year
            df["month"] = df["date"].dt.month
        except Exception:
            pass
    return df


def monte_carlo_simulate(best_pipeline, winner_pipeline, base_match, n=500, noise_level=0.02):
    """Run perturbed pre-match scenarios to quantify score and winner uncertainty."""
    base = base_match.copy()
    rows = []
    for _ in range(n):
        r = base.copy()
        for k in ["team1_win_ratio", "team2_win_ratio"]:
            val = float(r.get(k, 0.5))
            noisy = min(1.0, max(0.0, val + np.random.normal(scale=noise_level * max(0.05, val))))
            r[k] = noisy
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

    try:
        wp = winner_pipeline.predict_proba(df_sim)
        wp_choice = winner_pipeline.predict(df_sim)
    except Exception:
        wp = np.array([winner_pipeline.predict_proba(pd.DataFrame([row]))[0] for _, row in df_sim.iterrows()])
        wp_choice = np.array([winner_pipeline.predict(pd.DataFrame([row]))[0] for _, row in df_sim.iterrows()])

    targets = [int(round(float(x))) for x in target_preds]
    winners_choices = [int(v) for v in wp_choice]
    team1 = base["team1"]
    team2 = base["team2"]
    cnt_team1 = int(sum(1 for v in winners_choices if v == 1))
    cnt_team2 = len(winners_choices) - cnt_team1

    def stats_arr(arr):
        a = np.array(arr, dtype=float)
        return {
            "count": int(a.size),
            "mean": float(np.mean(a)) if a.size else None,
            "median": float(np.median(a)) if a.size else None,
            "std": float(np.std(a, ddof=0)) if a.size else None,
            "p5": float(np.percentile(a, 5)) if a.size else None,
            "p25": float(np.percentile(a, 25)) if a.size else None,
            "p75": float(np.percentile(a, 75)) if a.size else None,
            "p95": float(np.percentile(a, 95)) if a.size else None,
        }

    return {
        "targets": targets,
        "winner_counts": {team1: cnt_team1, team2: cnt_team2},
        "winner_mean_prob_team1": float(np.mean([p[1] for p in wp])),
        "stats": {"target_runs": stats_arr(targets)},
        "winner_feature_importances": extract_feature_importances(winner_pipeline, top_n=15),
        "target_feature_importances": extract_feature_importances(best_pipeline, top_n=15),
    }


def plot_distribution_with_box(title, arr, label="value", trim_pct=(5, 95), nbins=None):
    """Return a Plotly figure with a trimmed histogram (top) and full boxplot (bottom)."""
    a = np.array(arr, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        fig = go.Figure()
        fig.update_layout(title=f"{title} (no data)", margin=dict(t=30, b=20))
        return fig

    p_low, p_high = np.percentile(a, trim_pct)
    trimmed = a[(a >= p_low) & (a <= p_high)]
    trimmed_count = trimmed.size
    outliers_low = int(np.sum(a < p_low))
    outliers_high = int(np.sum(a > p_high))
    outliers_total = outliers_low + outliers_high

    if nbins is None:
        q75, q25 = np.percentile(a, [75, 25])
        iqr = q75 - q25
        n = max(1, len(a))
        if iqr == 0:
            nbins = int(np.sqrt(n))
        else:
            bw = 2 * iqr * (n ** (-1 / 3))
            nbins = int(np.sqrt(n)) if bw <= 0 else max(6, int(np.ceil((a.max() - a.min()) / bw)))
    nbins = max(6, int(nbins))

    mean_all = float(np.mean(a))
    median_all = float(np.median(a))

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.78, 0.22],
        vertical_spacing=0.02,
        specs=[[{"type": "xy"}], [{"type": "xy"}]],
    )
    fig.add_trace(go.Histogram(x=trimmed, nbinsx=nbins, name="Trimmed data", marker_color="#6fb3ff", opacity=0.9), row=1, col=1)
    fig.add_trace(
        go.Histogram(x=a, nbinsx=nbins, name="Full data (outline)", marker_color="rgba(0,0,0,0)", opacity=0, showlegend=False),
        row=1,
        col=1,
    )
    fig.add_vline(x=mean_all, line=dict(color="orange", width=2, dash="dash"), row=1, col=1)
    fig.add_vline(x=median_all, line=dict(color="limegreen", width=2, dash="dot"), row=1, col=1)
    fig.add_annotation(
        x=mean_all, y=0.95, xref="x domain", yref="paper", text=f"mean: {mean_all:.1f}", showarrow=False, font=dict(color="orange"), row=1, col=1
    )
    fig.add_annotation(
        x=median_all, y=0.90, xref="x domain", yref="paper", text=f"median: {median_all:.1f}", showarrow=False, font=dict(color="limegreen"), row=1, col=1
    )
    fig.add_trace(go.Box(x=a, name="Box (full)", boxpoints="outliers", marker_color="#6fb3ff"), row=2, col=1)

    fig.update_xaxes(title_text=label, row=2, col=1)
    fig.update_yaxes(title_text="count", row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=1)
    fig.update_layout(
        title=title,
        bargap=0.02,
        margin=dict(t=40, b=30, l=50, r=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x",
        height=420,
    )
    txt = (
        f"Showing {trim_pct[0]}-{trim_pct[1]} percentile ({trimmed_count} points). "
        f"{outliers_total} clipped ({outliers_low} below, {outliers_high} above)."
        if outliers_total > 0
        else f"Showing full data ({a.size} points)."
    )
    fig.add_annotation(
        x=0.01, y=0.98, xref="paper", yref="paper", text=txt, showarrow=False, align="left", bgcolor="rgba(0,0,0,0.4)", font=dict(size=11, color="white")
    )
    return fig


# ----------------------------
# Sidebar controls & loading
# ----------------------------
st.sidebar.title("Controls")
tab = st.sidebar.radio("Mode", ["Predict & Simulate", "Analytics Dashboard"])
uploaded = st.sidebar.file_uploader("Upload IPL CSV (optional)", type=["csv"])
if uploaded:
    st.sidebar.success("Using uploaded CSV")

df = None
if uploaded:
    try:
        df = load_csv(uploaded)
    except Exception as e:
        st.sidebar.error(f"Failed to parse uploaded CSV: {e}")
elif DEFAULT_CSV_PATH.exists():
    try:
        df = load_csv(str(DEFAULT_CSV_PATH))
    except Exception as e:
        st.sidebar.error(f"Failed to load {DEFAULT_CSV_PATH.name}: {e}")
else:
    st.sidebar.info("No IPL CSV found in working dir. Upload one for analytics.")

best_pipeline, winner_pipeline = load_models()
if best_pipeline is None or winner_pipeline is None:
    st.sidebar.warning("Model files not found (best_pipeline.joblib / winner_pipeline.joblib). Prediction features disabled.")

context = compute_inference_context(df)
team_list = context["teams"] or list(DEFAULT_TEAMS)
venue_list = context["venues"]

# ----------------------------
# Mode A: Predict & Simulate
# ----------------------------
if tab == "Predict & Simulate":
    st.header("Predict & Simulate")
    st.markdown("Enter pre-match details to get a leak-free target score prediction, calibrated win probabilities, and Monte Carlo simulations.")

    col1, col2 = st.columns([2, 1])
    with col1:
        team1 = st.selectbox("Team 1", team_list, index=team_list.index("Mumbai Indians") if "Mumbai Indians" in team_list else 0)
        default_t2_idx = team_list.index("Chennai Super Kings") if "Chennai Super Kings" in team_list else (1 if len(team_list) > 1 else 0)
        team2 = st.selectbox("Team 2", team_list, index=default_t2_idx)

        venue_options = venue_list + ["Custom venue..."] if venue_list else ["Wankhede Stadium", "Custom venue..."]
        default_v_idx = venue_options.index("Wankhede Stadium") if "Wankhede Stadium" in venue_options else 0
        selected_venue = st.selectbox("Venue", venue_options, index=default_v_idx)
        venue = st.text_input("Custom Venue Name", "Wankhede Stadium") if selected_venue == "Custom venue..." else selected_venue

        inferred_city = context["venue_to_city"].get(venue, "Unknown")
        city = st.text_input("City", inferred_city)
        toss_winner = st.selectbox("Toss Winner", [team1, team2] if team1 != team2 else [team1])
        toss_decision = st.selectbox("Toss Decision", ["field", "bat"])
        match_type = st.selectbox("Match Type", ["League", "Qualifier 1", "Eliminator", "Qualifier 2", "Final", "Playoff"])
        season = st.number_input("Season", min_value=2008, max_value=2050, value=2024)
        month = st.slider("Month", 1, 12, 4)

    with col2:
        st.write("Monte Carlo settings")
        n_sim = st.slider("Simulations", min_value=50, max_value=2000, value=500, step=50)
        noise_level = st.slider("Noise level", 0.0, 0.2, 0.02, 0.01)
        run = st.button("Predict & Run Simulations")

    same_teams = team1 == team2
    if same_teams:
        st.warning("Please select two different teams for Team 1 and Team 2.")

    base_match = build_match_row(
        team1,
        team2,
        venue,
        city=city,
        match_type=match_type,
        season=season,
        month=month,
        toss_winner=toss_winner,
        toss_decision=toss_decision,
        context=context,
    )

    if st.button("Quick predict (single)"):
        if same_teams:
            st.error("Team 1 and Team 2 must be different.")
        elif best_pipeline is None or winner_pipeline is None:
            st.error("Models not loaded. Place best_pipeline.joblib and winner_pipeline.joblib in app folder.")
        else:
            df_single = pd.DataFrame([base_match])
            pred_target = float(predict_target_runs(best_pipeline, df_single)[0])
            proba = winner_pipeline.predict_proba(df_single)[0]
            winner_flag = int(winner_pipeline.predict(df_single)[0])
            predicted_winner = team1 if winner_flag == 1 else team2
            st.metric("Predicted target (runs)", int(round(pred_target)))
            st.metric("Predicted winner", predicted_winner)
            st.write(f"Win probability — **{team1}**: {proba[1]*100:.1f}%, **{team2}**: {proba[0]*100:.1f}%")
            st.caption(
                f"Historical prior win ratios: {team1}={base_match['team1_win_ratio']:.3f}, "
                f"{team2}={base_match['team2_win_ratio']:.3f} | "
                f"Home flags: {team1}={base_match['team1_is_home']}, {team2}={base_match['team2_is_home']}"
            )

    if run:
        if same_teams:
            st.error("Team 1 and Team 2 must be different.")
        elif best_pipeline is None or winner_pipeline is None:
            st.error("Models not loaded. Place best_pipeline.joblib and winner_pipeline.joblib in app folder.")
        else:
            with st.spinner(f"Running {n_sim} simulations..."):
                sim = monte_carlo_simulate(best_pipeline, winner_pipeline, base_match, n=n_sim, noise_level=noise_level)

            df_single = pd.DataFrame([base_match])
            pred_target = float(predict_target_runs(best_pipeline, df_single)[0])
            proba = winner_pipeline.predict_proba(df_single)[0]
            winner_flag = int(winner_pipeline.predict(df_single)[0])
            predicted_winner = team1 if winner_flag == 1 else team2

            left, right = st.columns([2, 1])
            with left:
                st.subheader("Single-point Prediction")
                st.write(f"**Predicted Target Score:** {int(round(pred_target))} runs")
                st.write(f"**Predicted Winner:** {predicted_winner}")
                st.write(f"**Win % (single):** {team1}: {proba[1]*100:.1f}%, {team2}: {proba[0]*100:.1f}%")
                st.write("**Simulation summary stats (target runs):**")
                st.json(sim["stats"])
            with right:
                st.subheader("Win % (simulated)")
                counts = sim["winner_counts"]
                fig = go.Figure(data=[go.Pie(labels=[team1, team2], values=[counts[team1], counts[team2]], hole=0.5)])
                fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})

            st.subheader("Target Score Distribution")
            fig_t = plot_distribution_with_box("Predicted Target (runs)", sim["targets"], label="target_runs", trim_pct=(5, 95))
            st.plotly_chart(fig_t, width="stretch", config={"displayModeBar": False, "responsive": True})

            st.subheader("Feature Importances")
            fi_col1, fi_col2 = st.columns(2)
            with fi_col1:
                if sim["winner_feature_importances"]:
                    df_wfi = pd.DataFrame(sim["winner_feature_importances"])
                    total_w = df_wfi["importance"].sum()
                    df_wfi["importance_pct"] = df_wfi["importance"] / total_w * 100 if total_w > 0 else 0
                    fig_wf = px.bar(df_wfi.iloc[::-1], x="importance_pct", y="feature", orientation="h", title="Winner Classifier Top Features (%)")
                    fig_wf.update_layout(margin=dict(t=30, b=20), height=400)
                    st.plotly_chart(fig_wf, width="stretch", config={"displayModeBar": False, "responsive": True})
                else:
                    st.info("Winner feature importances unavailable.")
            with fi_col2:
                if sim["target_feature_importances"]:
                    df_tfi = pd.DataFrame(sim["target_feature_importances"])
                    fig_tf = px.bar(df_tfi.iloc[::-1], x="importance", y="feature", orientation="h", title="Target Runs Regressor Top Weights / Importances")
                    fig_tf.update_layout(margin=dict(t=30, b=20), height=400)
                    st.plotly_chart(fig_tf, width="stretch", config={"displayModeBar": False, "responsive": True})
                else:
                    st.info("Target score feature importances unavailable.")

# ----------------------------
# Mode B: Analytics Dashboard
# ----------------------------
else:
    st.header("Analytics Dashboard")
    if df is None:
        st.warning("No dataset loaded for analytics. Upload IPL CSV via the sidebar or place 'IPL_2008-2024.csv' in the app folder.")
        st.stop()

    if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "year" not in df.columns and "date" in df.columns:
        df["year"] = df["date"].dt.year
    if "month" not in df.columns and "date" in df.columns:
        df["month"] = df["date"].dt.month

    st.subheader("Top-level stats")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Matches", int(len(df)))
    with col2:
        if "target_runs" in df.columns:
            st.metric("Avg target runs", round(float(df["target_runs"].mean()), 1))
    with col3:
        if "result_margin" in df.columns:
            st.metric("Avg result margin", round(float(pd.to_numeric(df["result_margin"], errors="coerce").mean()), 1))

    # 1) Model Performance Summary (from leak-free time-ordered evaluation)
    st.markdown("### Held-out Model Performance (2023-2024 Time-Ordered Test Split)")

    @st.cache_data(ttl=3600)
    def compute_causal_r2_from_data(df_local, _bp):
        if df_local is None or _bp is None:
            return None
        if "target_runs" not in df_local.columns or "winner" not in df_local.columns:
            return None
        causal_df = build_causal_dataset(df_local)
        valid = causal_df[causal_df.get("super_over", "N") == "N"].dropna(subset=["target_runs", "winner"]).copy()
        if len(valid) < 20:
            return None
        if "season" in valid.columns and (valid["season"] >= 2023).any() and (valid["season"] <= 2022).any():
            train_sub = valid[valid["season"] <= 2022]
            eval_sub = valid[valid["season"] >= 2023]
            split_label = "2023-2024 Holdout"
        else:
            train_sub = valid
            eval_sub = valid
            split_label = "Full Dataset"

        X_eval = eval_sub[REGRESSION_CAT_COLS + REGRESSION_NUM_COLS]
        y_eval = eval_sub["target_runs"].astype(float)
        y_pred = predict_target_runs(_bp, X_eval)
        base_pred = np.full(len(y_eval), float(train_sub["target_runs"].mean()))
        return {
            "split_label": split_label,
            "model_r2": float(r2_score(y_eval, y_pred)),
            "model_mae": float(mean_absolute_error(y_eval, y_pred)),
            "baseline_r2": float(r2_score(y_eval, base_pred)),
            "baseline_mae": float(mean_absolute_error(y_eval, base_pred)),
        }

    if MODEL_RESULTS_PATH.exists():
        try:
            summary = json.loads(MODEL_RESULTS_PATH.read_text(encoding="utf-8"))
            if "regression" in summary and "classification" in summary:
                reg = summary["regression"]
                clf = summary["classification"]
                split_info = summary.get("split", {})
                st.caption(
                    f"Split: Train {split_info.get('train_seasons', '2008-2022')} ({split_info.get('train_matches', '?')} matches) "
                    f"-> Test {split_info.get('test_seasons', '2023-2024')} ({split_info.get('test_matches', '?')} matches)"
                )

                c_reg, c_clf = st.columns(2)
                with c_reg:
                    reg_rows = [
                        {"Model": m, "R²": vals["test_r2"], "MAE (runs)": vals["test_mae"]}
                        for m, vals in reg["models"].items()
                    ]
                    reg_rows.append(
                        {
                            "Model": "Baseline (Train Mean)",
                            "R²": reg["baseline_train_mean"]["test_r2"],
                            "MAE (runs)": reg["baseline_train_mean"]["test_mae"],
                        }
                    )
                    df_reg_res = pd.DataFrame(reg_rows)
                    fig_reg = px.bar(df_reg_res, x="Model", y="MAE (runs)", color="Model", title=f"Target Runs MAE (Best: {reg['best_model']})")
                    fig_reg.update_layout(margin=dict(t=35, b=20), height=350, showlegend=False)
                    st.plotly_chart(fig_reg, width="stretch", config={"displayModeBar": False, "responsive": True})
                    st.dataframe(df_reg_res.round(4), width="stretch", hide_index=True)

                with c_clf:
                    clf_rows = [
                        {"Model": m, "Accuracy": vals["test_accuracy"], "Macro F1": vals["f1_macro"]}
                        for m, vals in clf["models"].items()
                    ]
                    for bname, bvals in clf.get("baselines", {}).items():
                        clf_rows.append({"Model": f"Baseline: {bname}", "Accuracy": bvals["accuracy"], "Macro F1": bvals["f1_macro"]})
                    df_clf_res = pd.DataFrame(clf_rows)
                    fig_clf = px.bar(df_clf_res, x="Model", y="Accuracy", color="Model", title=f"Winner Accuracy vs Baselines (Best CV: {clf['best_model']})")
                    fig_clf.update_layout(margin=dict(t=35, b=20), height=350, showlegend=False)
                    st.plotly_chart(fig_clf, width="stretch", config={"displayModeBar": False, "responsive": True})
                    st.dataframe(df_clf_res.round(4), width="stretch", hide_index=True)
            else:
                res = pd.read_json(MODEL_RESULTS_PATH, orient="index", typ="series").to_frame(name="R2").reset_index()
                res.columns = ["Metric", "R2"]
                fig = px.bar(res, x="Metric", y="R2", color="Metric", title="Model Performance (R²)")
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
        except Exception as e:
            st.info(f"Could not parse {MODEL_RESULTS_PATH.name}: {e}")

    if st.button("Recompute Target Runs R² & MAE on Loaded CSV"):
        if best_pipeline is None:
            st.error("Saved model (best_pipeline.joblib) not found.")
        else:
            with st.spinner("Evaluating on causal features..."):
                res = compute_causal_r2_from_data(df, best_pipeline)
            if res is None:
                st.error("Could not evaluate — missing required columns or insufficient rows.")
            else:
                st.write(
                    f"**{res['split_label']}** — Saved Model MAE: **{res['model_mae']:.2f}** runs (R²: `{res['model_r2']:.4f}`) "
                    f"vs Train-Mean Baseline MAE: **{res['baseline_mae']:.2f}** runs (R²: `{res['baseline_r2']:.4f}`)"
                )

    # 2) Home vs Away win breakdown (using canonical city + venue heuristic across BOTH teams)
    st.markdown("### Home vs Away Wins")
    if {"team1", "team2", "winner"}.issubset(df.columns):
        df["_t1_home"] = df.apply(lambda r: is_home_match(r["team1"], r.get("city"), r.get("venue")), axis=1)
        df["_t2_home"] = df.apply(lambda r: is_home_match(r["team2"], r.get("city"), r.get("venue")), axis=1)
        valid_w = df.dropna(subset=["winner"])
        home_win_total = int(
            sum(
                1
                for _, r in valid_w.iterrows()
                if is_home_match(r["winner"], r.get("city"), r.get("venue")) == 1
            )
        )
        away_neutral_win_total = int(len(valid_w) - home_win_total)
        fig = go.Figure(data=[go.Pie(labels=["Home Team Won", "Away / Neutral Team Won"], values=[home_win_total, away_neutral_win_total], hole=0.4)])
        fig.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=320)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    else:
        st.info("Need team1, team2, winner columns for home vs away breakdown.")

    # 3) Target runs trend across seasons
    st.markdown("### Target runs trend per season")
    if "season" in df.columns and "target_runs" in df.columns:
        trend = df.groupby("season")["target_runs"].mean().reset_index()
        fig = px.line(trend, x="season", y="target_runs", markers=True, title="Average Target Runs Over Seasons")
        fig.update_layout(margin=dict(t=30, b=20), height=360)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    elif "year" in df.columns and "target_runs" in df.columns:
        trend = df.groupby("year")["target_runs"].mean().reset_index()
        fig = px.line(trend, x="year", y="target_runs", markers=True, title="Average Target Runs Over Years")
        fig.update_layout(margin=dict(t=30, b=20), height=360)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    else:
        st.info("No target_runs/season data available in CSV.")

    # 4) Historical Distribution of Result Margins (split cleanly by runs vs wickets)
    st.markdown("### Historical Result Margins (Runs vs Wickets)")
    if "result_margin" in df.columns and "result" in df.columns:
        margin_tab1, margin_tab2 = st.tabs(["Wins by Runs", "Wins by Wickets"])
        with margin_tab1:
            runs_arr = pd.to_numeric(df.loc[df["result"] == "runs", "result_margin"], errors="coerce").dropna().values
            full_view_r = st.checkbox("Show full range (runs)", value=False)
            pct_r = (0, 100) if full_view_r else (5, 95)
            fig_r = plot_distribution_with_box(f"Victory Margin by Runs ({pct_r[0]}-{pct_r[1]}%)", runs_arr, label="runs", trim_pct=pct_r)
            st.plotly_chart(fig_r, width="stretch", config={"displayModeBar": False, "responsive": True})
        with margin_tab2:
            wk_arr = pd.to_numeric(df.loc[df["result"] == "wickets", "result_margin"], errors="coerce").dropna().values
            fig_w = plot_distribution_with_box("Victory Margin by Wickets (Full)", wk_arr, label="wickets", trim_pct=(0, 100))
            st.plotly_chart(fig_w, width="stretch", config={"displayModeBar": False, "responsive": True})
    else:
        st.info("No result_margin/result columns found.")

    st.markdown("---")
    st.subheader("Extra analytics")

    # A) Symmetric Head-to-Head Win-Rate Heatmap (bug fixed!)
    st.markdown("#### Team win-rate heatmap (row team vs column opponent)")
    if {"winner", "team1", "team2"}.issubset(df.columns):
        teams = sorted(set(df["team1"].dropna().unique()).union(set(df["team2"].dropna().unique())))
        win_matrix = pd.DataFrame(0, index=teams, columns=teams, dtype=float)
        counts_matrix = pd.DataFrame(0, index=teams, columns=teams, dtype=int)
        for _, r in df.iterrows():
            t1 = r.get("team1")
            t2 = r.get("team2")
            w = r.get("winner")
            if pd.isna(t1) or pd.isna(t2) or pd.isna(w):
                continue
            counts_matrix.loc[t1, t2] += 1
            counts_matrix.loc[t2, t1] += 1
            if w == t1:
                win_matrix.loc[t1, t2] += 1
            elif w == t2:
                win_matrix.loc[t2, t1] += 1

        rate_matrix = win_matrix.div(counts_matrix.where(counts_matrix > 0))
        fig = go.Figure(
            data=go.Heatmap(
                z=rate_matrix.values,
                x=teams,
                y=teams,
                colorbar=dict(title="win rate"),
                zmin=0,
                zmax=1,
            )
        )
        fig.update_layout(
            title="Head-to-head win rate (row team vs column team)",
            xaxis={"tickangle": -45},
            margin=dict(t=40, b=120, l=60, r=40),
            height=600,
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    else:
        st.info("Need winner, team1 and team2 columns to compute head-to-head heatmap.")

    # B) Home vs Away wins per team (bug fixed for both team1 and team2)
    st.markdown("#### Home vs Away wins per team")
    if {"winner", "team1", "team2"}.issubset(df.columns):
        teams_all = sorted(set(df["team1"].dropna().unique()).union(set(df["team2"].dropna().unique())))
        home_wins = {t: 0 for t in teams_all}
        away_wins = {t: 0 for t in teams_all}
        for _, r in df.dropna(subset=["winner"]).iterrows():
            w = r["winner"]
            if is_home_match(w, r.get("city"), r.get("venue")) == 1:
                home_wins[w] = home_wins.get(w, 0) + 1
            else:
                away_wins[w] = away_wins.get(w, 0) + 1
        df_hw = pd.DataFrame(
            {
                "team": teams_all,
                "home_wins": [home_wins.get(t, 0) for t in teams_all],
                "away_wins": [away_wins.get(t, 0) for t in teams_all],
            }
        ).sort_values("home_wins", ascending=False)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df_hw["team"], y=df_hw["home_wins"], name="Home wins"))
        fig.add_trace(go.Bar(x=df_hw["team"], y=df_hw["away_wins"], name="Away / neutral wins"))
        fig.update_layout(barmode="group", xaxis={"tickangle": -45}, title="Home vs Away Wins per Team", margin=dict(t=30, b=120), height=520)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    else:
        st.info("Need winner/team1/team2 columns to compute Home/Away per team.")

    # C) Match result distribution per year
    st.markdown("#### Match result distribution per year")
    if {"year", "result"}.issubset(df.columns):
        df["outcome_type"] = df["result"].fillna("unknown")
        g = df.groupby(["year", "outcome_type"]).size().reset_index(name="count")
        fig = px.bar(g, x="year", y="count", color="outcome_type", title="Match result types per year", barmode="stack")
        fig.update_layout(margin=dict(t=30, b=20), height=400)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    else:
        st.info("Need year and result columns for per-year distribution.")

    # D) Bat-first vs chase-first advantage
    st.markdown("#### Bat-first vs Chase-first advantage (win %)")
    if {"toss_decision", "toss_winner", "winner", "team1", "team2"}.issubset(df.columns):
        df["bat_first"] = df.apply(
            lambda r: None
            if pd.isna(r.get("toss_winner")) or pd.isna(r.get("team1")) or pd.isna(r.get("team2"))
            else infer_bat_bowl_teams(r["team1"], r["team2"], r["toss_winner"], r["toss_decision"])[0],
            axis=1,
        )
        df["bat_first_winner"] = df.apply(lambda r: 1 if r["bat_first"] == r["winner"] else 0, axis=1)
        bat_first_matches = df[df["bat_first"].notna() & df["winner"].notna()]
        if len(bat_first_matches) > 0:
            bat_first_winpct = bat_first_matches["bat_first_winner"].mean() * 100
            st.write(f"Across completed matches with toss info, the team batting first won **{bat_first_winpct:.1f}%** of the time.")
            gp = bat_first_matches.groupby("year")["bat_first_winner"].mean().reset_index()
            if not gp.empty:
                fig = px.line(gp, x="year", y="bat_first_winner", title="Bat-first win % over years", markers=True)
                fig.update_yaxes(tickformat=".0%")
                fig.update_layout(margin=dict(t=30, b=20), height=360)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
        else:
            st.info("Insufficient toss / team data to compute bat-first statistics.")
    else:
        st.info("Need toss_decision/toss_winner/winner columns to compute bat-first advantage.")
