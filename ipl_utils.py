from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_BP_PATH = BASE_DIR / "best_pipeline.joblib"
MODEL_WP_PATH = BASE_DIR / "winner_pipeline.joblib"
DEFAULT_CSV_PATH = BASE_DIR / "IPL_2008-2024.csv"
MODEL_RESULTS_PATH = BASE_DIR / "model_results.json"

TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

HOME_CITIES = {
    "Mumbai Indians": {"Mumbai"},
    "Chennai Super Kings": {"Chennai"},
    "Royal Challengers Bengaluru": {"Bangalore", "Bengaluru"},
    "Kolkata Knight Riders": {"Kolkata"},
    "Sunrisers Hyderabad": {"Hyderabad"},
    "Deccan Chargers": {"Hyderabad"},
    "Delhi Capitals": {"Delhi"},
    "Rajasthan Royals": {"Jaipur"},
    "Punjab Kings": {"Chandigarh", "Mohali", "New Chandigarh"},
    "Gujarat Titans": {"Ahmedabad"},
    "Lucknow Super Giants": {"Lucknow"},
    "Gujarat Lions": {"Rajkot"},
    "Rising Pune Supergiant": {"Pune"},
    "Pune Warriors": {"Pune"},
    "Kochi Tuskers Kerala": {"Kochi"},
}

DEFAULT_VENUE_CITIES = {
    "Wankhede Stadium": "Mumbai",
    "Wankhede Stadium, Mumbai": "Mumbai",
    "Brabourne Stadium": "Mumbai",
    "Dr DY Patil Sports Academy": "Mumbai",
    "MA Chidambaram Stadium, Chepauk": "Chennai",
    "MA Chidambaram Stadium, Chepauk, Chennai": "Chennai",
    "M Chinnaswamy Stadium": "Bengaluru",
    "M.Chinnaswamy Stadium": "Bengaluru",
    "Eden Gardens": "Kolkata",
    "Eden Gardens, Kolkata": "Kolkata",
    "Feroz Shah Kotla": "Delhi",
    "Arun Jaitley Stadium": "Delhi",
    "Arun Jaitley Stadium, Delhi": "Delhi",
    "Rajiv Gandhi International Stadium, Uppal": "Hyderabad",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "Hyderabad",
    "Sawai Mansingh Stadium": "Jaipur",
    "Sawai Mansingh Stadium, Jaipur": "Jaipur",
    "Punjab Cricket Association Stadium, Mohali": "Chandigarh",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "Chandigarh",
    "Narendra Modi Stadium, Ahmedabad": "Ahmedabad",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Lucknow",
}

DEFAULT_TEAMS = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]

REGRESSION_CAT_COLS = [
    "city",
    "match_type",
    "bat_first_team",
    "bowl_first_team",
    "toss_decision",
    "venue",
]
REGRESSION_NUM_COLS = [
    "season",
    "month",
    "venue_avg_target",
    "recent_league_avg_target",
    "team1_win_ratio",
    "team2_win_ratio",
    "team1_is_home",
    "team2_is_home",
]

CLASSIFIER_CAT_COLS = [
    "city",
    "match_type",
    "team1",
    "team2",
    "toss_winner",
    "toss_decision",
    "venue",
]
CLASSIFIER_NUM_COLS = [
    "month",
    "team1_win_ratio",
    "team2_win_ratio",
    "win_ratio_diff",
    "team1_is_home",
    "team2_is_home",
]


def canonicalize_team(name):
    """Map historical franchise renames to a single canonical team name."""
    if pd.isna(name):
        return name
    cleaned = str(name).strip()
    return TEAM_ALIASES.get(cleaned, cleaned)


def canonicalize_dataframe(df):
    """Return a copy of the match DataFrame with canonicalized team columns."""
    out = df.copy()
    for col in ["team1", "team2", "toss_winner", "winner"]:
        if col in out.columns:
            out[col] = out[col].map(canonicalize_team)
    return out


def is_home_match(team, city=None, venue=None):
    """Determine home advantage using canonical home-city mapping with venue fallback."""
    team_canon = canonicalize_team(team)
    home_cities = HOME_CITIES.get(team_canon, set())
    if city is not None and not pd.isna(city):
        city_str = str(city).strip()
        if city_str and city_str.lower() != "unknown":
            return 1 if city_str in home_cities else 0
    if venue is not None and not pd.isna(venue):
        venue_lower = str(venue).lower()
        for home_city in home_cities:
            if home_city.lower() in venue_lower:
                return 1
        first_word = str(team_canon).lower().split()[0] if team_canon else ""
        if first_word and first_word in venue_lower:
            return 1
    return 0


def infer_bat_bowl_teams(team1, team2, toss_winner, toss_decision):
    """Resolve batting-first and bowling-first teams strictly from pre-match toss info."""
    if toss_decision == "bat":
        bat_first = toss_winner
    else:
        bat_first = team2 if toss_winner == team1 else team1
    bowl_first = team2 if bat_first == team1 else team1
    return bat_first, bowl_first


def build_causal_dataset(raw_df):
    """
    Build chronologically ordered, leak-free features strictly from prior matches.

    All historical ratios and rolling scoring baselines for match i use only
    outcomes from matches strictly earlier than i in (date, id) order.
    """
    data = canonicalize_dataframe(raw_df)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["year"] = data["date"].dt.year.fillna(data.get("season", 2024)).astype(int)
    data["month"] = data["date"].dt.month.fillna(4).astype(int)
    data["result_margin_numeric"] = pd.to_numeric(data.get("result_margin"), errors="coerce")
    data["city"] = data["city"].fillna("Unknown")

    sort_cols = [c for c in ["date", "id"] if c in data.columns]
    if sort_cols:
        data = data.sort_values(sort_cols).reset_index(drop=True)

    wins = {}
    played = {}
    venue_targets = {}
    all_targets = []

    t1_wr, t2_wr = [], []
    venue_avg, league_avg = [], []

    for _, row in data.iterrows():
        t1 = row["team1"]
        t2 = row["team2"]
        venue = row["venue"]

        p1 = played.get(t1, 0)
        p2 = played.get(t2, 0)
        t1_wr.append(wins.get(t1, 0) / p1 if p1 > 0 else 0.5)
        t2_wr.append(wins.get(t2, 0) / p2 if p2 > 0 else 0.5)

        global_mean = float(np.mean(all_targets)) if all_targets else 160.0
        v_hist = venue_targets.get(venue, [])
        venue_avg.append(float(np.mean(v_hist)) if len(v_hist) >= 3 else global_mean)
        league_avg.append(float(np.mean(all_targets[-70:])) if all_targets else 160.0)

        # Update causal state strictly AFTER recording current-match features
        if pd.notna(row.get("winner")):
            winner = row["winner"]
            played[t1] = p1 + 1
            played[t2] = p2 + 1
            wins[winner] = wins.get(winner, 0) + 1

        if pd.notna(row.get("target_runs")) and row.get("super_over", "N") == "N":
            tr = float(row["target_runs"])
            venue_targets.setdefault(venue, []).append(tr)
            all_targets.append(tr)

    data["team1_win_ratio"] = t1_wr
    data["team2_win_ratio"] = t2_wr
    data["win_ratio_diff"] = data["team1_win_ratio"] - data["team2_win_ratio"]
    data["venue_avg_target"] = venue_avg
    data["recent_league_avg_target"] = league_avg
    data["team1_is_home"] = data.apply(
        lambda r: is_home_match(r["team1"], r.get("city"), r.get("venue")), axis=1
    )
    data["team2_is_home"] = data.apply(
        lambda r: is_home_match(r["team2"], r.get("city"), r.get("venue")), axis=1
    )

    bat_first, bowl_first = [], []
    for _, r in data.iterrows():
        bf, bw = infer_bat_bowl_teams(
            r["team1"], r["team2"], r.get("toss_winner", r["team1"]), r.get("toss_decision", "field")
        )
        bat_first.append(bf)
        bowl_first.append(bw)
    data["bat_first_team"] = bat_first
    data["bowl_first_team"] = bowl_first
    return data


def compute_inference_context(raw_df=None):
    """Compute up-to-date team win ratios and venue stats from historical CSV for inference."""
    venue_to_city = dict(DEFAULT_VENUE_CITIES)
    if raw_df is None or raw_df.empty:
        return {
            "team_win_ratios": {t: 0.5 for t in DEFAULT_TEAMS},
            "venue_avg_targets": {},
            "recent_league_avg_target": 185.0,
            "venue_to_city": venue_to_city,
            "teams": list(DEFAULT_TEAMS),
            "venues": sorted(DEFAULT_VENUE_CITIES.keys()),
        }

    df = canonicalize_dataframe(raw_df)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        sort_cols = [c for c in ["date", "id"] if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols)

    wins = {}
    played = {}
    if {"team1", "team2", "winner"}.issubset(df.columns):
        for _, r in df.dropna(subset=["winner"]).iterrows():
            t1, t2, w = r["team1"], r["team2"], r["winner"]
            played[t1] = played.get(t1, 0) + 1
            played[t2] = played.get(t2, 0) + 1
            wins[w] = wins.get(w, 0) + 1

    all_teams = set()
    if "team1" in df.columns:
        all_teams.update(df["team1"].dropna().unique())
    if "team2" in df.columns:
        all_teams.update(df["team2"].dropna().unique())

    team_win_ratios = {
        t: (wins.get(t, 0) / played[t] if played.get(t, 0) > 0 else 0.5)
        for t in all_teams
    }

    venue_avg_targets = {}
    recent_league_avg = 185.0
    if "target_runs" in df.columns:
        valid_scores = df[df.get("super_over", "N") == "N"] if "super_over" in df.columns else df
        valid_scores = valid_scores.dropna(subset=["target_runs"])
        if not valid_scores.empty:
            recent_league_avg = float(valid_scores["target_runs"].tail(70).mean())
            if "venue" in valid_scores.columns:
                grp = valid_scores.groupby("venue")["target_runs"].agg(["count", "mean"])
                venue_avg_targets = {
                    v: float(row["mean"]) for v, row in grp.iterrows() if row["count"] >= 3
                }

    if {"venue", "city"}.issubset(df.columns):
        for v, c in df.dropna(subset=["venue", "city"])[["venue", "city"]].drop_duplicates().itertuples(index=False):
            venue_to_city[str(v)] = str(c)

    venues = sorted(df["venue"].dropna().unique()) if "venue" in df.columns else sorted(venue_to_city.keys())
    return {
        "team_win_ratios": team_win_ratios,
        "venue_avg_targets": venue_avg_targets,
        "recent_league_avg_target": recent_league_avg,
        "venue_to_city": venue_to_city,
        "teams": sorted(all_teams) if all_teams else list(DEFAULT_TEAMS),
        "venues": venues,
    }


def build_match_row(
    team1,
    team2,
    venue,
    city=None,
    match_type="League",
    season=2024,
    month=4,
    toss_winner=None,
    toss_decision="field",
    context=None,
):
    """Build a single leak-free feature row matching both saved model pipelines."""
    t1 = canonicalize_team(team1)
    t2 = canonicalize_team(team2)
    tw = canonicalize_team(toss_winner) if toss_winner else t1
    if tw not in (t1, t2):
        tw = t1

    ctx = context or {}
    venue_to_city = ctx.get("venue_to_city", DEFAULT_VENUE_CITIES)
    resolved_city = str(city).strip() if city and str(city).strip().lower() != "unknown" else venue_to_city.get(venue, "Unknown")

    win_ratios = ctx.get("team_win_ratios", {})
    t1_wr = float(win_ratios.get(t1, 0.5))
    t2_wr = float(win_ratios.get(t2, 0.5))

    recent_avg = float(ctx.get("recent_league_avg_target", 185.0))
    venue_avg = float(ctx.get("venue_avg_targets", {}).get(venue, recent_avg))

    bat_first, bowl_first = infer_bat_bowl_teams(t1, t2, tw, toss_decision)
    return {
        "city": resolved_city,
        "match_type": match_type,
        "team1": t1,
        "team2": t2,
        "bat_first_team": bat_first,
        "bowl_first_team": bowl_first,
        "toss_winner": tw,
        "toss_decision": toss_decision,
        "venue": venue,
        "season": int(season),
        "month": int(month),
        "team1_win_ratio": t1_wr,
        "team2_win_ratio": t2_wr,
        "win_ratio_diff": t1_wr - t2_wr,
        "team1_is_home": is_home_match(t1, resolved_city, venue),
        "team2_is_home": is_home_match(t2, resolved_city, venue),
        "venue_avg_target": venue_avg,
        "recent_league_avg_target": recent_avg,
    }


def predict_target_runs(best_pipeline, df_input):
    """Predict target_runs cleanly for both single-output and legacy 2-output pipelines."""
    preds = np.asarray(best_pipeline.predict(df_input))
    if preds.ndim == 2:
        return preds[:, 0]
    return preds


def extract_feature_importances(pipeline, top_n=20):
    """Extract sorted feature importances or |coefficients| from a fitted sklearn Pipeline."""
    if pipeline is None or not hasattr(pipeline, "named_steps"):
        return []
    try:
        pre = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        feature_names = []
        for name, trans, cols in pre.transformers_:
            if name == "cat" and hasattr(trans, "get_feature_names_out"):
                feature_names.extend(list(trans.get_feature_names_out(cols)))
            elif name == "cat" and hasattr(trans, "get_feature_names"):
                feature_names.extend(list(trans.get_feature_names(cols)))
            else:
                feature_names.extend(list(cols))

        if hasattr(model, "estimators_") and not hasattr(model, "feature_importances_"):
            # Legacy MultiOutputRegressor compatibility
            imps = np.mean(np.array([est.feature_importances_ for est in model.estimators_]), axis=0)
        elif hasattr(model, "feature_importances_"):
            imps = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            imps = np.abs(coef[0] if coef.ndim > 1 else coef)
        else:
            return []

        pairs = sorted(zip(feature_names, imps), key=lambda x: x[1], reverse=True)
        return [{"feature": str(f), "importance": float(v)} for f, v in pairs[:top_n]]
    except Exception:
        return []
