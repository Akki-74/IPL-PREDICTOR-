# 🏏 IPL Match Predictor & Analytics Suite

**Machine Learning-powered IPL match outcome prediction with Monte Carlo simulation and interactive analytics**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-latest-006600)](https://xgboost.readthedocs.io)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com)

<<<<<<< HEAD
> Predict match winners, target scores, and victory margins for any IPL matchup using ensemble ML models trained on **17 seasons (2008-2024)** of real IPL data. Explore historical analytics through an interactive dashboard with head-to-head heatmaps, toss advantage trends, and more.
=======
> Predict match winners and first-innings target scores for any IPL matchup using leak-free, time-ordered ML pipelines trained on **2008-2022** IPL data and evaluated on held-out **2023-2024** matches. Explore uncertainty via Monte Carlo simulation and historical trends through an interactive Plotly dashboard.
>>>>>>> dev

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Project Architecture](#project-architecture)
- [Dataset](#dataset)
<<<<<<< HEAD
=======
- [Leakage Fixes and Evaluation Results](#leakage-fixes-and-evaluation-results)
>>>>>>> dev
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Monte Carlo Simulation Engine](#monte-carlo-simulation-engine)
- [Application Interfaces](#application-interfaces)
- [Analytics Dashboard](#analytics-dashboard)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technical Deep Dive](#technical-deep-dive)
- [Limitations and Future Work](#limitations-and-future-work)

---

## Overview

This project is an end-to-end machine learning system that:

<<<<<<< HEAD
1. **Trains** multiple ensemble regression and classification models on historical IPL match data (2008-2024)
2. **Predicts** three key outcomes for any hypothetical IPL match:
   - **Target score** - first innings total in runs
   - **Victory margin** - runs or wickets, contextually interpreted based on toss decision
   - **Match winner** - with calibrated win probabilities
3. **Simulates** match uncertainty via a **Monte Carlo engine** that runs hundreds of perturbed scenarios
=======
1. **Trains** regression and classification models on chronologically ordered IPL match data (**2008-2022** train, **2023-2024** held-out test) with strictly causal pre-match features
2. **Predicts** two clean pre-match outcomes for any hypothetical IPL matchup:
   - **Target score (`target_runs`)** - first-innings target in runs
   - **Match winner** - with win probabilities via `predict_proba()`
3. **Simulates** match uncertainty via a **Monte Carlo engine** that perturbs team win ratios and toss scenarios
>>>>>>> dev
4. **Visualises** historical IPL analytics through an interactive dashboard with Plotly charts

---

## Key Features

| Feature | Description |
|:--------|:------------|
<<<<<<< HEAD
| 🤖 **Multi-Model Comparison** | Trains XGBoost, Random Forest, and Gradient Boosting regressors - auto-selects the best |
| 🎯 **Dual Prediction Heads** | Multi-output regression (target runs + margin) and binary classification (winner) |
| 🎲 **Monte Carlo Simulation** | 50 to 2,000 perturbed simulations to quantify prediction uncertainty |
| 📊 **Interactive Analytics** | Head-to-head heatmaps, toss advantage trends, home/away splits, result distributions |
| 🔧 **Feature Engineering** | Team win ratios, home advantage detection, toss advantage flags, temporal features |
| 📈 **Rich Visualisations** | Histograms with boxplots, donut charts, line trends, stacked bars, heatmaps via Plotly |
| 🚀 **Multiple Interfaces** | Full Streamlit app, basic Streamlit, Flask API, CLI |
=======
| 🤖 **Time-Series Model Selection** | Compares Ridge, XGBoost, Random Forest, and Gradient Boosting via 5-fold `TimeSeriesSplit` CV on 2008-2022 |
| 🎯 **Leak-Free Causal Features** | Chronological prior-only team win ratios, causal venue/league scoring baselines, city-aware home flags, franchise alias mapping |
| 🎲 **Monte Carlo Simulation** | 50 to 2,000 perturbed simulations to quantify score and win-probability uncertainty |
| 📊 **Interactive Analytics** | Symmetric head-to-head heatmap, home/away splits, scoring era trends, runs/wickets margin tabs, bat-first win rates |
| 📈 **Rich Visualisations** | Trimmed histograms with boxplots, donut charts, line trends, stacked bars, heatmaps via Plotly |
| 🚀 **Multiple Interfaces** | Full Streamlit app, analytics Streamlit, basic Streamlit, Flask form app, and CLI |
>>>>>>> dev
| 📤 **CSV Upload Support** | Upload your own IPL CSV to refresh analytics on new data |

---

## Project Architecture

```mermaid
graph TD
<<<<<<< HEAD
    A["📊 IPL Dataset<br/>2008-2024<br/>1,095 matches"] --> B["🧠 ipl.py<br/>Training Script"]
    B --> C["Feature Engineering"]
    C --> D["Model Comparison<br/>XGBoost / RF / GBR"]
    D --> E["Best Model Selection<br/>by R² Score"]
    E --> F["best_pipeline.joblib<br/>~15 MB Regression"]
    B --> G["Winner Classifier<br/>Random Forest"]
    G --> H["winner_pipeline.joblib<br/>~4 MB Classification"]

    F --> I["🖥️ Streamlit Full App<br/>Primary Interface"]
    H --> I
    F --> J["🌐 Flask Web App<br/>Alternate"]
    H --> J
    F --> K["💻 CLI Predictor<br/>Alternate"]
    H --> K
    F --> L["📱 Basic Streamlit<br/>Alternate"]
    H --> L

    I --> M["Predict & Simulate Mode"]
    I --> N["Analytics Dashboard Mode"]
    M --> O["Single-Point Prediction"]
    M --> P["Monte Carlo Simulation"]
    P --> Q["Distribution Charts"]
    P --> R["Win % Donut"]
    P --> S["Feature Importance"]
=======
    A["📊 IPL Dataset<br/>2008-2024<br/>1,095 matches"] --> B["🧠 ipl.py + ipl_utils.py<br/>Causal Feature Engineering"]
    B --> C["Time-Ordered Split<br/>2008-2022 Train / 2023-2024 Test"]
    C --> D["Target Runs Regression<br/>Ridge / XGB / RF / GBR"]
    D --> E["best_pipeline.joblib<br/>Single-Output Target Runs"]
    C --> F["Winner Classification<br/>Symmetric Training Pairs"]
    F --> G["winner_pipeline.joblib<br/>GradientBoostingClassifier"]
    C --> H["model_results.json<br/>Holdout Metrics & Baselines"]

    E --> I["🖥️ Streamlit Full App<br/>Primary Interface"]
    G --> I
    H --> I
    E --> J["🌐 Flask Web App<br/>Alternate"]
    G --> J
    E --> K["💻 CLI Predictor<br/>Alternate"]
    G --> K
    E --> L["📱 Basic / Analytics Streamlit<br/>Alternates"]
    G --> L

    I --> M["Predict & Simulate Mode"]
    I --> N["Analytics Dashboard Mode"]
>>>>>>> dev
```

---

## Dataset

**File:** `IPL_2008-2024.csv`

| Property | Value |
|:---------|:------|
<<<<<<< HEAD
| **Records** | 1,095 matches |
| **Time Span** | 17 IPL seasons (2008 to 2024) |
| **Columns** | 20 |
| **Format** | CSV with header row |
=======
| **Raw Records** | 1,095 matches across 17 seasons (2008 to 2024) |
| **Filtered Records** | 1,076 completed non-super-over matches (`super_over == 'N'` with valid `target_runs` and `winner`) |
| **Train / Test Split** | Time-ordered: **932** matches (2008-2022) / **144** matches (2023-2024) |
| **Columns** | 20 |
>>>>>>> dev

### Dataset Schema

| Column | Type | Description |
|:-------|:-----|:------------|
| `id` | int | Unique match identifier |
<<<<<<< HEAD
| `season` | int | IPL season year |
=======
| `season` | int | IPL season year (2008-2024) |
>>>>>>> dev
| `city` | str | City where the match was played |
| `date` | date | Match date (YYYY-MM-DD) |
| `match_type` | str | League, Playoff, Qualifier, Eliminator, Final |
| `player_of_match` | str | Player of the match |
| `venue` | str | Stadium name |
| `team1` | str | First team listed |
| `team2` | str | Second team listed |
| `toss_winner` | str | Team that won the toss |
<<<<<<< HEAD
| `toss_decision` | str | bat or field |
| `winner` | str | Match winner |
| `result` | str | Win type - runs, wickets, or other |
| `result_margin` | mixed | Numeric margin of victory |
| `target_runs` | int | First innings total + 1 (target for chasing team) |
| `target_overs` | float | Overs available for chasing team |
| `super_over` | str | Y or N - whether match went to a super over |
| `method` | str | D/L if Duckworth-Lewis was applied, else NA |
=======
| `toss_decision` | str | `bat` or `field` |
| `winner` | str | Match winner |
| `result` | str | Win type - `runs`, `wickets`, `tie`, or `no result` |
| `result_margin` | mixed | Numeric margin of victory |
| `target_runs` | int | First innings total + 1 (target for chasing team) |
| `target_overs` | float | Overs available for chasing team |
| `super_over` | str | `Y` or `N` |
| `method` | str | `D/L` if Duckworth-Lewis was applied, else `NA` |
>>>>>>> dev
| `umpire1` | str | On-field umpire 1 |
| `umpire2` | str | On-field umpire 2 |

---

<<<<<<< HEAD
## Machine Learning Pipeline

The training pipeline is implemented in `ipl.py` and follows a structured workflow.
=======
## Leakage Fixes and Evaluation Results

Earlier versions of this repository suffered from target and temporal leakage (`toss_advantage` constructed from the ground-truth `winner`, team win ratios computed across all future 2008-2024 seasons, and a shuffled 80/20 split). Both leaks were removed and replaced with a strict chronological evaluation.

### Leaks Removed & Structural Fixes

1. **Removed `toss_advantage` target leak:** Previously computed as `1 if toss_winner == winner else 0` during training and hardcoded to `0` at inference. Completely deleted.
2. **Removed future-match win-ratio leakage:** `team1_win_ratio` and `team2_win_ratio` are now computed strictly causally in `(date, id)` order using only matches played *before* each match (default `0.5` prior for debut matches). Inference UIs look up up-to-date team ratios instead of passing `0.0`.
3. **Replaced shuffled 80/20 split with time-ordered split:** Train on **2008-2022 (932 matches)**, hold out **2023-2024 (144 matches)**, and select models via 5-fold `TimeSeriesSplit` CV inside 2008-2022.
4. **Canonicalized franchise renames & fixed home detection:** Unified historical names (`Delhi Daredevils -> Delhi Capitals`, `Kings XI Punjab -> Punjab Kings`, `Royal Challengers Bangalore -> Royal Challengers Bengaluru`, `Rising Pune Supergiants -> Rising Pune Supergiant`) and mapped home advantage via match `city` with venue fallback.
5. **Symmetrized training pairs for winner classification:** Because the dataset changed its `team1` convention from home-first (2008-2017) to bat-first (2018-2024), training rows are duplicated with `(team1, team2)` swapped inside the 2008-2022 training split while keeping the 144 test matches untouched.
6. **Dropped mixed-unit `result_margin` regression head:** `result_margin` previously mixed runs (1-146) and wickets (1-10) into one scalar and relied on `toss_decision` to guess units. `best_pipeline.joblib` now predicts `target_runs` only.

### Before vs After (Winner Classification)

| Version | Split | Accuracy | Class 1 (`Team 1` wins) P / R / F1 | Macro F1 |
|:--------|:------|:---------|:------------------------------------|:---------|
| **Before (Leaky)** | Random 80/20 (860 / 216) | **0.8333** (83.33%) | 0.8279 / 0.8707 / 0.8487 | 0.8316 |
| **After (`GradientBoostingClassifier`, CV-selected)** | Time-ordered 2008-2022 / 2023-2024 (932 / 144) | **0.5417** (54.17%) | **0.5672 / 0.5067 / 0.5352** | **0.5416** |
| **Baseline 1 (Majority class: `Team 1`)** | 2023-2024 (144) | 0.5208 (52.08%) | 0.5208 / 1.0000 / 0.6849 | 0.3425 |
| **Baseline 2 (Higher prior win ratio)** | 2023-2024 (144) | 0.5764 (57.64%) | 0.6029 / 0.5467 / 0.5734 | 0.5764 |

- **Per-class breakdown for selected model (`GradientBoostingClassifier`):**
  - **Team 1 wins (`1`, support = 75):** Precision `0.5672`, Recall `0.5067`, F1 `0.5352`
  - **Team 2 wins (`0`, support = 69):** Precision `0.5195`, Recall `0.5797`, F1 `0.5479`
  - **Macro average:** Precision `0.5433`, Recall `0.5432`, F1 `0.5416`
- **Takeaway:** Removing target and future leakage drops headline accuracy from an illusory `83.33%` to a realistic `54.17%` - modestly beating the majority-class baseline (`52.08%`, `+0.1991` Macro F1) and sitting slightly below the simple higher-prior-win-ratio rule (`57.64%`), reflecting the high match-to-match variance of T20 cricket without player/squad availability features.

### Top 3 Winner Classifier Features (Post-Fix)

1. `win_ratio_diff` (`0.2205`)
2. `team1_win_ratio` (`0.0939`)
3. `team1_is_home` (`0.0824`)

### Target Runs Regression (Held-Out 2023-2024 Test Set)

| Model | 2008-2022 CV R² | 2023-2024 Test R² | 2023-2024 Test MAE |
|:------|:----------------|:------------------|:-------------------|
| **Ridge (`alpha=100`, selected)** | **-0.0928** | **-0.1029** | **28.04 runs** |
| RandomForest | -0.1348 | -0.5250 | 33.92 runs |
| XGBoost | -0.2444 | -0.3640 | 31.78 runs |
| GradientBoosting | -0.2509 | -0.3915 | 32.34 runs |
| Baseline (2008-2022 Mean = 162.53) | - | -0.4991 | 33.62 runs |

- **Why Test R² is negative:** First-innings scoring jumped by **+24.4 runs** from **162.53** (2008-2022) to **186.94** (2023-2024, Impact Player era). Any causal model trained only on pre-2023 matches underpredicts relative to the 2023-2024 test mean, though linear `Ridge` improves MAE by **5.58 runs** (`28.04` vs `33.62`) over the training-mean baseline and avoids tree clamping at 2022.

---

## Machine Learning Pipeline

The shared preprocessing and causal feature logic live in [`ipl_utils.py`](ipl_utils.py), and model training/evaluation lives in [`ipl.py`](ipl.py).
>>>>>>> dev

### Data Preprocessing

```mermaid
graph TD
<<<<<<< HEAD
    A["Raw CSV Data"] --> B["Filter: Remove super-over matches"]
    B --> C["Parse: Convert date to datetime"]
    C --> D["Extract: year and month columns"]
    D --> E["Clean: Drop rows missing target_runs or result_margin"]
    E --> F["Compute Team Strength"]
    F --> G["team1_win_ratio = wins / total_matches"]
    F --> H["team2_win_ratio = wins / total_matches"]
    E --> I["Home Advantage Detection"]
    I --> J["team1_is_home = 1 if city name in venue"]
    I --> K["team2_is_home = 1 if city name in venue"]
    E --> L["Toss Advantage"]
    L --> M["toss_advantage = 1 if toss_winner == match_winner"]
```

### Final Feature Set

**Categorical Features (7):**

| Feature | Example Values |
|:--------|:---------------|
| `city` | Mumbai, Bangalore, Delhi, Chennai |
| `match_type` | League, Playoff, Final |
| `team1` | Mumbai Indians, Chennai Super Kings |
| `team2` | Royal Challengers Bangalore, KKR |
| `toss_winner` | Any team name |
| `toss_decision` | bat, field |
| `venue` | Wankhede Stadium, M Chinnaswamy Stadium |

**Numerical Features (8):**

| Feature | Range | Description |
|:--------|:------|:------------|
| `season` | 2008-2024 | IPL season year |
| `year` | 2008-2024 | Calendar year from date |
| `month` | 1-12 | Calendar month from date |
| `team1_win_ratio` | 0.0-1.0 | Historical win percentage of team 1 |
| `team2_win_ratio` | 0.0-1.0 | Historical win percentage of team 2 |
| `team1_is_home` | 0 or 1 | Whether team 1 is playing at home |
| `team2_is_home` | 0 or 1 | Whether team 2 is playing at home |
| `toss_advantage` | 0 or 1 | Whether toss winner won the match |

### Preprocessing Pipeline

- **Categorical features** are processed through `OneHotEncoder` with `handle_unknown='ignore'`
- **Numerical features** are scaled via `StandardScaler`
- Both are combined using sklearn `ColumnTransformer`

### Models Compared

Three ensemble methods are trained and evaluated via an 80/20 train-test split:

| Model | Regressor | n_estimators | max_depth | learning_rate |
|:------|:----------|:-------------|:----------|:--------------|
| **XGBoost** | XGBRegressor | 200 | 7 | 0.05 |
| **Random Forest** | RandomForestRegressor | 200 | 15 | N/A |
| **Gradient Boosting** | GradientBoostingRegressor | 200 | 7 | 0.05 |

### Multi-Output Regression

Each model is wrapped in sklearn `MultiOutputRegressor` to jointly predict **two targets**:

| Target | Column | Description |
|:-------|:-------|:------------|
| Target 1 | `target_runs` | First innings total (what the chasing team needs) |
| Target 2 | `result_margin_numeric` | How many runs/wickets the match was won by |

**Evaluation metrics per model, per target:**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R-squared Score (R²)

The best model is selected by the **highest average R²** across both outputs.

### Winner Classification

A separate **Random Forest Classifier** (`n_estimators=200`, `max_depth=15`) predicts the binary outcome:

| Prediction | Meaning |
|:-----------|:--------|
| `1` | Team 1 wins |
| `0` | Team 2 wins |

This model also outputs **calibrated win probabilities** via `predict_proba()`.

**Classification metrics:** Accuracy, Precision, Recall, F1 Score

### Model Persistence

Both trained pipelines (preprocessor + model) are serialized using `joblib`:

| File | Approx Size | Contents |
|:-----|:------------|:---------|
| `best_pipeline.joblib` | 15 MB | Full sklearn Pipeline: ColumnTransformer then MultiOutputRegressor (best of 3) |
| `winner_pipeline.joblib` | 4 MB | Full sklearn Pipeline: ColumnTransformer then RandomForestClassifier |
=======
    A["Raw CSV Data (1,095 rows)"] --> B["Canonicalize Franchise Aliases"]
    B --> C["Sort Chronologically by date, id"]
    C --> D["Compute Strictly Causal Priors<br/>win ratios, venue avg, trailing 70-match avg"]
    D --> E["Derive City-Aware Home Flags & Bat/Bowl First Teams"]
    E --> F["Filter: super_over == 'N', valid target_runs & winner (1,076 rows)"]
    F --> G["Time-Ordered Split<br/>2008-2022 Train (932) | 2023-2024 Test (144)"]
```

### Feature Sets

**Target Runs Regressor (`best_pipeline.joblib` - Ridge):**
- **Categorical (6):** `city`, `match_type`, `bat_first_team`, `bowl_first_team`, `toss_decision`, `venue`
- **Numerical (8):** `season`, `month`, `venue_avg_target`, `recent_league_avg_target`, `team1_win_ratio`, `team2_win_ratio`, `team1_is_home`, `team2_is_home`

**Winner Classifier (`winner_pipeline.joblib` - GradientBoostingClassifier):**
- **Categorical (7):** `city`, `match_type`, `team1`, `team2`, `toss_winner`, `toss_decision`, `venue`
- **Numerical (6):** `month`, `team1_win_ratio`, `team2_win_ratio`, `win_ratio_diff`, `team1_is_home`, `team2_is_home`
>>>>>>> dev

---

## Monte Carlo Simulation Engine

<<<<<<< HEAD
The simulation engine adds **uncertainty quantification** to predictions by running many perturbed scenarios. A single-point prediction hides the inherent randomness in cricket - Monte Carlo reveals the full distribution of possible outcomes.

### How It Works

```mermaid
graph TD
    A["Base Match Configuration"] --> B["Loop N times<br/>50 to 2,000 iterations"]
    B --> C["Step 1: Perturb win_ratios<br/>Add Gaussian noise<br/>If zero: seed with small random baseline"]
    C --> D["Step 2: Random toss flips<br/>12% chance: flip bat/field<br/>5% chance: swap toss winner"]
    D --> E["Step 3: Predict with both models<br/>Regression + Classification"]
    E --> B
    B --> F["Aggregate All Results"]
    F --> G["Target Distribution<br/>mean, median, std, percentiles"]
    F --> H["Margin Distribution<br/>mean, median, std, percentiles"]
    F --> I["Win Counts Per Team<br/>Simulated win percentage"]
    F --> J["Feature Importances<br/>Top 20 from pipeline"]
```

### Simulation Parameters

| Parameter | Range | Default | Effect |
|:----------|:------|:--------|:-------|
| `n` (simulations) | 50 to 2,000 | 500 | More simulations = smoother distributions, slower execution |
| `noise_level` | 0.0 to 0.2 | 0.02 | Higher noise = wider spread in predictions |

### What Gets Visualised

| Chart | Description |
|:------|:------------|
| **Histogram + Box Plot** | Target runs distribution (5th-95th percentile trimmed with mean/median lines) |
| **Histogram + Box Plot** | Victory margin distribution |
| **Donut Chart** | Simulated win percentage split between Team 1 and Team 2 |
| **Horizontal Bar Chart** | Top 20 feature importances extracted from pipeline internals |

=======
The simulation engine in `app_streamlit_full.py` and `Alternates/app_streamlit_analytics.py` runs `50` to `2,000` perturbed scenarios around a selected pre-match setup:

```mermaid
graph TD
    A["Base Match Config (Real Prior Stats)"] --> B["Loop N times (50 to 2,000)"]
    B --> C["Perturb team1_win_ratio & team2_win_ratio<br/>Recompute win_ratio_diff"]
    C --> D["Random toss flips<br/>12% toss_decision, 5% toss_winner<br/>Recompute bat_first_team & bowl_first_team"]
    D --> E["Predict target_runs & win probabilities"]
    E --> B
    B --> F["Aggregate Results<br/>Target Distribution, Win % Donut, Feature Importances"]
```

>>>>>>> dev
---

## Application Interfaces

### 1. Full Streamlit App (Primary)

<<<<<<< HEAD
**File:** `app_streamlit_full.py` (635 lines)

This is the **main application** with two modes accessible via sidebar radio buttons.

#### Mode A: Predict and Simulate

| Section | What It Does |
|:--------|:-------------|
| **Team Selection** | Dropdowns populated from CSV data (or fallback list of 8 teams) |
| **Match Config** | Venue (text input), toss decision (bat/field), season, month |
| **Quick Predict** | Single-point prediction with target, margin, winner, and win probabilities |
| **Monte Carlo** | Configurable simulations (50-2,000) with noise level control |
| **Results Panel** | Single-point metrics + simulation summary stats in JSON |
| **Win Donut** | Interactive Plotly donut chart of simulated win split |
| **Distributions** | Dual histogram+boxplot figures for both target and margin |
| **Feature Importance** | Horizontal bar chart of top contributing features |

#### Mode B: Analytics Dashboard

A comprehensive historical analytics view - see [Analytics Dashboard](#analytics-dashboard) section below.

**Run command:**
=======
**File:** `app_streamlit_full.py`

- **Predict & Simulate Mode:** Team dropdowns (guarding against identical teams), venue selector with automatic city lookup, toss winner/decision, match type, season, month, single-point prediction, Monte Carlo target distribution histogram+boxplot, simulated win % donut, and feature importance charts for both models.
- **Analytics Dashboard Mode:** Historical IPL insights + precomputed 2023-2024 model benchmarks.
>>>>>>> dev

```bash
streamlit run app_streamlit_full.py
```

<<<<<<< HEAD
### 2. Alternate Interfaces

Located in the `Alternates/` directory. These provide simpler or different ways to interact with the same trained models.

#### a) Basic Streamlit

**File:** `Alternates/app_streamlit.py` (59 lines)

Minimal Streamlit UI with text inputs for teams/venue, a single "Predict" button, and clean output of target, margin, and win probability. No Monte Carlo, no analytics.

```bash
streamlit run Alternates/app_streamlit.py
```

#### b) Analytics Streamlit

**File:** `Alternates/app_streamlit_analytics.py` (282 lines)

Mid-tier version with sidebar inputs, Monte Carlo simulation, distribution histograms, feature importances, and a donut chart - but without the full analytics dashboard tab.

```bash
streamlit run Alternates/app_streamlit_analytics.py
```

#### c) Flask Web App

**File:** `Alternates/app_flask.py` (74 lines)

Lightweight Flask server with an HTML form. Submit team names and venue, get predictions rendered as simple HTML. Good for embedding or API-style usage.

```bash
python Alternates/app_flask.py
# Opens at http://127.0.0.1:5000
```

#### d) CLI Predictor

**File:** `Alternates/cli_predict.py` (71 lines)

Interactive terminal-based predictor. Prompts for team names, venue, and toss decision via `input()`, then prints formatted prediction to stdout.

```bash
python Alternates/cli_predict.py
```
=======
### 2. Alternate Interfaces (`Alternates/`)

All alternate scripts resolve models and CSV paths relative to the repository root so they run from either the root directory or inside `Alternates/`.

| Interface | File | Command |
|:----------|:-----|:--------|
| **Analytics Streamlit** | `Alternates/app_streamlit_analytics.py` | `streamlit run Alternates/app_streamlit_analytics.py` |
| **Basic Streamlit** | `Alternates/app_streamlit.py` | `streamlit run Alternates/app_streamlit.py` |
| **Flask Web App** | `Alternates/app_flask.py` | `python Alternates/app_flask.py` |
| **CLI Predictor** | `Alternates/cli_predict.py` | `python Alternates/cli_predict.py` |
>>>>>>> dev

---

## Analytics Dashboard

<<<<<<< HEAD
The analytics dashboard (Mode B in the full app) provides deep historical insights from the IPL dataset.

### All 9 Visualisations

| No. | Chart Name | Chart Type | What It Shows |
|:----|:-----------|:-----------|:--------------|
| 1 | **Top-Level Stats** | Metric cards | Total matches, average target runs, average result margin |
| 2 | **Model R² Comparison** | Bar chart | R² scores for saved model vs baseline (mean predictor) |
| 3 | **Home vs Away Counts** | Donut chart | Overall proportion of home vs away matches |
| 4 | **Target Runs Trend** | Line chart | Average target runs per season over time |
| 5 | **Result Margins Distribution** | Histogram + Boxplot | Spread of victory margins with trimming controls |
| 6 | **Head-to-Head Heatmap** | Heatmap | Win rate matrix: every team vs every opponent |
| 7 | **Home vs Away Wins per Team** | Grouped bar chart | Each team's home wins vs away wins side by side |
| 8 | **Result Type per Year** | Stacked bar chart | Yearly breakdown: wins by runs vs wickets vs other |
| 9 | **Bat-First Advantage** | Line chart + stat | Historical bat-first win percentage trend across seasons |

### Data Handling

- **Default:** Loads `IPL_2008-2024.csv` from the working directory
- **Upload:** Users can upload a custom CSV via the sidebar file uploader
- **Auto-parsing:** Dates are parsed, `year` and `month` are extracted automatically
- **Graceful degradation:** Charts show informational messages if expected columns are absent
=======
The Analytics Dashboard (Mode B in `app_streamlit_full.py`) includes:

1. **Top-level stats** - match count, mean target runs, mean result margin
2. **Held-out model comparison** - target runs MAE/R² and winner accuracy/Macro F1 vs baselines from `model_results.json`, plus on-demand causal R²/MAE evaluation
3. **Home vs Away wins donut** - city-aware home vs away/neutral win counts
4. **Target runs trend per season** - showing the 2023-2024 scoring surge
5. **Historical result margins** - separate tabs for wins by runs vs wins by wickets
6. **Symmetric head-to-head heatmap** - win rate of row team vs column opponent
7. **Home vs Away wins per team** - grouped bar chart across canonicalized teams
8. **Match result types per year** - stacked bar chart (runs, wickets, tie, no result)
9. **Bat-first vs Chase-first trend** - yearly bat-first win percentage
>>>>>>> dev

---

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
<<<<<<< HEAD
- pip (Python package manager)
=======
- `pip`
>>>>>>> dev

### Step 1: Clone the Repository

```bash
<<<<<<< HEAD
git clone https://github.com/shaawtymaker/IPL-PREDICTOR-.git
=======
git clone https://github.com/Akki-74/IPL-PREDICTOR-.git
>>>>>>> dev
cd IPL-PREDICTOR-
```

### Step 2: Install Dependencies

```bash
<<<<<<< HEAD
pip install pandas numpy scikit-learn xgboost joblib streamlit plotly flask
```

<details>
<summary>📦 Click to see full dependency list with roles</summary>
=======
pip install -r requirements.txt
```

<details>
<summary>📦 Click to see full dependency list</summary>
>>>>>>> dev

<br/>

| Package | Minimum Version | Role |
|:--------|:----------------|:-----|
<<<<<<< HEAD
| `pandas` | 1.5+ | Data loading, manipulation, feature engineering |
| `numpy` | 1.23+ | Numerical operations, Monte Carlo noise generation |
| `scikit-learn` | 1.2+ | ML pipelines, preprocessing, models, metrics |
| `xgboost` | 1.7+ | XGBRegressor for multi-output regression |
| `joblib` | 1.2+ | Model serialization and deserialization |
| `streamlit` | 1.28+ | Interactive web UI framework |
| `plotly` | 5.15+ | Interactive charts (histograms, heatmaps, pies, bars) |
| `flask` | 2.3+ | Lightweight web server (alternate interface only) |
=======
| `pandas` | 1.5.0+ | Data loading, causal feature engineering |
| `numpy` | 1.23.0+ | Numerical operations, Monte Carlo noise |
| `scikit-learn` | 1.2.0+ | Pipelines, preprocessing, Ridge/RF/GB models, metrics |
| `xgboost` | 1.7.0+ | XGBRegressor and XGBClassifier benchmarks |
| `joblib` | 1.2.0+ | Model serialization |
| `streamlit` | 1.50.0+ | Interactive web UI |
| `plotly` | 5.15.0+ | Interactive charts |
| `flask` | 2.3.0+ | Lightweight web form alternate |
>>>>>>> dev

</details>

### Step 3: Train the Models (Optional)

<<<<<<< HEAD
Pre-trained model files are included in the repo. If you want to retrain from scratch:
=======
Pre-trained model files (`best_pipeline.joblib`, `winner_pipeline.joblib`) and `model_results.json` are included. To retrain from scratch:
>>>>>>> dev

```bash
python ipl.py
```

<<<<<<< HEAD
This will:
1. Load and preprocess `IPL_2008-2024.csv`
2. Engineer features (win ratios, home flags, toss advantage)
3. Train 3 regression models + 1 classification model
4. Print comparative metrics for all models
5. Save `best_pipeline.joblib` and `winner_pipeline.joblib`

=======
>>>>>>> dev
### Step 4: Launch the Application

```bash
streamlit run app_streamlit_full.py
```

<<<<<<< HEAD
The app will open in your default browser at `http://localhost:8501`.

=======
>>>>>>> dev
---

## Usage

<<<<<<< HEAD
### Quick Prediction

1. Launch the app and select **Predict & Simulate** mode in the sidebar
2. Choose **Team 1** and **Team 2** from the dropdowns
3. Enter the **venue** name
4. Set **toss decision** (bat/field), **season**, and **month**
5. Click **Quick predict (single)** for instant results

### Monte Carlo Simulation

1. Adjust the **Simulations** slider (50 to 2,000)
2. Set the **Noise level** (0.0 to 0.2) to control perturbation width
3. Click **Predict & Run Simulations**
4. Explore the donut chart, distribution histograms, and feature importance chart

### Analytics Dashboard

1. Switch to **Analytics Dashboard** mode via the sidebar
2. Ensure `IPL_2008-2024.csv` is in the working directory (or upload one)
3. Scroll through the suite of interactive charts
4. Toggle **Show full range** on the margins distribution for the unclipped view
5. Click **Compute R² now** to evaluate model performance against the dataset

### CLI Quick Test

```
=======
```text
>>>>>>> dev
$ python Alternates/cli_predict.py

IPL MATCH PREDICTOR - CLI MODE
Enter Team 1: Mumbai Indians
Enter Team 2: Chennai Super Kings
Enter Venue: Wankhede Stadium
<<<<<<< HEAD
Toss Decision (bat/field): field

----- MATCH PREDICTION -----
Match: Mumbai Indians vs Chennai Super Kings
Venue: Wankhede Stadium
Predicted Target Score: 168
Mumbai Indians is predicted to win by 4 wickets (~24 balls left).

Win Probability:
Mumbai Indians: 62.3%
Chennai Super Kings: 37.7%
=======
Enter City (optional, auto-detected if blank):
Toss Winner (default Mumbai Indians): Mumbai Indians
Toss Decision (bat/field): bat

----- MATCH PREDICTION -----
Match: Mumbai Indians vs Chennai Super Kings
Venue: Wankhede Stadium (Mumbai)
Predicted Target Score: 177 runs
Predicted Winner: Mumbai Indians

Win Probability:
Mumbai Indians: 56.2%
Chennai Super Kings: 43.8%
>>>>>>> dev
------------------------------
```

---

## Project Structure

<<<<<<< HEAD
```
IPL-PREDICTOR-/
│
├── ipl.py                            # Model training script
│                                     #   - Data loading and cleaning
│                                     #   - Feature engineering
│                                     #   - 3-model comparison (XGBoost, RF, GBR)
│                                     #   - Winner classification model
│                                     #   - Example predictions
│                                     #   - Model serialization
│
├── app_streamlit_full.py             # Primary application (635 lines)
│                                     #   - Model and CSV loading (cached)
│                                     #   - Match row builder
│                                     #   - Monte Carlo simulation engine
│                                     #   - Distribution plotting helper
│                                     #   - Predict & Simulate tab
│                                     #   - Analytics Dashboard tab
│
├── IPL_2008-2024.csv                 # Dataset (1,095 matches, 20 columns)
├── best_pipeline.joblib              # Trained regression pipeline (~15 MB)
├── winner_pipeline.joblib            # Trained classification pipeline (~4 MB)
│
└── Alternates/
    ├── app_streamlit.py              # Basic Streamlit predictor (59 lines)
    ├── app_streamlit_analytics.py    # Mid-tier with Monte Carlo (282 lines)
    ├── app_flask.py                  # Flask web form (74 lines)
    └── cli_predict.py                # Terminal CLI predictor (71 lines)
=======
```text
IPL-PREDICTOR-/
│
├── ipl_utils.py                      # Shared causal feature engineering, team aliases, home mapping
├── ipl.py                            # Time-ordered training, CV selection, holdout evaluation
├── app_streamlit_full.py             # Primary Streamlit app (Predict & Simulate + Analytics Dashboard)
├── IPL_2008-2024.csv                 # Dataset (1,095 matches, 20 columns)
├── best_pipeline.joblib              # Trained target_runs Ridge pipeline
├── winner_pipeline.joblib            # Trained GradientBoostingClassifier winner pipeline
├── model_results.json                # Precomputed 2023-2024 holdout metrics & baselines
├── requirements.txt                  # Python package dependencies
├── .gitignore                        # Git ignore rules
│
└── Alternates/
    ├── app_streamlit.py              # Minimal Streamlit predictor
    ├── app_streamlit_analytics.py    # Mid-tier Streamlit with Monte Carlo
    ├── app_flask.py                  # Flask web form interface
    └── cli_predict.py                # Interactive CLI predictor
>>>>>>> dev
```

---

## Technical Deep Dive

<<<<<<< HEAD
### Preprocessing Pipeline (sklearn)

```python
ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
           ['city', 'match_type', 'team1', 'team2', 'toss_winner',
            'toss_decision', 'venue']),
    ('num', StandardScaler(),
           ['season', 'year', 'month', 'team1_win_ratio', 'team2_win_ratio',
            'team1_is_home', 'team2_is_home', 'toss_advantage'])
])
```

The `OneHotEncoder` with `handle_unknown='ignore'` ensures that new teams or venues not seen during training do not crash inference. They simply get a zero vector for that categorical slot.

### Home Advantage Heuristic

```python
team1_is_home = 1 if team1.split()[0].lower() in venue.lower() else 0
```

Checks if the **first word** of the team name (e.g., "Mumbai" from "Mumbai Indians") appears in the venue string. For example:
- "Mumbai" in "DY Patil Stadium, Mumbai" = **match (home)**
- "Mumbai" in "Wankhede Stadium" = **no match (away)**

This is a simple heuristic and may not always be accurate, but provides a useful signal.

### Margin Interpretation Logic

The predicted margin is contextually interpreted based on the toss decision:

| Toss Decision | Interpretation | Margin Unit | Clamping |
|:--------------|:---------------|:------------|:---------|
| **bat** | Team batting first set a target | Runs | None |
| **field** | Team bowling first defended | Wickets | Clamped to 1-10 |

When the margin is in wickets, an approximate balls-left estimate is computed as `wickets x 6`.
=======
### Why Symmetrize `(team1, team2)` in Training?

In `IPL_2008-2024.csv`, `team1` represented the home team in 2008-2017 (~50% batting first) and switched to always represent the batting-first team in 2018-2024 (100% batting first). Training a classifier directly on raw rows causes it to overfit `team1` slot ordering. Duplicating each training match in 2008-2022 with `(team1, team2)` swapped ensures order-consistent predictions while leaving the 144 held-out 2023-2024 evaluation matches untouched.
>>>>>>> dev

### Streamlit Caching Strategy

| Decorator | Used For | TTL |
|:----------|:---------|:----|
<<<<<<< HEAD
| `@st.cache_resource` | Model loading (heavy `.joblib` files) | Permanent (app lifetime) |
| `@st.cache_data` | CSV parsing, team list extraction | Permanent |
| `@st.cache_data(ttl=3600)` | R² computation (expensive operation) | 1 hour |

### Distribution Plotting Helper

The `plot_distribution_with_box()` function creates publication-quality Plotly figures with:

- **Freedman-Diaconis binning** - automatic optimal bin count based on IQR
- **Percentile trimming** - removes extreme outliers (configurable, default 5th-95th)
- **Dual-panel layout** - histogram on top (78% height) + boxplot on bottom (22%)
- **Mean/median reference lines** - orange dashed line (mean) and green dotted line (median)
- **Outlier annotation** - transparent overlay showing how many data points were clipped
=======
| `@st.cache_resource` | Loading `.joblib` model pipelines | App lifetime |
| `@st.cache_data` | CSV parsing and canonicalization | App lifetime |
| `@st.cache_data(ttl=3600)` | On-demand causal target-runs evaluation | 1 hour |
>>>>>>> dev

---

## Limitations and Future Work

### Current Limitations

| Limitation | Description |
|:-----------|:------------|
<<<<<<< HEAD
| **No ball-by-ball data** | Predictions are match-level only; no over-by-over modeling |
| **Home advantage heuristic** | Simple string matching; doesn't handle neutral venues or franchise relocations |
| **Static team strength** | Win ratios computed across all historical data, not season-specific or form-weighted |
| **No player-level features** | Team composition, player form, injuries, and playing XI are not modeled |
| **Toss advantage leakage** | `toss_advantage` flag uses actual match winner during training (potential data leakage) |

### Potential Enhancements

- [ ] **Rolling team form** - Compute win ratios over sliding windows (last N matches)
- [ ] **Player impact scores** - Incorporate key player availability and form
- [ ] **Venue-specific models** - Train separate models per venue cluster
- [ ] **Live score integration** - Extend to live match prediction with ball-by-ball streaming
- [ ] **Hyperparameter tuning** - Add GridSearchCV or Optuna for systematic optimization
- [ ] **Model explainability** - Integrate SHAP values for individual prediction explanations
- [ ] **Docker deployment** - Containerize for one-command cloud deployment
- [ ] **FastAPI endpoint** - RESTful API for programmatic access

---

## License

This project is open source and available for educational and research purposes.

---

**Built with ❤️ for cricket analytics**

*If you find this project useful, consider giving it a ⭐ on GitHub!*
=======
| **No player-level data** | Auction changes, injuries, Impact Player usage, and playing XI strength are unobserved |
| **No ball-by-ball state** | Pre-match prediction only; powerplay/death-over matchups are not modeled |
| **Scoring era shift** | 2023-2024 average target runs rose +24.4 runs above 2008-2022, limiting pre-2023 R² |
| **Match-outcome ceiling** | Pre-match team/venue stats alone achieve ~54% accuracy, comparable to prior win-ratio heuristics |

### Potential Enhancements

- [ ] **Rolling recent form (last N matches) & venue-era weighting** to adapt faster to rule changes
- [ ] **Player / auction ELO ratings** derived from ball-by-ball Cricsheet data
- [ ] **FastAPI / Docker deployment** for containerized serving
>>>>>>> dev
