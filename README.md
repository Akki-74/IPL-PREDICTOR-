# 🏏 IPL Match Predictor & Analytics Suite

**Machine Learning-powered IPL match outcome prediction with Monte Carlo simulation and interactive analytics**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-latest-006600)](https://xgboost.readthedocs.io)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com)

> Predict match winners and first-innings target scores for any IPL matchup using leak-free, time-ordered ML pipelines trained on **2008-2022** IPL data and evaluated on held-out **2023-2024** matches. Explore uncertainty via Monte Carlo simulation and historical trends through an interactive Plotly dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Project Architecture](#project-architecture)
- [Dataset](#dataset)
- [Leakage Fixes and Evaluation Results](#leakage-fixes-and-evaluation-results)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Monte Carlo Simulation Engine](#monte-carlo-simulation-engine)
- [Application Interfaces](#application-interfaces)
- [Analytics Dashboard](#analytics-dashboard)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technical Deep Dive](#technical-deep-dive)
- [Limitations](#limitations)
- [License](#license)

---

## Overview

This project is an end-to-end machine learning system that:

1. **Trains** regression and classification models on chronologically ordered IPL match data (**2008-2022** train, **2023-2024** held-out test) with strictly causal pre-match features
2. **Predicts** two clean pre-match outcomes for any hypothetical IPL matchup:
   - **Target score (`target_runs`)** - first-innings target in runs
   - **Match winner** - with win probabilities via `predict_proba()`
3. **Simulates** match uncertainty via a **Monte Carlo engine** that perturbs team win ratios and toss scenarios
4. **Visualises** historical IPL analytics through an interactive dashboard with Plotly charts

---

## Key Features

| Feature | Description |
|:--------|:------------|
| 🤖 **Time-Series Model Selection** | Compares Ridge, XGBoost, Random Forest, and Gradient Boosting via 5-fold `TimeSeriesSplit` CV on 2008-2022 |
| 🎯 **Leak-Free Causal Features** | Chronological prior-only team win ratios, causal venue/league scoring baselines, city-aware home flags, franchise alias mapping |
| 🎲 **Monte Carlo Simulation** | 50 to 2,000 perturbed simulations to quantify score and win-probability uncertainty |
| 📊 **Interactive Analytics** | Symmetric head-to-head heatmap, home/away splits, scoring era trends, runs/wickets margin tabs, bat-first win rates |
| 📈 **Rich Visualisations** | Trimmed histograms with boxplots, donut charts, line trends, stacked bars, heatmaps via Plotly |
| 🚀 **Multiple Interfaces** | Full Streamlit app, analytics Streamlit, basic Streamlit, Flask form app, and CLI |
| 📤 **CSV Upload Support** | Upload your own IPL CSV to refresh analytics on new data |

---

## Project Architecture

```mermaid
graph TD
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
```

---

## Dataset

**File:** `IPL_2008-2024.csv`

| Property | Value |
|:---------|:------|
| **Raw Records** | 1,095 matches across 17 seasons (2008 to 2024) |
| **Filtered Records** | 1,076 completed non-super-over matches (`super_over == 'N'` with valid `target_runs` and `winner`) |
| **Train / Test Split** | Time-ordered: **932** matches (2008-2022) / **144** matches (2023-2024) |
| **Columns** | 20 |

### Dataset Schema

| Column | Type | Description |
|:-------|:-----|:------------|
| `id` | int | Unique match identifier |
| `season` | int | IPL season year (2008-2024) |
| `city` | str | City where the match was played |
| `date` | date | Match date (YYYY-MM-DD) |
| `match_type` | str | League, Playoff, Qualifier, Eliminator, Final |
| `player_of_match` | str | Player of the match |
| `venue` | str | Stadium name |
| `team1` | str | First team listed |
| `team2` | str | Second team listed |
| `toss_winner` | str | Team that won the toss |
| `toss_decision` | str | `bat` or `field` |
| `winner` | str | Match winner |
| `result` | str | Win type - `runs`, `wickets`, `tie`, or `no result` |
| `result_margin` | mixed | Numeric margin of victory |
| `target_runs` | int | First innings total + 1 (target for chasing team) |
| `target_overs` | float | Overs available for chasing team |
| `super_over` | str | `Y` or `N` |
| `method` | str | `D/L` if Duckworth-Lewis was applied, else `NA` |
| `umpire1` | str | On-field umpire 1 |
| `umpire2` | str | On-field umpire 2 |

---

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

### Data Preprocessing

```mermaid
graph TD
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

---

## Monte Carlo Simulation Engine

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

---

## Application Interfaces

### 1. Full Streamlit App (Primary)

**File:** `app_streamlit_full.py`

- **Predict & Simulate Mode:** Team dropdowns (guarding against identical teams), venue selector with automatic city lookup, toss winner/decision, match type, season, month, single-point prediction, Monte Carlo target distribution histogram+boxplot, simulated win % donut, and feature importance charts for both models.
- **Analytics Dashboard Mode:** Historical IPL insights + precomputed 2023-2024 model benchmarks.

```bash
streamlit run app_streamlit_full.py
```

### 2. Alternate Interfaces (`Alternates/`)

All alternate scripts resolve models and CSV paths relative to the repository root so they run from either the root directory or inside `Alternates/`.

| Interface | File | Command |
|:----------|:-----|:--------|
| **Analytics Streamlit** | `Alternates/app_streamlit_analytics.py` | `streamlit run Alternates/app_streamlit_analytics.py` |
| **Basic Streamlit** | `Alternates/app_streamlit.py` | `streamlit run Alternates/app_streamlit.py` |
| **Flask Web App** | `Alternates/app_flask.py` | `python Alternates/app_flask.py` |
| **CLI Predictor** | `Alternates/cli_predict.py` | `python Alternates/cli_predict.py` |

---

## Analytics Dashboard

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

---

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
- `pip`

### Step 1: Clone the Repository

```bash
git clone https://github.com/Akki-74/IPL-PREDICTOR-.git
cd IPL-PREDICTOR-
```

### Step 2: Create and Activate a Python Virtual Environment

Creating an isolated virtual environment avoids dependency conflicts with other Python projects (`.venv/` is already excluded in `.gitignore`).

**Create the virtual environment:**

```bash
python -m venv .venv
```

**Activate it:**

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
  *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once first.)*

- **Windows (Command Prompt / CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Once activated, your terminal prompt will show `(.venv)` at the beginning.

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

<details>
<summary>📦 Click to see full dependency list</summary>

<br/>

| Package | Minimum Version | Role |
|:--------|:----------------|:-----|
| `pandas` | 1.5.0+ | Data loading, causal feature engineering |
| `numpy` | 1.23.0+ | Numerical operations, Monte Carlo noise |
| `scikit-learn` | 1.2.0+ | Pipelines, preprocessing, Ridge/RF/GB models, metrics |
| `xgboost` | 1.7.0+ | XGBRegressor and XGBClassifier benchmarks |
| `joblib` | 1.2.0+ | Model serialization |
| `streamlit` | 1.50.0+ | Interactive web UI |
| `plotly` | 5.15.0+ | Interactive charts |
| `flask` | 2.3.0+ | Lightweight web form alternate |

</details>

### Step 4: Train the Models (Optional)

Pre-trained model files (`best_pipeline.joblib`, `winner_pipeline.joblib`) and `model_results.json` are included. To retrain from scratch:

```bash
python ipl.py
```

### Step 5: Launch the Application

```bash
streamlit run app_streamlit_full.py
```

---

## Usage

```text
$ python Alternates/cli_predict.py

IPL MATCH PREDICTOR - CLI MODE
Enter Team 1: Mumbai Indians
Enter Team 2: Chennai Super Kings
Enter Venue: Wankhede Stadium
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
------------------------------
```

---

## Project Structure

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
```

---

## Technical Deep Dive

### Why Symmetrize `(team1, team2)` in Training?

In `IPL_2008-2024.csv`, `team1` represented the home team in 2008-2017 (~50% batting first) and switched to always represent the batting-first team in 2018-2024 (100% batting first). Training a classifier directly on raw rows causes it to overfit `team1` slot ordering. Duplicating each training match in 2008-2022 with `(team1, team2)` swapped ensures order-consistent predictions while leaving the 144 held-out 2023-2024 evaluation matches untouched.

### Streamlit Caching Strategy

| Decorator | Used For | TTL |
|:----------|:---------|:----|
| `@st.cache_resource` | Loading `.joblib` model pipelines | App lifetime |
| `@st.cache_data` | CSV parsing and canonicalization | App lifetime |
| `@st.cache_data(ttl=3600)` | On-demand causal target-runs evaluation | 1 hour |

---

## Limitations

| Limitation | Description |
|:-----------|:------------|
| **No player-level data** | Auction changes, injuries, Impact Player usage, and playing XI strength are unobserved |
| **No ball-by-ball state** | Pre-match prediction only; powerplay/death-over matchups are not modeled |
| **Scoring era shift** | 2023-2024 average target runs rose +24.4 runs above 2008-2022, limiting pre-2023 R² |
| **Match-outcome ceiling** | Pre-match team/venue stats alone achieve ~54% accuracy, comparable to prior win-ratio heuristics |

---

## License

This project is open source and available for educational and research purposes.

---

**Built with ❤️ for cricket analytics**

*If you find this project useful, consider giving it a ⭐ on GitHub!*
