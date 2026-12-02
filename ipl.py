import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ipl_utils import (
    CLASSIFIER_CAT_COLS,
    CLASSIFIER_NUM_COLS,
    DEFAULT_CSV_PATH,
    MODEL_BP_PATH,
    MODEL_RESULTS_PATH,
    MODEL_WP_PATH,
    REGRESSION_CAT_COLS,
    REGRESSION_NUM_COLS,
    build_causal_dataset,
    build_match_row,
    compute_inference_context,
    extract_feature_importances,
    predict_target_runs,
)


def make_preprocessor(cat_cols, num_cols):
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )


def symmetrize_winner_data(df):
    """Duplicate training rows with (team1, team2) swapped to remove CSV listing-order bias."""
    swapped = df.copy()
    swapped["team1"], swapped["team2"] = df["team2"], df["team1"]
    swapped["team1_win_ratio"], swapped["team2_win_ratio"] = df["team2_win_ratio"], df["team1_win_ratio"]
    swapped["team1_is_home"], swapped["team2_is_home"] = df["team2_is_home"], df["team1_is_home"]
    swapped["win_ratio_diff"] = -df["win_ratio_diff"]
    combined = pd.concat([df, swapped], ignore_index=True)
    y = (combined["winner"] == combined["team1"]).astype(int)
    return combined, y


def predict_match_outcome(best_pipeline, winner_pipeline, match_data):
    """Predict target score and match winner probabilities for a single pre-match dictionary."""
    match_df = pd.DataFrame([match_data])
    predicted_runs = float(predict_target_runs(best_pipeline, match_df)[0])
    win_prob = winner_pipeline.predict_proba(match_df)[0]
    predicted_winner_is_team1 = int(winner_pipeline.predict(match_df)[0])

    team1 = match_data["team1"]
    team2 = match_data["team2"]
    predicted_winner = team1 if predicted_winner_is_team1 == 1 else team2

    return {
        "predicted_target": int(round(predicted_runs)),
        "predicted_winner": predicted_winner,
        "team1_win_probability": f"{win_prob[1]:.1%}",
        "team2_win_probability": f"{win_prob[0]:.1%}",
        "formatted_prediction": (
            f"Predicted target score: {int(round(predicted_runs))} runs. "
            f"Predicted winner: {predicted_winner} "
            f"(Win probability: {win_prob[1]:.1%} for {team1}, {win_prob[0]:.1%} for {team2})"
        ),
    }


def main():
    raw_df = pd.read_csv(DEFAULT_CSV_PATH)
    print("Raw dataset shape:", raw_df.shape)

    # Build strictly causal features (removes toss_advantage and future-match win-ratio leaks)
    data = build_causal_dataset(raw_df)
    data = data[data["super_over"] == "N"].copy()
    data = data.dropna(subset=["target_runs", "winner"]).copy()

    # Time-ordered split: Train on 2008-2022, evaluate on held-out 2023-2024
    train_df = data[data["season"] <= 2022].reset_index(drop=True)
    test_df = data[data["season"] >= 2023].reset_index(drop=True)
    print(f"\nFiltered matches (super_over == 'N', valid target & winner): {len(data)}")
    print(f"Time-ordered split -> Train (2008-2022): {len(train_df)} | Test (2023-2024): {len(test_df)}")
    print(f"Mean target_runs -> Train: {train_df['target_runs'].mean():.2f} | Test: {test_df['target_runs'].mean():.2f}")

    tscv = TimeSeriesSplit(n_splits=5)

    # ------------------------------------------------------------------
    # 1. Target Runs Regression (single-output; mixed runs/wickets margin head dropped)
    # ------------------------------------------------------------------
    print("\n=== Target Runs Regression (TimeSeriesSplit CV on 2008-2022 -> Test 2023-2024) ===")
    X_reg_train = train_df[REGRESSION_CAT_COLS + REGRESSION_NUM_COLS]
    y_reg_train = train_df["target_runs"].astype(float)
    X_reg_test = test_df[REGRESSION_CAT_COLS + REGRESSION_NUM_COLS]
    y_reg_test = test_df["target_runs"].astype(float)

    reg_factories = {
        "Ridge": lambda: Ridge(alpha=100.0),
        "XGBoost": lambda: xgb.XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.03, subsample=0.8, random_state=42
        ),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42
        ),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.03, random_state=42
        ),
    }

    reg_results = {}
    reg_pipelines = {}
    for name, make_model in reg_factories.items():
        pipe = Pipeline([
            ("preprocessor", make_preprocessor(REGRESSION_CAT_COLS, REGRESSION_NUM_COLS)),
            ("model", make_model()),
        ])
        cv_r2 = float(cross_val_score(pipe, X_reg_train, y_reg_train, cv=tscv, scoring="r2").mean())
        cv_mae = float(-cross_val_score(pipe, X_reg_train, y_reg_train, cv=tscv, scoring="neg_mean_absolute_error").mean())
        pipe.fit(X_reg_train, y_reg_train)
        y_pred = pipe.predict(X_reg_test)
        test_r2 = float(r2_score(y_reg_test, y_pred))
        test_mae = float(mean_absolute_error(y_reg_test, y_pred))
        test_mse = float(mean_squared_error(y_reg_test, y_pred))
        reg_results[name] = {
            "cv_r2": cv_r2,
            "cv_mae": cv_mae,
            "test_r2": test_r2,
            "test_mae": test_mae,
            "test_mse": test_mse,
        }
        reg_pipelines[name] = pipe
        print(
            f"  {name:16s} | CV R2: {cv_r2:.4f}, CV MAE: {cv_mae:.2f} | "
            f"Test R2: {test_r2:.4f}, Test MAE: {test_mae:.2f}"
        )

    baseline_target_pred = np.full(len(y_reg_test), float(y_reg_train.mean()))
    baseline_target_r2 = float(r2_score(y_reg_test, baseline_target_pred))
    baseline_target_mae = float(mean_absolute_error(y_reg_test, baseline_target_pred))
    print(
        f"  {'TrainMeanBase':16s} | Train Mean={y_reg_train.mean():.2f} | "
        f"Test R2: {baseline_target_r2:.4f}, Test MAE: {baseline_target_mae:.2f}"
    )

    best_reg_name = max(reg_results, key=lambda k: reg_results[k]["cv_r2"])
    best_pipeline = reg_pipelines[best_reg_name]
    print(
        f"\nSelected Regression Model (by 2008-2022 CV R2): {best_reg_name} "
        f"(Test R2={reg_results[best_reg_name]['test_r2']:.4f}, "
        f"Test MAE={reg_results[best_reg_name]['test_mae']:.2f})"
    )

    # ------------------------------------------------------------------
    # 2. Winner Classification (symmetrized training pairs, CV-selected)
    # ------------------------------------------------------------------
    print("\n=== Winner Classification (TimeSeriesSplit CV on 2008-2022 -> Test 2023-2024) ===")
    X_clf_test = test_df[CLASSIFIER_CAT_COLS + CLASSIFIER_NUM_COLS]
    y_clf_test = (test_df["winner"] == test_df["team1"]).astype(int)

    clf_factories = {
        "GradientBoostingClassifier": lambda: GradientBoostingClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42
        ),
        "XGBClassifier": lambda: xgb.XGBClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42, eval_metric="logloss"
        ),
        "RandomForestClassifier": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=10, random_state=42
        ),
        "LogisticRegression": lambda: LogisticRegression(C=0.2, max_iter=1000, random_state=42),
    }

    clf_results = {}
    clf_pipelines = {}
    for name, make_model in clf_factories.items():
        fold_accs, fold_losses = [], []
        for tr_idx, val_idx in tscv.split(train_df):
            df_tr_sym, y_tr_sym = symmetrize_winner_data(train_df.iloc[tr_idx])
            df_val = train_df.iloc[val_idx]
            y_val = (df_val["winner"] == df_val["team1"]).astype(int)
            fold_pipe = Pipeline([
                ("preprocessor", make_preprocessor(CLASSIFIER_CAT_COLS, CLASSIFIER_NUM_COLS)),
                ("model", make_model()),
            ])
            fold_pipe.fit(df_tr_sym[CLASSIFIER_CAT_COLS + CLASSIFIER_NUM_COLS], y_tr_sym)
            fold_accs.append(accuracy_score(y_val, fold_pipe.predict(df_val[CLASSIFIER_CAT_COLS + CLASSIFIER_NUM_COLS])))
            fold_losses.append(log_loss(y_val, fold_pipe.predict_proba(df_val[CLASSIFIER_CAT_COLS + CLASSIFIER_NUM_COLS])))

        df_full_sym, y_full_sym = symmetrize_winner_data(train_df)
        pipe = Pipeline([
            ("preprocessor", make_preprocessor(CLASSIFIER_CAT_COLS, CLASSIFIER_NUM_COLS)),
            ("model", make_model()),
        ])
        pipe.fit(df_full_sym[CLASSIFIER_CAT_COLS + CLASSIFIER_NUM_COLS], y_full_sym)
        y_pred = pipe.predict(X_clf_test)

        metrics = {
            "cv_accuracy": float(np.mean(fold_accs)),
            "cv_log_loss": float(np.mean(fold_losses)),
            "test_accuracy": float(accuracy_score(y_clf_test, y_pred)),
            "precision_class1": float(precision_score(y_clf_test, y_pred, pos_label=1, zero_division=0)),
            "recall_class1": float(recall_score(y_clf_test, y_pred, pos_label=1, zero_division=0)),
            "f1_class1": float(f1_score(y_clf_test, y_pred, pos_label=1, zero_division=0)),
            "precision_macro": float(precision_score(y_clf_test, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_clf_test, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_clf_test, y_pred, average="macro", zero_division=0)),
        }
        clf_results[name] = metrics
        clf_pipelines[name] = pipe
        print(
            f"  {name:26s} | CV Acc: {metrics['cv_accuracy']:.4f} (loss {metrics['cv_log_loss']:.4f}) | "
            f"Test Acc: {metrics['test_accuracy']:.4f} | Class1 P/R/F1: "
            f"{metrics['precision_class1']:.4f}/{metrics['recall_class1']:.4f}/{metrics['f1_class1']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f}"
        )

    best_clf_name = max(clf_results, key=lambda k: (clf_results[k]["cv_accuracy"], -clf_results[k]["cv_log_loss"]))
    winner_pipeline = clf_pipelines[best_clf_name]
    y_best_pred = winner_pipeline.predict(X_clf_test)
    print(f"\nSelected Winner Classifier (by 2008-2022 CV): {best_clf_name}")
    print(classification_report(y_clf_test, y_best_pred, target_names=["Team 2 wins (0)", "Team 1 wins (1)"], digits=4))

    # Baselines on held-out 2023-2024
    majority_class = int((train_df["winner"] == train_df["team1"]).astype(int).mode()[0])
    y_maj = np.full(len(y_clf_test), majority_class)
    y_wr = (test_df["team1_win_ratio"] >= test_df["team2_win_ratio"]).astype(int)

    clf_baselines = {
        "majority_class": {
            "accuracy": float(accuracy_score(y_clf_test, y_maj)),
            "precision_class1": float(precision_score(y_clf_test, y_maj, pos_label=1, zero_division=0)),
            "recall_class1": float(recall_score(y_clf_test, y_maj, pos_label=1, zero_division=0)),
            "f1_class1": float(f1_score(y_clf_test, y_maj, pos_label=1, zero_division=0)),
            "f1_macro": float(f1_score(y_clf_test, y_maj, average="macro", zero_division=0)),
        },
        "higher_prior_win_ratio": {
            "accuracy": float(accuracy_score(y_clf_test, y_wr)),
            "precision_class1": float(precision_score(y_clf_test, y_wr, pos_label=1, zero_division=0)),
            "recall_class1": float(recall_score(y_clf_test, y_wr, pos_label=1, zero_division=0)),
            "f1_class1": float(f1_score(y_clf_test, y_wr, pos_label=1, zero_division=0)),
            "f1_macro": float(f1_score(y_clf_test, y_wr, average="macro", zero_division=0)),
        },
    }
    print("Simple Baselines on 2023-2024 Test Set:")
    for bname, bm in clf_baselines.items():
        print(
            f"  {bname:24s} | Acc: {bm['accuracy']:.4f} | "
            f"Class1 P/R/F1: {bm['precision_class1']:.4f}/{bm['recall_class1']:.4f}/{bm['f1_class1']:.4f} | "
            f"Macro F1: {bm['f1_macro']:.4f}"
        )

    # Top features
    top_reg_features = extract_feature_importances(best_pipeline, top_n=10)
    top_clf_features = extract_feature_importances(winner_pipeline, top_n=10)
    print("\nTop 5 Winner Classifier features:", top_clf_features[:5])
    print("Top 5 Target Runs Regressor features:", top_reg_features[:5])

    # Save artifacts
    joblib.dump(best_pipeline, MODEL_BP_PATH)
    joblib.dump(winner_pipeline, MODEL_WP_PATH)

    summary = {
        "split": {
            "type": "time_ordered",
            "train_seasons": "2008-2022",
            "test_seasons": "2023-2024",
            "train_matches": int(len(train_df)),
            "test_matches": int(len(test_df)),
        },
        "regression": {
            "target": "target_runs",
            "margin_head_status": "dropped_mixed_runs_wickets",
            "best_model": best_reg_name,
            "models": reg_results,
            "baseline_train_mean": {
                "train_mean": float(y_reg_train.mean()),
                "test_r2": baseline_target_r2,
                "test_mae": baseline_target_mae,
            },
            "top_features": top_reg_features[:5],
        },
        "classification": {
            "target": "winner_is_team1",
            "best_model": best_clf_name,
            "models": clf_results,
            "baselines": clf_baselines,
            "top_features": top_clf_features[:5],
        },
    }
    MODEL_RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {MODEL_BP_PATH.name}, {MODEL_WP_PATH.name}, and {MODEL_RESULTS_PATH.name}")

    # Example predictions using up-to-date causal context
    ctx = compute_inference_context(raw_df)
    example_matches = [
        build_match_row(
            "Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium",
            city="Mumbai", match_type="League", season=2024, month=4,
            toss_winner="Mumbai Indians", toss_decision="bat", context=ctx,
        ),
        build_match_row(
            "Royal Challengers Bengaluru", "Kolkata Knight Riders", "M Chinnaswamy Stadium",
            city="Bengaluru", match_type="League", season=2024, month=4,
            toss_winner="Kolkata Knight Riders", toss_decision="field", context=ctx,
        ),
        build_match_row(
            "Delhi Capitals", "Rajasthan Royals", "Arun Jaitley Stadium",
            city="Delhi", match_type="Playoff", season=2024, month=5,
            toss_winner="Delhi Capitals", toss_decision="bat", context=ctx,
        ),
    ]
    print("\nExample predictions:")
    for i, m in enumerate(example_matches, 1):
        pred = predict_match_outcome(best_pipeline, winner_pipeline, m)
        print(f"Match {i}: {m['team1']} vs {m['team2']} at {m['venue']} -> {pred['formatted_prediction']}")


if __name__ == "__main__":
    main()
