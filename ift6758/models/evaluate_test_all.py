"""
Part 8 of Milestone 2: evaluate the 6 registered models on the untouched 2023/24 regular season and playoffs.
Updated from evaluate_test.py with the additional TabFM run

Each model gets its features rebuilt the way it was trained:
    nhl-xg-part3  3 logistic regressions  features/feature_engineering.py
    nhl-xg-part5  best XGBoost            features/feature_engineering2.py (needs the raw data)
    nhl-xg-part6  best overall model      models/best_shot.py
    nhl-xg-part8  tabFM model             features/feature_engineering2.py (needs the raw data)

Usage (from the repo root) (no guarantee this works on other machines):
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 uv run --with scikit-learn==1.6.1 --with "tabfm[pytorch]==1.0.1" --with xgboost python -m ift6758.models.evaluate_test_all
The XGBoost model was saved on Colab with scikit-learn 1.6.1 and only loads with that version
(the other models load fine with it too). --with uses 1.6.1 for this run only.
The figures are saved in figures/ms2/part-8/.
"""
import json
from pathlib import Path

import xgboost
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import wandb

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1" 
import torch

from sklearn.calibration import CalibrationDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from ift6758.models.best_shot import CATEGORICAL, FEATURES, prepare_features
from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch as tabfm_v1_0_0
tabfm_features = ["x_coord", "y_coord", "shot_distance", "shot_angle", "rebound", "time_since_last", "speed", "opposing_skaters"]


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ift6758" / "data_collection" / "data"
FIGURE_DIR = ROOT / "figures" / "ms2" / "part-8"
LOGISTIC_NAMES = {("distance_from_net",): "LogReg - Distance",
                  ("angle_from_net",): "LogReg - Angle",
                  ("distance_from_net", "angle_from_net"): "LogReg - Distance + Angle"}


def load_test_shots():
    """2023/24 shots and goals from tidy_games.csv (no shootouts): {"Regular Season": df, "Playoffs": df}."""
    df = pd.read_csv(DATA_DIR / "tidy_games.csv", low_memory=False)
    df = df[(df["season_id"] == 20232024) & (df["period_type"] != "SO")]
    df = df.dropna(subset=["x", "y", "x_normalized", "y_normalized"])
    df["is_goal"] = df["is_goal"].astype(int)
    return {name: df[df["game_type"] == t].reset_index(drop=True) for name, t in [("Regular Season", 2), ("Playoffs", 3)]}


# ----- Part 3 features (feature_engineering.py) -----

def part3_features(shots):
    """distance_from_net and angle_from_net from the raw coordinates (net at x = 89 or -89)."""
    net_on_left = (shots["team"] == shots["home_team"]) == (shots["home_team_side"] == "right")
    net_x = np.where(net_on_left, -89, 89)
    dx = (net_x - shots["x"]) * np.sign(net_x)
    return pd.DataFrame({"distance_from_net": np.hypot(shots["x"] - net_x, shots["y"]),
                         "angle_from_net": np.degrees(np.arctan2(np.abs(shots["y"]), dx))})


# ----- Part 5 features (feature_engineering2.py) -----

def game_events(game_id):
    """Every event of one game, read from its cached raw JSON."""
    game = json.loads((DATA_DIR / "raw" / f"{game_id}.json").read_text(encoding="utf-8"))
    teams = {team["id"]: team["abbrev"] for team in (game["homeTeam"], game["awayTeam"])}
    rows = []
    for play in game["plays"]:
        d = play.get("details") or {}
        rows.append({"game_id": game["id"], "event_id": play.get("eventId"), "sort_order": play.get("sortOrder"),
                     "period": (play.get("periodDescriptor") or {}).get("number"),
                     "time_in_period": play.get("timeInPeriod"), "event_type": play.get("typeDescKey"),
                     "team": teams.get(d.get("eventOwnerTeamId")), "home_team": game["homeTeam"]["abbrev"],
                     "x": d.get("xCoord"), "y": d.get("yCoord"), "situation_code": play.get("situationCode")})
    return pd.DataFrame(rows)


def part5_features(shots):
    """The features used by the registered XGBoost model, computed like feature_engineering2.py:
    raw rink coordinates (net always at x = 89), the previous event of the game, and the
    skater counts read from situation_code."""
    ev = pd.concat([game_events(g) for g in shots["game_id"].unique()], ignore_index=True)
    for col in ["event_id", "sort_order", "period", "x", "y", "situation_code"]:
        ev[col] = pd.to_numeric(ev[col], errors="coerce")
    minutes_seconds = ev["time_in_period"].str.split(":", expand=True).astype(float)
    ev["game_seconds"] = (ev["period"] - 1) * 1200 + minutes_seconds[0] * 60 + minutes_seconds[1]
    ev = ev.sort_values(["game_id", "sort_order"])
    last = ev.groupby("game_id")[["event_type", "x", "y", "game_seconds"]].shift(1)

    ev["x_coord"], ev["y_coord"] = ev["x"], ev["y"]
    ev["shot_distance"] = np.sqrt((89 - ev["x"]) ** 2 + ev["y"] ** 2)
    ev["shot_angle"] = np.degrees(np.arctan2(ev["y"], 89 - ev["x"]))
    ev["last_event_type"] = last["event_type"]
    ev["rebound"] = ev["last_event_type"] == "shot-on-goal"
    ev["time_since_last"] = ev["game_seconds"] - last["game_seconds"]
    distance_from_last = np.sqrt((ev["x"] - last["x"]) ** 2 + (ev["y"] - last["y"]) ** 2)
    ev["speed"] = np.where(ev["time_since_last"] > 0, distance_from_last / ev["time_since_last"], np.nan)
    away_skaters = (ev["situation_code"] // 100) % 10  # situation_code digits: [away goalie][away skaters]
    home_skaters = (ev["situation_code"] // 10) % 10   #                         [home skaters][home goalie]
    ev["opposing_skaters"] = np.where(ev["team"] == ev["home_team"], away_skaters, home_skaters)

    columns = ["x_coord", "y_coord", "shot_distance", "shot_angle", "last_event_type", "rebound",
               "time_since_last", "speed", "opposing_skaters"]
    return shots.drop(columns=columns, errors="ignore").merge(  # tidy_games.csv has its own rebound/speed
        ev[["game_id", "event_id"] + columns], on=["game_id", "event_id"], how="left", validate="one_to_one")


# ----- TabFM model (part 8) is not logged on the wandb registry, so we fit it here -----

def make_tabfm():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tabfm_model = tabfm_v1_0_0.load(model_type="classification", device=device)
    clf = TabFMClassifier(
        model=tabfm_model,
        max_num_rows=2_000,  
        n_estimators=8, 
        random_state=0,)
    
    GAMES_PATH = DATA_DIR / "tidy_games.csv"

    df = pd.read_csv(GAMES_PATH)
    df = df[(df["season_id"] < 20222023) & (df["game_type"] == 2) & (df["period_type"] != "SO")]
    df = df.dropna(subset=["x", "y", "x_normalized", "y_normalized"]).reset_index(drop=True)
    df = part5_features(df)

    PART5_COLUMNS = ["x_coord", "y_coord", "shot_distance", "shot_angle", "last_event_type",
                 "rebound", "time_since_last", "speed", "opposing_skaters"]

    X_train = df[PART5_COLUMNS].replace([np.inf, -np.inf], np.nan)
    y_train = df["is_goal"]

    clf.fit(X_train, y_train)

    clf.train_columns_ = list(X_train.columns)
    clf.train_dtypes_ = X_train.dtypes.to_dict()

    return clf

# ----- Models from the Wandb registry -----

def load_models():
    """{legend name: (feature set, model, columns)} for the six registered models."""
    api = wandb.Api(overrides={"entity": "faycal-kilali-university-of-montreal"})
    def download(path):
        return Path(api.artifact(f"wandb-registry-model/{path}").download())

    models = {}
    for version in range(3):  # each version of nhl-xg-part3 is one logistic regression
        saved = np.load(next(download(f"nhl-xg-part3:v{version}").glob("*.npz")))
        clf = LogisticRegression()
        clf.coef_, clf.intercept_, clf.classes_ = saved["weights"], saved["bias"], saved["classes"]
        features = [str(f) for f in saved["features"]]
        models[LOGISTIC_NAMES[tuple(features)]] = ("part3", clf, features)
    models = {name: models[name] for name in LOGISTIC_NAMES.values()}  # same legend order every run

    for name, path, feature_set in [("XGBoost (Part 5)", "nhl-xg-part5:latest", "part5"),
                                    ("Best model (Part 6)", "nhl-xg-part6:best", "part6")]:
        model = joblib.load(next(f for f in download(path).iterdir() if f.suffix in (".pkl", ".joblib")))
        models[name] = (feature_set, model, list(model.feature_names_in_))

    tabfm_clf = make_tabfm()
    models["TabFM (Part 8)"] = ("part8", tabfm_clf, tabfm_clf.train_columns_)

    return models



# ----- Figures -----

def make_figures(y, probs, title):
    """Save the four Part 3 figures for one test set."""
    percentile_bins = {name: pd.cut(pd.Series(p).rank(pct=True) * 100, bins=range(0, 105, 5),
                                    include_lowest=True) for name, p in probs.items()}
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for figure in ["ROC Curve", "Goal Rate", "Cumulative Goals", "Reliability Diagram"]:
        plt.figure(figsize=(7, 6))
        for name, p in probs.items():
            goals = pd.Series(y).groupby(percentile_bins[name], observed=True)
            if figure == "ROC Curve":
                fpr, tpr, _ = roc_curve(y, p)
                plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y, p):.3f})")
            elif figure == "Goal Rate":
                rate = goals.mean()
                plt.plot([b.mid for b in rate.index], rate * 100, label=name)
            elif figure == "Cumulative Goals":  # from the highest percentiles down
                per_bin = goals.sum()[::-1]
                plt.plot([100] + [b.left for b in per_bin.index],
                         [0] + list(per_bin.cumsum() / per_bin.sum() * 100), label=name)
            else:
                CalibrationDisplay.from_predictions(y, p, n_bins=10, strategy="quantile",
                                                    name=name, ax=plt.gca())
        if figure == "ROC Curve":
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
        elif figure == "Reliability Diagram":
            plt.xlabel("Mean Predicted Probability")
            plt.ylabel("Fraction of Goals")
        else:
            plt.xlim(100, 0)  # highest-probability shots on the left
            plt.ylim(0, 100 if figure == "Cumulative Goals" else None)
            plt.xlabel("Shot Probability Model Percentile")
            plt.ylabel("Cumulative Proportion of Goals (%)" if figure == "Cumulative Goals" else "Goal Rate (%)")
        plt.title(f"Part 8 {figure} - {title}")
        plt.legend()
        plt.savefig(FIGURE_DIR / f"Part 8 {figure} - {title}.png", dpi=150, bbox_inches="tight")
        plt.close()


def main():
    print("Loading models")
    models = load_models()
    for name, shots in load_test_shots().items():
        p5 = part5_features(shots)
        features = {"part3": part3_features(shots), "part5": p5,
                    "part6": pd.get_dummies(prepare_features(shots)[FEATURES], columns=CATEGORICAL, dtype=float),
                    "part8": p5}
    
        probs = {}
        for model_name, (feature_set, model, columns) in models.items():
            print(f"Currently testing model {model_name}")
            X = features[feature_set].reindex(columns=columns, fill_value=0.0)  # missing categories -> 0
            if feature_set == "part8":
                X = X.astype(model.train_dtypes_)
                chunk_size = 5_000
                #probs[model_name] = np.concatenate([model.predict_proba(X.iloc[i:i + chunk_size])[:, 1] for i in range(0, len(X), chunk_size)])
                
                chunk_size = 5000
                p = []

                for i in range(0, len(X), chunk_size):
                    p.append(model.predict_proba(X.iloc[i:i + chunk_size])[:, 1])
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                probs[model_name] = np.concatenate(p)
            else:
                if not hasattr(model, "feature_names_in_"):
                    X = X.to_numpy()
                probs[model_name] = model.predict_proba(X)[:, 1]

            #probs[model_name] = model.predict_proba(X if (hasattr(model, "feature_names_in_") or hasattr(model, "_parameters")) else X.to_numpy())[:, 1]
        make_figures(shots["is_goal"].to_numpy(), probs, f"2023-24 {name}")


if __name__ == "__main__":
    main()