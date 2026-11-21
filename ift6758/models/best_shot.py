"""
Part 6 of Milestone 2 ("Give it your best shot!").

Trains one expected-goals (xG) model per run and logs the
run to Wandb. Each run can optionally:
  - tune the model's hyperparameters with RandomizedSearchCV (--tune),
  - register the saved model in the Wandb model registry (--register).

Training and validation are split by game, so the shots of one game never end up
in both sets. The 2023/24 test set is not used here.

Usage (from the repo root):
    uv run python -m ift6758.models.best_shot --model hgb
    uv run python -m ift6758.models.best_shot --model rf --tune --n-iter 10
    uv run python -m ift6758.models.best_shot --model hgb --tune --register
"""
import argparse, joblib, os
import numpy as np
import pandas as pd
import wandb
from scipy.stats import loguniform, randint
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

FEATURES = ["period", "secs_since_start", "x_normalized", "y_normalized",
            "distance_from_net", "angle", "shot_type", "previous_ev_type",
            "previous_ev_x", "previous_ev_y", "previous_ev_distance",
            "time_from_last_ev", "speed", "rebound", "angle_difference",
            "strength", "empty_net"]
CATEGORICAL = ["shot_type", "previous_ev_type", "strength"]

def prepare_features(df):
    """Clean tidy_games.csv and add the features used by the models.

    Works on any seasons (training or test), so the same cleaning can be reused
    in Part 7. Choosing which seasons/games to keep is done outside this function.

    Steps:
        1. Remove shootout attempts (period_type "SO"); they are not game play.
        2. Add empty_net (1/0): the shooting team's opponent has no goalie,
           read from situation_code ([away goalie][away skaters][home skaters][home goalie]).
        3. time_from_last_ev: negative values are errors -> NaN.
        4. speed: recomputed as previous_ev_distance / time_from_last_ev,
           NaN when the time is 0 or missing (avoids infinite/negative speeds).
        5. angle_difference: wrapped to 0-180 degrees.
        6. previous_ev_x / previous_ev_y: flipped the same way as the shot
           coordinates, so they use the same attacking direction as x_normalized.

    Args:
        df: DataFrame loaded from tidy_games.csv.

    Returns:
        A cleaned copy of df (the original is not modified).
    """

    # 1. Remove SO attempts
    df = df[df["period_type"] != "SO"].copy()

    # 2. empty net from the opposing goalie digit of situation_code
    code = df["situation_code"].astype(str).str.zfill(4)
    shooter_is_home = df["team"] == df["home_team"]
    opp_goalie = code.str[0].where(shooter_is_home, code.str[3])  # home shooter -> away goalie digit
    df["empty_net"] = (opp_goalie == "0").astype(int)

    # 3-4. time since last event and speed
    df.loc[df["time_from_last_ev"] < 0, "time_from_last_ev"] = np.nan
    df["speed"] = df["previous_ev_distance"] / df["time_from_last_ev"].where(df["time_from_last_ev"] > 0)

    # 5. an angle change can't be more than 180 degrees
    df["angle_difference"] = np.minimum(df["angle_difference"], 360 - df["angle_difference"])

    # 6. flip previous-event coordinates like the shot's (+1 = unchanged, -1 = flipped)
    flip = (df["x_normalized"] / df["x"]).where(df["x"] != 0, df["y_normalized"] / df["y"])
    flip = flip.where(flip.isin([1, -1]), 1)  # shot at (0, 0) or missing: leave as is
    df["previous_ev_x"] = df["previous_ev_x"] * flip
    df["previous_ev_y"] = df["previous_ev_y"] * flip

    return df

def make_model(name):
    """Return an untrained model with its default hyperparameters.

    Args:
        name: "hgb" (HistGradientBoosting), "rf" (random forest)
            or "mlp" (small neural network).

    Returns:
        A classifier. "rf" and "mlp" are pipelines that
        first fill missing values (SimpleImputer); "mlp" also standardises the
        features. "hgb" handles missing values itself.
    """
    if name == "hgb":
        return HistGradientBoostingClassifier()
    if name == "rf":
        return make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=300, min_samples_leaf=50, n_jobs=-1))
    if name == "mlp":
        return make_pipeline(SimpleImputer(), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True))
    raise ValueError(name)

# Hyperparameter ranges used by --tune, one dict per model.
# RandomizedSearchCV picks random values from these ranges:
#   randint(a, b)     -> a whole number from a to b - 1
#   loguniform(a, b)  -> a decimal from a to b, spread evenly on a log scale
#                        (good for values like learning rates that span 0.01-0.2)
#   a plain list      -> one of the listed values
PARAM_DISTRIBUTIONS = {
    "hgb": {
        "learning_rate": loguniform(0.01, 0.3),
        "max_iter": randint(100, 1001),
        "max_leaf_nodes": randint(15, 128),
        "min_samples_leaf": randint(20, 201),
        "l2_regularization": loguniform(1e-3, 10),
    },
    "rf": {
        "randomforestclassifier__n_estimators": randint(100, 501),
        "randomforestclassifier__max_depth": [None, 10, 20, 30],
        "randomforestclassifier__min_samples_leaf": randint(10, 201),
    },
    "mlp": {
        "mlpclassifier__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
        "mlpclassifier__alpha": loguniform(1e-5, 1e-1),
        "mlpclassifier__learning_rate_init": loguniform(1e-4, 1e-2),
    },
}

def main():
    """Train, evaluate and log one model, as chosen by the command-line options.

    Steps:
        1. Load the Part 4 features and one-hot encode the categorical columns.
        2. Split into training (80%) and validation (20%) sets by game_id.
        3. Start a Wandb run that records the options and feature columns.
        4. If --tune: run RandomizedSearchCV on the training games only, trying
           --n-iter random combinations scored by 3-fold GroupKFold log loss,
           then set the best combination on the model.
        5. Train on the training set and predict goal probabilities on validation.
        6. Log validation AUC to Wandb.
        7. Save the validation predictions (preds/) and the model (saved_models/),
           upload the model to the run, and register it if --register is set.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="hgb", choices=["hgb", "rf", "mlp"])
    p.add_argument("--register", action="store_true")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--n-iter", type=int, default=20)  # combinations to try when tuning
    args = p.parse_args()

    df = pd.read_csv("ift6758/data_collection/data/tidy_games.csv")
    df = prepare_features(df)
    # training/validation data only: 2016/17-2022/23 regular season (2023/24 is the test set)
    df = df[(df["season_id"] < 20232024) & (df["game_type"] == 2)].reset_index(drop=True)
    
    X = pd.get_dummies(df[FEATURES], columns=CATEGORICAL, dtype=float)
    y = df["is_goal"]

    # split by game so no game appears in both train and validation
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(X, y, groups=df["game_id"]))

    run = wandb.init(entity="faycal-kilali-university-of-montreal", project="IFT6758-2026-B03",
                     name=f"part6-{args.model}{f'-tuned-{args.n_iter}iter' if args.tune else ''}",
                     tags=["milestone_2", "part6", args.model],
                     config={**vars(args), "columns": list(X.columns), "split": "GroupShuffleSplit(game_id)"})

    model = make_model(args.model)
    if args.tune:
        # try n_iter random combinations, scored by 3-fold CV on the training games only
        search = RandomizedSearchCV(model, PARAM_DISTRIBUTIONS[args.model], n_iter=args.n_iter,
                                    scoring="neg_log_loss", cv=GroupKFold(n_splits=3),
                                    refit=False, random_state=42, verbose=1)
        search.fit(X.iloc[tr], y.iloc[tr], groups=df["game_id"].iloc[tr])
        print("Best params:", search.best_params_, "CV log loss:", -search.best_score_)
        run.config.update({"best_params": search.best_params_})
        model.set_params(**search.best_params_)
    model.fit(X.iloc[tr], y.iloc[tr])
    prob = model.predict_proba(X.iloc[va])[:, 1]

    run.log({"val_auc": roc_auc_score(y.iloc[va], prob)})

    os.makedirs("preds", exist_ok=True); os.makedirs("saved_models", exist_ok=True)
    pd.DataFrame({"y": y.iloc[va].values, "p": prob}).to_csv(f"preds/{run.name}.csv", index=False)  # Save preds and probabilities for drawing figures later
    path = f"saved_models/{run.name}.joblib" 
    joblib.dump(model, path)    # Save Model
    run.log_model(path=path, name=run.name)
    if args.register:
        # link to the "nhl-xg-part6" collection of the team's "model" registry (new Wandb Registry)
        artifact = wandb.Artifact(name=str(run.name), type="model")
        artifact.add_file(path)
        run.link_artifact(artifact, target_path="wandb-registry-model/nhl-xg-part6", aliases=["best"])
    run.finish()

if __name__ == "__main__":
    main()