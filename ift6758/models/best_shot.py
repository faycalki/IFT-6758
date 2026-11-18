"""
Part 6 of Milestone 2 ("Give it your best shot!").

Trains one expected-goals (xG) model per run on the Part 4 features and logs the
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

FEATURES = [...]            # Part 4 columns
CATEGORICAL = [...]         # Categorical Columns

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
        7. Save the validation predictions (preds/) and the model (models/),
           upload the model to the run, and register it if --register is set.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="hgb", choices=["hgb", "rf", "mlp"])
    p.add_argument("--register", action="store_true")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--n-iter", type=int, default=20)  # combinations to try when tuning
    args = p.parse_args()

    df = pd.read_csv("ift6758/data_collection/data/features_part4.csv")  #  Part 4 output
    X = pd.get_dummies(df[FEATURES], columns=CATEGORICAL, dtype=float)
    y = df["is_goal"]

    # split by game so no game appears in both train and validation
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(X, y, groups=df["game_id"]))

    run = wandb.init(entity="faycal-kilali-university-of-montreal", project="IFT6758-2026-B03",
                     name=f"part6-{args.model}{'-tuned' if args.tune else ''}",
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

    os.makedirs("preds", exist_ok=True); os.makedirs("models", exist_ok=True)
    pd.DataFrame({"y": y.iloc[va].values, "p": prob}).to_csv(f"preds/{run.name}.csv", index=False)  # Save preds and probabilities for drawing figures later
    path = f"models/{run.name}.joblib" 
    joblib.dump(model, path)    # Save Model
    run.log_model(path=path, name=run.name)
    if args.register:
        run.link_model(path=path, name=run.name,
                       registered_model_name="NHL xG - Part 6", aliases=["best"])
    run.finish()

if __name__ == "__main__":
    main()