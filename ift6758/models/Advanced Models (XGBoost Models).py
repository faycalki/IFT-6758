"""

import libraries
"""

!pip install -q xgboost


import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (roc_auc_score,accuracy_score,precision_score,recall_score)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (RandomizedSearchCV,StratifiedKFold,train_test_split)

import os
import json
import joblib
import warnings
import shap
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import (SelectKBest,f_classif,SelectFromModel,RFE)

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    cross_val_predict
)

from sklearn.metrics import (log_loss,f1_score,roc_curve,auc,precision_recall_curve,confusion_matrix,ConfusionMatrixDisplay)

#Resulted tidy_games.csv from Feature Engineering 2
DATA_PATH = "/content/IFT6758_new_dataset/features_final.csv"

df = pd.read_csv(DATA_PATH)

"""Question 1"""

FEATURES_Q1 = ["shot_distance", "shot_angle"]
TARGET = "is_goal"

train_df = df[df["season_id"] < 20222023]
val_df = df[df["season_id"] == 20222023]

# Remove rows with missing required values
train_df = train_df.dropna(subset=FEATURES_Q1 + [TARGET])
val_df = val_df.dropna(subset=FEATURES_Q1 + [TARGET])

X_train = train_df[FEATURES_Q1]
y_train = train_df[TARGET].astype(int)

X_val = val_df[FEATURES_Q1]
y_val = val_df[TARGET].astype(int)

#Train model_q1 XGBoost classifier
model_q1 = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",
    random_state=42,
    n_jobs=2
)

model_q1.fit(X_train, y_train)

#ROC AUC score
y_prob_q1 = model_q1.predict_proba(X_val)[:, 1]
y_pred_q1 = model_q1.predict(X_val)

q1_auc = roc_auc_score(y_val, y_prob_q1)

# Store validation predictions
results_q1 = pd.DataFrame({
    "actual": y_val.to_numpy(),
    "probability": y_prob_q1
})

#ROC Curve
fpr, tpr, thresholds = roc_curve(
    results_q1["actual"],
    results_q1["probability"]
)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"XGBoost (AUC = {q1_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Q1 - ROC Curve")
plt.legend()
plt.grid()
plt.savefig("q1_roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

#Goal rate vs probability percentile
results_q1["percentile"] = pd.qcut(
    results_q1["probability"].rank(method="first"),
    q=10,
    labels=False
)

goal_rate = (
    results_q1.groupby("percentile", observed=True)["actual"]
    .mean()
)

plt.figure(figsize=(7, 5))
plt.plot(
    np.arange(1, 11) * 10,
    goal_rate.values,
    marker="o",
    label="XGBoost"
)

plt.xlabel("Probability Percentile")
plt.ylabel("Goal Rate")
plt.title("Q1 - Goal Rate vs Probability Percentile")
plt.legend()
plt.grid()
plt.savefig("q1_goal_rate.png", dpi=300, bbox_inches="tight")
plt.show()

#Cumulative proportion of goals vs probability percentile curve
sorted_results = results_q1.sort_values(
    "probability",
    ascending=False
).reset_index(drop=True)

sorted_results["cumulative_shots"] = (
    np.arange(1, len(sorted_results) + 1) / len(sorted_results)
)

total_goals = sorted_results["actual"].sum()

sorted_results["cumulative_goals"] = (
    sorted_results["actual"].cumsum() / total_goals
)

plt.figure(figsize=(7, 5))
plt.plot(
    sorted_results["cumulative_shots"],
    sorted_results["cumulative_goals"],
    label="XGBoost"
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random ranking")

plt.xlabel("Cumulative Proportion of Shots")
plt.ylabel("Cumulative Proportion of Goals")
plt.title("Q1 - Cumulative Goals vs Probability Percentile")
plt.legend()
plt.grid()
plt.savefig("q1_cumulative_goals.png", dpi=300, bbox_inches="tight")
plt.show()

#Reliability curve
fraction_positive, mean_predicted = calibration_curve(
    results_q1["actual"],
    results_q1["probability"],
    n_bins=10,
    strategy="quantile"
)

plt.figure(figsize=(7, 5))
plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="XGBoost"
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Goal Rate")
plt.title("Q1 - Reliability Curve")
plt.legend()
plt.grid()
plt.savefig("q1_reliability.png", dpi=300, bbox_inches="tight")
plt.show()

#WNADB Setup

!pip install -q wandb

import wandb

run = wandb.init(
    project="IFT6758-2026-B03",
    name="Q1-XGBoost-Distance-Angle",
    config={
        "model": "XGBoost",
        "features": FEATURES_Q1,
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "training_seasons": "2016-17 to 2021-22",
        "validation_season": "2022-23"
    }
)

wandb.log({
    "roc_auc": q1_auc,
    "accuracy": accuracy_score(y_val, y_pred_q1),
    "precision": precision_score(y_val, y_pred_q1, zero_division=0),
    "recall": recall_score(y_val, y_pred_q1, zero_division=0),
    "roc_curve": wandb.Image("q1_roc_curve.png"),
    "goal_rate_curve": wandb.Image("q1_goal_rate.png"),
    "cumulative_goals_curve": wandb.Image("q1_cumulative_goals.png"),
    "reliability_curve": wandb.Image("q1_reliability.png")
})

run.finish()





"""Question 2"""

FEATURES_Q2 = [
    "game_seconds",
    "game_period",
    "x_coord",
    "y_coord",
    "shot_distance",
    "shot_angle",
    "shot_type",
    "last_event_type",
    "last_x",
    "last_y",
    "time_since_last",
    "distance_from_last",
    "rebound",
    "angle_change",
    "speed",
    "time_since_pp_start",
    "friendly_skaters",
    "opposing_skaters"
]

TARGET = "is_goal"

train_df = df[df["season_id"] < 20222023].copy()
val_df = df[df["season_id"] == 20222023].copy()

train_df = train_df.dropna(subset=[TARGET])
val_df = val_df.dropna(subset=[TARGET])

X_train_q2 = train_df[FEATURES_Q2].copy()
y_train_q2 = train_df[TARGET].astype(int)

X_val_q2 = val_df[FEATURES_Q2].copy()
y_val_q2 = val_df[TARGET].astype(int)

#Converting Categorical features to numeric
categorical_features = ["shot_type", "last_event_type"]

numeric_features = [
    col for col in FEATURES_Q2
    if col not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

#Fitting 3 folds for each of 8 candidates, totalling 24 fits
#Best parameters:{'classifier__subsample': 1.0, 'classifier__n_estimators': 300, 'classifier__max_depth': 4, 'classifier__learning_rate': 0.05, 'classifier__colsample_bytree': 1.0}
#Best CV ROC-AUC: 0.7780383813648518
# Stratified sample for tuning
X_tune, _, y_tune, _ = train_test_split(
    X_train_q2,
    y_train_q2,
    train_size=min(100000, len(X_train_q2)),
    stratify=y_train_q2,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    ))
])

param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [3, 4, 5],
    "classifier__learning_rate": [0.03, 0.05, 0.1],
    "classifier__subsample": [0.8, 1.0],
    "classifier__colsample_bytree": [0.8, 1.0]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search_q2 = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=8,
    scoring="roc_auc",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=1,
    refit=True
)

search_q2.fit(X_tune, y_tune)

print("Best parameters:")
print(search_q2.best_params_)

print("Best CV ROC-AUC:", search_q2.best_score_)

#Hyper Parameter tuning
cv_results = pd.DataFrame(search_q2.cv_results_)
cv_results = cv_results.sort_values("mean_test_score", ascending=False)

plt.figure(figsize=(10, 6))

plt.bar(
    range(len(cv_results)),
    cv_results["mean_test_score"]
)

plt.xticks(
    range(len(cv_results)),
    [f"Trial {i+1}" for i in range(len(cv_results))],
    rotation=45
)

plt.ylabel("Mean Cross-Validation ROC-AUC")
plt.xlabel("Hyperparameter Trial")
plt.title("Q2 - XGBoost Hyperparameter Tuning")

plt.tight_layout()
plt.savefig("q2_hyperparameter_tuning.png", dpi=300)
plt.show()

#best XGBoost model trained
model_q2 = search_q2.best_estimator_

model_q2.fit(X_train_q2, y_train_q2)



#XGBoost Results:  ROC-AUC: 0.7565644272784905, Accuracy: 0.9292022348565531, Precision: 0.6259904912836767, Recall: 0.04488126349278491
y_prob_q2 = model_q2.predict_proba(X_val_q2)[:, 1]
y_pred_q2 = model_q2.predict(X_val_q2)

q2_auc = roc_auc_score(y_val_q2, y_prob_q2)

results_q2 = pd.DataFrame({
    "actual": y_val_q2.to_numpy(),
    "probability": y_prob_q2
})

# Figure 1: ROC curve
fpr, tpr, _ = roc_curve(
    results_q2["actual"],
    results_q2["probability"]
)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Q2 XGBoost (AUC={q2_auc:.4f})")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Q2 - ROC Curve")
plt.legend()
plt.grid()
plt.savefig("q2_roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()


# Figure 2: Goal rate vs probability percentile
results_q2["percentile"] = pd.qcut(
    results_q2["probability"].rank(method="first"),
    q=10,
    labels=False
)

goal_rate_q2 = results_q2.groupby(
    "percentile", observed=True
)["actual"].mean()

plt.figure(figsize=(7, 5))
plt.plot(
    np.arange(1, 11) * 10,
    goal_rate_q2.values,
    marker="o"
)
plt.xlabel("Probability Percentile")
plt.ylabel("Goal Rate")
plt.title("Q2 - Goal Rate vs Probability Percentile")
plt.grid()
plt.savefig("q2_goal_rate.png", dpi=300, bbox_inches="tight")
plt.show()


# Figure 3: Cumulative proportion of goals
sorted_q2 = results_q2.sort_values(
    "probability", ascending=False
).reset_index(drop=True)

sorted_q2["cumulative_shots"] = (
    np.arange(1, len(sorted_q2) + 1) / len(sorted_q2)
)

sorted_q2["cumulative_goals"] = (
    sorted_q2["actual"].cumsum() / sorted_q2["actual"].sum()
)

plt.figure(figsize=(7, 5))
plt.plot(
    sorted_q2["cumulative_shots"],
    sorted_q2["cumulative_goals"],
    label="Q2 XGBoost"
)
plt.plot([0, 1], [0, 1], "--", label="Random ranking")
plt.xlabel("Cumulative Proportion of Shots")
plt.ylabel("Cumulative Proportion of Goals")
plt.title("Q2 - Cumulative Goals")
plt.legend()
plt.grid()
plt.savefig("q2_cumulative_goals.png", dpi=300, bbox_inches="tight")
plt.show()


# Figure 4: Reliability curve
fraction_positive, mean_predicted = calibration_curve(
    results_q2["actual"],
    results_q2["probability"],
    n_bins=10,
    strategy="quantile"
)

plt.figure(figsize=(7, 5))
plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="Q2 XGBoost"
)
plt.plot([0, 1], [0, 1], "--", label="Perfect calibration")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Goal Rate")
plt.title("Q2 - Reliability Curve")
plt.legend()
plt.grid()
plt.savefig("q2_reliability.png", dpi=300, bbox_inches="tight")
plt.show()

#WANADB setup

import wandb
import joblib

wandb.login()

run_q2 = wandb.init(
    project="IFT6758-2026-B03",
    name="Q2-XGBoost-All-Features",
    config={
        "features": FEATURES_Q2,
        "best_parameters": search_q2.best_params_,
        "best_cv_auc": search_q2.best_score_,
        "training_seasons": "2016-17 to 2021-22",
        "validation_season": "2022-23"
    }
)

wandb.log({
    "roc_auc": q2_auc,
    "accuracy": accuracy_score(y_val_q2, y_pred_q2),
    "precision": precision_score(y_val_q2, y_pred_q2, zero_division=0),
    "recall": recall_score(y_val_q2, y_pred_q2, zero_division=0),
    "hyperparameter_tuning": wandb.Image("q2_hyperparameter_tuning.png"),
    "roc_curve": wandb.Image("q2_roc_curve.png"),
    "goal_rate_curve": wandb.Image("q2_goal_rate.png"),
    "cumulative_goals_curve": wandb.Image("q2_cumulative_goals.png"),
    "reliability_curve": wandb.Image("q2_reliability.png")
})

joblib.dump(model_q2, "q2_xgboost_model.joblib")

model_artifact = wandb.Artifact(
    "q2-xgboost-all-features",
    type="model"
)
model_artifact.add_file("q2_xgboost_model.joblib")

logged_artifact = run_q2.log_artifact(model_artifact)

run_q2.finish()






"""Question 3

"""

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

OUTPUT_DIR = "/content/Q3_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURES_Q3 = [
    "game_seconds",
    "game_period",
    "x_coord",
    "y_coord",
    "shot_distance",
    "shot_angle",
    "shot_type",
    "last_event_type",
    "last_x",
    "last_y",
    "time_since_last",
    "distance_from_last",
    "rebound",
    "angle_change",
    "speed",
    "time_since_pp_start",
    "friendly_skaters",
    "opposing_skaters"
]

CATEGORICAL_FEATURES = [
    "shot_type",
    "last_event_type"
]

TARGET = "is_goal"

df["season_id"] = pd.to_numeric(
    df["season_id"],
    errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(
    subset=["season_id", TARGET]
).copy()

df["season_id"] = df["season_id"].astype(int)
df[TARGET] = df[TARGET].astype(int)

#Filter data
train_df = df[df["season_id"] < 20222023].copy()

val_df = df[df["season_id"] == 20222023].copy()



X_train_q3 = train_df[FEATURES_Q3].copy()
y_train_q3 = train_df[TARGET].copy()

X_val_q3 = val_df[FEATURES_Q3].copy()
y_val_q3 = val_df[TARGET].copy()

# Creating Preprocessing and model functions .


def create_preprocessor(features):

    cat_cols = [
        feature for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    num_cols = [
        feature for feature in features
        if feature not in CATEGORICAL_FEATURES
    ]

    transformers = []

    if num_cols:
        transformers.append(
            (
                "num",
                SimpleImputer(strategy="median"),
                num_cols
            )
        )

    if cat_cols:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            (
                "cat",
                categorical_pipeline,
                cat_cols
            )
        )

    return ColumnTransformer(
        transformers=transformers
    )


def create_xgb_model():

    return XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

#feature-selection method-1 {Correlation Analysis}
numeric_features = X_train_q3.select_dtypes(
    include=["number"]
).columns.tolist()

corr_matrix = X_train_q3[numeric_features].corr()

plt.figure(figsize=(14, 10))

plt.imshow(
    corr_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(corr_matrix.columns)),
    corr_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(corr_matrix.columns)),
    corr_matrix.columns
)

plt.title("Q3 - Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/q3_correlation_matrix.png",
    dpi=150
)

plt.show()

##feature-selection method-2 {Features important for XGBoost}
preprocessor_selection = create_preprocessor(
    FEATURES_Q3
)

X_train_encoded = preprocessor_selection.fit_transform(
    X_train_q3
)

encoded_feature_names = (
    preprocessor_selection.get_feature_names_out()
)

xgb_selector = create_xgb_model()

xgb_selector.fit(
    X_train_encoded,
    y_train_q3
)

importance_df = pd.DataFrame({
    "Encoded_Feature": encoded_feature_names,
    "Importance": xgb_selector.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print(importance_df.head(20).to_string(index=False))

def map_original_feature(name):

    name = str(name).split("__", 1)[-1]

    for feature in FEATURES_Q3:

        if (
            name == feature
            or name.startswith(feature + "_")
        ):
            return feature

    return name


importance_df["Original_Feature"] = (
    importance_df["Encoded_Feature"].apply(
        map_original_feature
    )
)

original_importance = (
    importance_df.groupby("Original_Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
)

#XGBoost-selected features: ['opposing_skaters', 'shot_type', 'shot_distance', 'rebound', 'y_coord', 'time_since_last', 'last_event_type', 'x_coord', 'shot_angle', 'speed']
xgboost_features = original_importance.head(10).index.tolist()

#Correlation-selected features:['game_period', 'y_coord', 'shot_distance', 'shot_angle', 'shot_type', 'last_event_type', 'last_x', 'last_y', 'time_since_last', 'distance_from_last', 'angle_change', 'speed', 'time_since_pp_start', 'friendly_skaters', 'opposing_skaters']= Number of features: 15
correlation_matrix_clean = corr_matrix.abs().fillna(0)

numeric_ranked = [
    feature for feature in original_importance.index
    if feature in correlation_matrix_clean.columns
]

for feature in numeric_features:

    if feature not in numeric_ranked:
        numeric_ranked.append(feature)

correlation_features = []

for feature in numeric_ranked:

    keep_feature = all(
        correlation_matrix_clean.loc[feature, selected] <= 0.80
        for selected in correlation_features
    )

    if keep_feature:
        correlation_features.append(feature)

# Preserve categorical variables
for feature in CATEGORICAL_FEATURES:

    if feature not in correlation_features:
        correlation_features.append(feature)

# Restore original feature order
correlation_features = [
    feature for feature in FEATURES_Q3
    if feature in correlation_features
]

##feature-selection method-3 {SHAP Selected Features}
explainer = shap.TreeExplainer(
    xgb_selector
)

shap_values = explainer.shap_values(
    X_train_encoded
)

if isinstance(shap_values, list):
    shap_values = shap_values[1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

shap_df = pd.DataFrame({
    "Encoded_Feature": encoded_feature_names,
    "Importance": np.abs(shap_values).mean(axis=0)
})

shap_df["Original_Feature"] = (
    shap_df["Encoded_Feature"].apply(
        map_original_feature
    )
)

shap_grouped = (
    shap_df.groupby("Original_Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
)

#SHAP-selected features: ['y_coord', 'x_coord', 'shot_distance', 'time_since_last', 'shot_type', 'opposing_skaters', 'shot_angle', 'speed', 'last_event_type', 'distance_from_last']
shap_features = shap_grouped.head(10).index.tolist()

#Shap Importance figure
plt.figure(figsize=(10, 7))

shap_grouped.sort_values().plot(
    kind="barh"
)

plt.xlabel("Mean Absolute SHAP Importance")
plt.ylabel("Original Feature")
plt.title("Q3 - SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/q3_shap_importance.png",
    dpi=150
)

plt.show()

##feature-selection method-4 {SelectKBest Features}

kbest_selector = SelectKBest(
    score_func=f_classif,
    k=min(8, X_train_encoded.shape[1])
)

kbest_selector.fit(
    X_train_encoded,
    y_train_q3
)

kbest_scores = np.nan_to_num(
    kbest_selector.scores_,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)

kbest_df = pd.DataFrame({
    "Encoded_Feature": encoded_feature_names,
    "Score": kbest_scores
})

kbest_df["Original_Feature"] = (
    kbest_df["Encoded_Feature"].apply(
        map_original_feature
    )
)

kbest_grouped = (
    kbest_df.groupby("Original_Feature")["Score"]
    .sum()
    .sort_values(ascending=False)
)

#SelectKBest features: ['last_event_type', 'shot_type', 'speed', 'rebound', 'game_seconds', 'opposing_skaters', 'angle_change', 'game_period']
kbest_features = kbest_grouped.head(8).index.tolist()

##feature-selection method-5 {SelectFromModel Features}

sfm_selector = SelectFromModel(
    xgb_selector,
    threshold="median",
    prefit=True
)

sfm_support = sfm_selector.get_support()

selected_encoded_features = (
    encoded_feature_names[sfm_support]
)

sfm_original_features = {
    map_original_feature(feature)
    for feature in selected_encoded_features
}
#SelectFromModel features:['game_period', 'x_coord', 'y_coord', 'shot_distance', 'shot_angle', 'shot_type', 'last_event_type', 'time_since_last', 'rebound', 'angle_change', 'speed', 'opposing_skaters']
#Number of features: 12
sfm_features = [
    feature for feature in FEATURES_Q3
    if feature in sfm_original_features
]

#Grouping All Selected features
candidate_feature_sets = {
    "Correlation Analysis": correlation_features,

    "XGBoost Importance": xgboost_features,

    "SHAP": shap_features,

    "SelectKBest": kbest_features,

    "SelectFromModel": sfm_features,



    "All 18 Features (Q2 Baseline)": FEATURES_Q3
}

# Remove duplicates and invalid feature names
candidate_feature_sets = {
    name: list(dict.fromkeys(
        feature for feature in features
        if feature in FEATURES_Q3
    ))
    for name, features in candidate_feature_sets.items()
}

#Finally cross validating all selected features
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_results = []

for name, features in candidate_feature_sets.items():

    preprocessor_cv = create_preprocessor(features)

    pipeline_cv = Pipeline([
        ("preprocessor", preprocessor_cv),
        ("classifier", create_xgb_model())
    ])

    scores = cross_val_score(
        pipeline_cv,
        X_train_q3[features],
        y_train_q3,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    cv_results.append({
        "Feature_Selection_Method": name,
        "Number_of_Features": len(features),
        "Mean_ROC_AUC": scores.mean(),
        "Std_ROC_AUC": scores.std()
    })

    print(
        f"{name}: "
        f"{scores.mean():.6f} +/- {scores.std():.6f}"
    )

results_q3_df = pd.DataFrame(cv_results)

results_q3_df = results_q3_df.sort_values(
    "Mean_ROC_AUC",
    ascending=False
)

#Feature Selection Graph
plt.figure(figsize=(11, 7))

plt.barh(
    results_q3_df["Feature_Selection_Method"],
    results_q3_df["Mean_ROC_AUC"]
)

plt.xlabel("Mean ROC-AUC")
plt.ylabel("Feature Selection Method")
plt.title("Q3 - Feature Selection Comparison")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/q3_feature_selection_comparison.png",
    dpi=150
)

plt.show()

#Finalized Best Features set
final_features_q3 = xgboost_features.copy()

#Training model
preprocessor_final_q3 = create_preprocessor(
    final_features_q3
)

final_model_q3 = Pipeline([
    ("preprocessor", preprocessor_final_q3),
    ("classifier", create_xgb_model())
])

final_model_q3.fit(
    X_train_q3[final_features_q3],
    y_train_q3
)

#Selected Q3 threshold: 0.1319882720708847
#OOF Precision: 0.22965931863727454
#OOF Recall: 0.4040994608367268
#OOF F1-score: 0.2928723351172643

oof_proba_q3 = cross_val_predict(
    final_model_q3,
    X_train_q3[final_features_q3],
    y_train_q3,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

precision_oof, recall_oof, thresholds_oof = (
    precision_recall_curve(
        y_train_q3,
        oof_proba_q3
    )
)

f1_oof = (
    2 * precision_oof[:-1] * recall_oof[:-1]
    / (
        precision_oof[:-1]
        + recall_oof[:-1]
        + 1e-10
    )
)

best_index = np.argmax(f1_oof)

best_threshold_q3 = float(
    thresholds_oof[best_index]
)

#Final Results
y_val_proba_q3 = final_model_q3.predict_proba(
    X_val_q3[final_features_q3]
)[:, 1]

y_val_pred_q3 = (
    y_val_proba_q3 >= best_threshold_q3
).astype(int)

q3_metrics = {
    "ROC-AUC": roc_auc_score(
        y_val_q3,
        y_val_proba_q3
    ),

    "Log Loss": log_loss(
        y_val_q3,
        y_val_proba_q3
    ),

    "Accuracy": accuracy_score(
        y_val_q3,
        y_val_pred_q3
    ),

    "Precision": precision_score(
        y_val_q3,
        y_val_pred_q3,
        zero_division=0
    ),

    "Recall": recall_score(
        y_val_q3,
        y_val_pred_q3,
        zero_division=0
    ),

    "F1 Score": f1_score(
        y_val_q3,
        y_val_pred_q3,
        zero_division=0
    )
}

#ROC Curve
fpr, tpr, _ = roc_curve(
    y_val_q3,
    y_val_proba_q3
)

roc_auc_q3 = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Q3 ROC-AUC = {roc_auc_q3:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Q3 - ROC Curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/q3_roc_curve.png",
    dpi=150
)

plt.show()

#Precision Recall curve
precision_curve, recall_curve, _ = (
    precision_recall_curve(
        y_val_q3,
        y_val_proba_q3
    )
)

plt.figure(figsize=(7, 5))

plt.plot(
    recall_curve,
    precision_curve
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Q3 - Precision-Recall Curve")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/q3_precision_recall.png",
    dpi=150
)

plt.show()

#COnfusion Matrix
cm_q3 = confusion_matrix(
    y_val_q3,
    y_val_pred_q3
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_q3,
    display_labels=["No Goal", "Goal"]
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title(
    f"Q3 - Confusion Matrix "
    f"(Threshold={best_threshold_q3:.3f})"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/q3_confusion_matrix.png",
    dpi=150
)

plt.show()

#Calibration Curve
fraction_positive, mean_predicted = calibration_curve(
    y_val_q3,
    y_val_proba_q3,
    n_bins=10,
    strategy="uniform"
)

plt.figure(figsize=(7, 5))

plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="Q3"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Actual Goals")
plt.title("Q3 - Calibration Curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/q3_reliability.png",
    dpi=150
)

plt.show()

#COmpare Q2 model And Q3 model
def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "ROC-AUC": roc_auc_score(
            y_true,
            probabilities
        ),

        "Log Loss": log_loss(
            y_true,
            probabilities
        ),

        "Accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_true,
            predictions,
            zero_division=0
        )
    }

y_val_proba_q2 = model_q2.predict_proba(
    X_val_q3[FEATURES_Q3]
)[:, 1]

comparison_q2_q3 = pd.DataFrame({
    "Q2 (threshold 0.1)": calculate_metrics(
        y_val_q3,
        y_val_proba_q2,
        0.1
    ),

    "Q3 (threshold 0.1)": calculate_metrics(
        y_val_q3,
        y_val_proba_q3,
        0.1
    ),

    "Q3 (selected threshold)": calculate_metrics(
        y_val_q3,
        y_val_proba_q3,
        best_threshold_q3
    )
}).T


comparison_q2_q3.to_csv(
    f"{OUTPUT_DIR}/q2_q3_model_comparison.csv"
)

#Final Model Save

# Save final model
joblib.dump(
    final_model_q3,
    f"{OUTPUT_DIR}/final_q3_xgboost_model.pkl"
)

# Save selected features
with open(
    f"{OUTPUT_DIR}/q3_selected_features.json",
    "w"
) as file:

    json.dump(
        final_features_q3,
        file,
        indent=4
    )

# Save selected threshold
with open(
    f"{OUTPUT_DIR}/q3_best_threshold.json",
    "w"
) as file:

    json.dump(
        {"threshold": best_threshold_q3},
        file,
        indent=4
    )

# Save validation metrics
pd.DataFrame(
    [q3_metrics]
).to_csv(
    f"{OUTPUT_DIR}/q3_validation_metrics.csv",
    index=False
)

# Save cross-validation results
results_q3_df.to_csv(
    f"{OUTPUT_DIR}/q3_cross_validation_results.csv",
    index=False
)

# Save comparison
comparison_q2_q3.to_csv(
    f"{OUTPUT_DIR}/q2_q3_model_comparison.csv"
)

#WANDB setup
import wandb

# Finish any previous active run
if wandb.run is not None:
    wandb.finish()

# Authenticate before initializing the run
wandb.login()

run = wandb.init(
    project="IFT6758-2026-B03",
    name="Q3-XGBoost-Feature-Selection",
    config={
        "model": "XGBoost",
        "feature_selection": "XGBoost Importance",
        "number_of_features": len(final_features_q3),
        "features": final_features_q3,
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "cross_validation_folds": 3,
        "classification_threshold": best_threshold_q3
    }
)

# Log validation metrics
wandb.log({
    f"validation/{metric}": value
    for metric, value in q3_metrics.items()
})

# Log comparison table
wandb.log({
    "Q2_vs_Q3_Comparison": wandb.Table(
        dataframe=comparison_q2_q3.reset_index()
    )
})

# Log feature selection results
wandb.log({
    "Feature_Selection_CV": wandb.Table(
        dataframe=results_q3_df
    )
})

# Log plots
for plot_name in [
    "q3_roc_curve.png",
    "q3_precision_recall.png",
    "q3_confusion_matrix.png",
    "q3_reliability.png",
    "q3_feature_selection_comparison.png",
    "q3_correlation_matrix.png",
    "q3_xgboost_importance.png",
    "q3_shap_importance.png"
]:

    plot_path = f"{OUTPUT_DIR}/{plot_name}"

    if os.path.exists(plot_path):

        wandb.log({
            plot_name.replace(".png", ""):
            wandb.Image(plot_path)
        })

# Create model artifact
model_artifact = wandb.Artifact(
    "q3-xgboost-final-model",
    type="model"
)

model_artifact.add_file(
    f"{OUTPUT_DIR}/final_q3_xgboost_model.pkl"
)

model_artifact.add_file(
    f"{OUTPUT_DIR}/q3_selected_features.json"
)

model_artifact.add_file(
    f"{OUTPUT_DIR}/q3_best_threshold.json"
)

run.log_artifact(model_artifact)

run.finish()
