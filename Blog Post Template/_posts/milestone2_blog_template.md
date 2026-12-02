---
layout: post
title: "Milestone 2"

---

## Question 4: Feature Engineering II

In this milestone, We extend the tidy NHL play-by-play dataset with features that are already available and new features with added functionality which includes information from other features.

I retained the following required features from the Milestone 1 tidy dataset:

| Features | Explanation |
|---|---|
| `event_id` | Total seconds elapsed in the game at the time of the shot. |
| `period` | Period in which the shot occurred. |
| `x` | X-coordinate of the shot location. |
| `y` | Y-coordinate of the shot location. |
| `period_type` | Distance from the shot location to the center of the goal. |
| `time_in_period` | Angle from the shot location toward the goal. |
| `team` | NHL shot type recorded for the event. |
| `shooting_player` | NHL shot type recorded for the event. |
| `situation_code` | NHL shot type recorded for the event. |
| `game_id` | NHL shot type recorded for the event. |
| `season_id` | NHL shot type recorded for the event. |
| `game_type` | NHL shot type recorded for the event. |
| `home_team` | NHL shot type recorded for the event. |
| `away_team` | NHL shot type recorded for the event. |
| `sort_order` | NHL shot type recorded for the event. |
| `event_type` | NHL shot type recorded for the event. |
| `shot_type` | NHL shot type recorded for the event. |

### 4.1 Features from the tidy dataset

We retained the following features from required columns into shots dataframe. shots dataframe contains following features:

| Features | Explanation | Calculation |
|---|---|---|
| `game_seconds` | Total seconds elapsed in the game at the time of the shot. | game_seconds=(period-1) * 1200 + period_seconds|
| `period` | Period in which the shot occurred. | 
| `x` | X-coordinate of the shot location. | converted numerical values |
| `y` | Y-coordinate of the shot location. |converted numerical values|
| `shot_distance` | Distance from the shot location to the center of the goal. |shot_distance = Square Root of ((89 − x)² + (y)²)|
| `shot_angle` | Angle from the shot location toward the goal. |shot_angle = arctan(y / (89 − x)) × (180 / π)|
| `event_type` | NHL shot type recorded for the event. |event_type=shot_type|


### 4.2 Features from the immediately preceding event

We first sorted all events in chronological order using game_id and created last event features. The features are as following:

| Features | Explanation |
|---|---|
| `last_event_type` | Type of the event immediately before the shot. |
| `last_event_x` | X-coordinate of the immediately preceding event, when available. |
| `last_event_y` | Y-coordinate of the immediately preceding event, when available. |
| `time_from_last_event` | Seconds between the previous event and the shot. |
| `distance_from_last_event` | Distance between the previous event location and the shot location. |

Then we merged this features into shots dataframe.

### 4.3 Rebound, change in angle, and speed

We engineered four additional features:

| Features | Explanation | Calculation |
|---|---|---|
| `rebound` | Boolean feature that is `True` when the previous event was a `shot-on-goal`; otherwise `False`. | rebound= last_event_type(shot-on-goal) |
|`last_shot_angle` | Angle from the shot location toward the goal in previous event | last_shot_angle = arctan(last_event_y / (89 − last_event_x)) × (180 / π)|
| `angle_change` | Change in shot angle from the previous shot, calculated only for rebounds; otherwise set to 0. |angle_change = Absolute Value of (shot_angle − last_shot_angle)|
| `speed` | Distance from the previous event divided by the elapsed time since that event. |speed = distance_from_last_event / time_from_last_event|

Then we merged this features also in shots dataframe.

### 4.4 Power-play features (bonus)

We tracked penalty events and their expiration times to estimate the power-play state without using `situationCode` to calculate the skater counts. The resulting features were:

| Features | Explanation |
|---|---|
| `time_since_powerplay_started` | Seconds since the current continuous power play began; reset to 0 when the advantage ended. For stacked penalties, the timer continued until all relevant penalties expired. |
| `friendly_skaters` | Number of skaters on the event-performing team |
| `opposing_skaters` | Number of skaters on the opposing team |
| `sim_home_skaters` | Number of friendly non-goalie skaters on the ice |
| `sim_away_skaters` | Number of opposing non-goalie skaters on the ice |

I compared the penalty-tracking skater counts with the counts encoded in `situationCode`.

- Number of shot events compared: 890712
- Percentage of shots where both skater counts agreed: 100.00%
- Main causes of disagreement: As we compared the percentage of shots where they agree but it seems no disagreement occurs.

### 4.5 Final feature list

List of every feature created for this section below. 

| Features | Explanation |
|---|---|
| `game_seconds` | TODO explanation |
| `game_period` | TODO explanation |
| `x_coord` | TODO explanation |
| `y_coord` | TODO explanation |
| `shot_distance` | TODO explanation |
| `shot_angle` | TODO explanation |
| `shot_type` | TODO explanation |
| `last_event_type` | TODO explanation |
| `last_x` | TODO explanation |
| `last_y` | TODO explanation |
| `time_since_last` | TODO explanation |
| `distance_from_last` | TODO explanation |
| `rebound` | TODO explanation |
| `angle_change` | TODO explanation |
| `speed` | TODO explanation |
| `time_since_pp_start` | TODO explanation |
| `friendly_skaters` | TODO explanation |
| `opposing_skaters` | TODO explanation |

This all features and previously extracted features are present in shots dataframe.


**W&B dataset artifact:** [Open the W&B experiment containing `wpg_v_wsh_2017021065`](TODO_WANDB_ARTIFACT_URL)

The artifact contains the filtered final feature DataFrame for Winnipeg vs. Washington on March 12, 2018 (game ID `2017021065`). The artifact/table name is `wpg_v_wsh_2017021065`.

## 5. Advanced Models

I evaluated the models using the same four figures as in Part 3:

1. ROC curve / AUC
2. Goal rate vs. probability percentile
3. Cumulative proportion of goals vs. probability percentile
4. Reliability curve

The data split and evaluation procedure were **TODO: describe your train/validation split, seasons or games used, and how leakage was avoided**.

### 5.1 XGBoost baseline: distance and angle

I trained an XGBoost classifier using only shot distance and shot angle. This provides a comparison with the Logistic Regression baseline from Part 3.

**Training and validation setup:** TODO: Briefly describe the split, target, preprocessing, and key XGBoost settings.

**Results:** TODO: Compare the XGBoost baseline against Logistic Regression using AUC and the other evaluation plots. State whether XGBoost improved performance and where the curves differ.

![XGBoost baseline ROC curve](images/xgb_baseline_roc.png)

![XGBoost baseline goal rate by probability percentile](images/xgb_baseline_goal_rate_percentile.png)

![XGBoost baseline cumulative goals by probability percentile](images/xgb_baseline_cumulative_goals.png)

![XGBoost baseline reliability curve](images/xgb_baseline_reliability.png)

**W&B experiment:** [Open XGBoost baseline run](TODO_XGB_BASELINE_WANDB_URL)

### 5.2 XGBoost with all engineered features and hyperparameter tuning

Next, I trained XGBoost using all features from Part 4 and performed hyperparameter tuning.

**Tuning setup:** TODO: Describe the search method (GridSearchCV, RandomizedSearchCV, or another method), cross-validation strategy, search space, scoring metric, and number of trials. Explain how the validation data was kept separate from tuning if applicable.

**Hyperparameter selection:** TODO: State the best parameters and the metric used to select them.

![Hyperparameter tuning results](images/xgb_hyperparameter_tuning.png)

**Best model results:** TODO: Compare the tuned model with the distance-and-angle XGBoost baseline. Discuss the changes in AUC and the four figures, including calibration.

![Tuned XGBoost ROC curve](images/xgb_tuned_roc.png)

![Tuned XGBoost goal rate by probability percentile](images/xgb_tuned_goal_rate_percentile.png)

![Tuned XGBoost cumulative goals by probability percentile](images/xgb_tuned_cumulative_goals.png)

![Tuned XGBoost reliability curve](images/xgb_tuned_reliability.png)

**W&B experiment:** [Open tuned XGBoost run](TODO_XGB_TUNED_WANDB_URL)

**Model registry:** [Open registered tuned model](TODO_WANDB_MODEL_REGISTRY_URL)

### 5.3 Feature selection and interpretation

I investigated whether some engineered features were redundant or less useful. The methods I tried were:

- **TODO method 1:** TODO: describe method and how features were selected.
- **TODO method 2:** TODO: describe method and how features were selected.
- **TODO method 3 (optional):** TODO: describe method and how features were selected.

I used **TODO: cross-validation / validation metric** to compare candidate feature subsets. The most useful feature set contained:

`TODO: list the final selected feature names`

The features that appeared most important were **TODO**, based on **TODO: feature importance / SHAP / permutation importance / other analysis**. This suggests **TODO: interpretation grounded in the results**.

![Feature importance or SHAP plot](images/feature_importance_or_shap.png)

![Feature selection comparison](images/feature_selection_comparison.png)

**Selected model results:** TODO: State whether the selected feature set differed from the all-feature model and compare its results to the XGBoost baseline. If the selected set differs from Q2, include its four evaluation curves.

![Feature-selected model ROC curve](images/xgb_selected_roc.png)

![Feature-selected model goal rate by probability percentile](images/xgb_selected_goal_rate_percentile.png)

![Feature-selected model cumulative goals by probability percentile](images/xgb_selected_cumulative_goals.png)

![Feature-selected model reliability curve](images/xgb_selected_reliability.png)

**W&B experiment:** [Open feature-selected model run](TODO_XGB_FEATURE_SELECTION_WANDB_URL)

**Model registry:** [Open registered feature-selected model](TODO_WANDB_FEATURE_SELECTION_MODEL_URL)

## 6. Give it your best shot!

For this section, I tried several additional approaches to improve expected-goal prediction. The experiments below include the methods I explored, what I learned, and the final model I selected.

### 6.1 Experiments

#### Experiment 1 — TODO: model or strategy

**Method:** TODO: describe model, features, split, and important settings.

**Result:** TODO: report metric(s) and what you learned. If the result was not competitive, briefly explain why it was still informative.

#### Experiment 2 — TODO: model or strategy

**Method:** TODO: describe model, features, split, and important settings.

**Result:** TODO: report metric(s) and what you learned.

#### Experiment 3 — TODO: model or strategy

**Method:** TODO: describe model, features, split, and important settings.

**Result:** TODO: report metric(s) and what you learned.

#### Experiment 4 (optional) — TODO: model or strategy

**Method:** TODO: describe model, features, split, and important settings.

**Result:** TODO: report metric(s) and what you learned.

### 6.2 Final model

My final model was **TODO: model name and configuration**.

I selected it because **TODO: explain the validation evidence and trade-offs**. Compared with the other experiments, it achieved **TODO: key metric(s)** and showed **TODO: calibration/ranking behavior**.

![Final model ROC curve](images/final_model_roc.png)

![Final model goal rate by probability percentile](images/final_model_goal_rate_percentile.png)

![Final model cumulative goals by probability percentile](images/final_model_cumulative_goals.png)

![Final model reliability curve](images/final_model_reliability.png)

**W&B experiment:** [Open final model run](TODO_FINAL_MODEL_WANDB_URL)

**Registered model:** [Open final model in registry](TODO_FINAL_MODEL_REGISTRY_URL)

### 6.3 Comparison and conclusion

| Model / experiment | Validation AUC | Validation metric (e.g. log loss / Brier / MAE) | Notes |
|---|---:|---:|---|
| Part 3 Logistic Regression baseline | TODO | TODO | Baseline |
| XGBoost distance + angle | TODO | TODO | Part 5.1 |
| Tuned XGBoost with all features | TODO | TODO | Part 5.2 |
| Feature-selected XGBoost | TODO | TODO | Part 5.3 |
| Final model | TODO | TODO | Best model |

Overall, **TODO: summarize the most important findings**, including which features or modeling choices helped most, which approaches did not help, and any remaining limitations.
