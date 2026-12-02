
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
