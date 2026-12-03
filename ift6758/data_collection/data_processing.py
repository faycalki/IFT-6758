from pathlib import Path
import os
import json
import pandas as pd
import time
import numpy as np
from tqdm import tqdm

### 3. Tidy data ###

def tidy_games():
    """Takes all .json files in the (parent folder)/data/raw folder and returns a dataframe
    of all shots and goals
    """

    # Constants
    all_plays = []
    column_names = {
        "eventId": "event_id",
        "periodDescriptor.number": "period",
        "periodDescriptor.periodType": "period_type",
        "timeInPeriod": "time_in_period",
        "typeDescKey": "event_type",
        "details.eventOwnerTeamId": "team_id",
        "details.xCoord": "x",
        "details.yCoord": "y",
        "details.shotType": "shot_type",
        "details.eventOwnerTeamId": "team",
        "details.scoringPlayerId": "scoring_player",
        "details.shootingPlayerId": "shooting_player",
        "details.goalieInNetId": "goalie",
        "situationCode": "situation_code",
        "secs_since_start": "secs_since_start",
        "previous_ev_type": "previous_ev_type",
        "previous_ev_x": "previous_ev_x",
        "previous_ev_y": "previous_ev_y",
        "previous_ev_distance": "previous_ev_distance",
        "time_from_last_ev": "time_from_last_ev",
        "home_players": "home_players",
        "away_players": "away_players",
        "power_play_length": "power_play_length"
    }

    raw_dir = Path(__file__).parent / "data" / "raw"
    for raw_path in tqdm(sorted(raw_dir.glob("*.json"))):

        # Reading relevant info in the json
        game = json.loads(raw_path.read_text(encoding="utf-8"))
        plays = pd.json_normalize(game["plays"])
        
        # Set the time
        minutes_secs = plays["timeInPeriod"].str.split(":", expand=True)
        plays["secs_since_start"] = minutes_secs[0].astype(int) * 60 + minutes_secs[1].astype(int) + (plays["periodDescriptor.number"].astype(int)-1) * 1200
        
        # Player names dictionary
        players = pd.json_normalize(game["rosterSpots"])
        player_names = {}
        for i in range(len(players)):
            player_names[float(players["playerId"][i])] = players["firstName.default"][i] + " " + players["lastName.default"][i]

        # Team names dictionary
        away_team = pd.json_normalize(game["awayTeam"])
        home_team = pd.json_normalize(game["homeTeam"])
        team_names = {
            away_team["id"][0]: away_team["abbrev"][0],
            home_team["id"][0]: home_team["abbrev"][0]
        }

        # Selecting shots and goals events only
        keep = plays["typeDescKey"].isin(["shot-on-goal", "goal"])
        shots = plays.loc[keep].copy()

        # Add info of previous event
        previous_play = plays.shift()
        
        shots["previous_ev_type"] = previous_play["typeDescKey"]
        shots["previous_ev_x"] = previous_play["details.xCoord"]
        shots["previous_ev_y"] = previous_play["details.yCoord"]
        shots["previous_ev_distance"] = np.sqrt((shots["details.xCoord"] - shots["previous_ev_x"]) ** 2 + (shots["details.yCoord"] - shots["previous_ev_y"]) ** 2)
        shots["time_from_last_ev"] = shots["secs_since_start"] - previous_play["secs_since_start"]

        ### Bonus question ###
        # Add counters
        shots["home_players"] = 5
        shots["away_players"] = 5
        shots["stopped_a_penalty"] = False
        shots["power_play_length"] = 0

        # Select penalties and their length
        penalties = plays[plays["typeDescKey"] == "penalty"]
        penalties = penalties.rename(columns=lambda c: c.replace(".", "_"))
        if "details_duration" not in penalties.columns:
            penalties["details_duration"] = np.nan
        penalties["end"] = penalties["secs_since_start"] + penalties["details_duration"] * 60 

        # Each penalty lowers the number of players by 1 in a given period. The for loop is long, but required since as much as 2 penalties can affect the same event
        if not penalties.empty:
            for penalty in penalties.itertuples(): 
                # Some penalties have no duration, so we remove them
                if penalty.details_duration not in (2, 4, 5):
                    continue
                
                # Get opponent goals during the penalty range which haven't terminated a penalty
                opp_goals = shots[
                    (shots["typeDescKey"] == "goal") & 
                    (shots["secs_since_start"] >= penalty.secs_since_start) & 
                    (penalty.end > shots["secs_since_start"]) & 
                    (shots["details.eventOwnerTeamId"] != penalty.details_eventOwnerTeamId) & 
                    (shots["stopped_a_penalty"] == False)
                    ]

                # When such a goal is scored, one minor (2 min) penalty of the underhanded team is terminated. We mark such a goal so it doesn't terminate multiple penalties
                if penalty.details_duration == 2 and not opp_goals.empty:
                    first_opp_goal = opp_goals.iloc[0]
                    penalty_end = first_opp_goal["secs_since_start"]
                    shots.loc[first_opp_goal.name, "stopped_a_penalty"] = True
                else:
                    penalty_end = penalty.end

                # Lower the number of players in all event in the defined time range if there isn't a double penalty at the same time
                is_home_team = penalty.details_eventOwnerTeamId == home_team["id"][0]
                double_penalty = not penalties[(penalties["secs_since_start"] == penalty.secs_since_start) & (penalties.index != penalty.Index) & (penalties["details_eventOwnerTeamId"] != penalty.details_eventOwnerTeamId) & (penalty.details_duration == 5)].empty

                if not double_penalty:
                    if is_home_team:
                        shots.loc[
                            (shots["secs_since_start"] > penalty.secs_since_start) &
                            (shots["secs_since_start"] <= penalty_end),
                            "home_players"
                        ] -= 1
                    else:
                        shots.loc[
                            (shots["secs_since_start"] > penalty.secs_since_start) &
                            (shots["secs_since_start"] <= penalty_end),
                            "away_players"
                        ] -= 1

                # In overtime periods, it appears there are no more than 3 skaters on the ice
                shots["home_players"] = shots["home_players"].mask(shots["periodDescriptor.number"] >= 4, 3)
                shots["away_players"] = shots["away_players"].mask(shots["periodDescriptor.number"] >= 4, 3)


        # Calculate duration of power-play
        # We must make a for loop here to access the updated previous shot
        for shot in shots.itertuples():
            if shot.home_players != shot.away_players:
                shots.loc[shots["eventId"] == shot.eventId, "power_play_length"] = shot.time_from_last_ev + shots.shift()["power_play_length"]


        # Column renaming and adding
        shots = shots.reindex(columns=list(column_names)).rename(columns=column_names)
        shots["game_id"] = game["id"]
        shots["season_id"] = game["season"]
        shots["game_type"] = game["gameType"]
        shots["is_goal"] = shots["event_type"].eq("goal")

        # Player names
        shots["shooting_player"] = shots["shooting_player"].fillna(shots["scoring_player"]).map(player_names)
        shots["home_team"] = game["homeTeam"]["abbrev"]
        shots = shots.drop(columns="scoring_player")
        shots["goalie"] = shots["goalie"].map(player_names)

        # Empty net goals have to be inferred
        shots["empty_net_goals"] = shots["goalie"].isna()

        # Coordinates in integers, team names
        shots = shots.astype({"team": "int32", "x": "Int32", "y": "Int32"})
        shots["team"] = shots["team"].map(team_names)

        # Rink side: We sum the x coordinates of every home team shot to determine which side of the ring it's on.
        # If the sum is negative, most of their shots were taken on the left side of the rink, so they are on the 
        # right, and vice versa. We iterate over every period since they change sides each period
        period_number = shots["period"].unique()
        for period in range(len(period_number)):
            x_home = shots[(shots["home_team"] == shots["team"]) & (shots["period"] == period_number[period])]["x"].sum()
            if x_home < 0:
                shots.loc[shots["period"] == period_number[period], "home_team_side"] = "right"
            else:
                shots.loc[shots["period"] == period_number[period], "home_team_side"] = "left"

        # Normalized coordinates: for steps 4 and 5. We transpose left-side shots coordinates to right-side coordinates 
        # to make them comparable. Left-side shots are done by right-side teams, so we transpose coordinates of teams on
        # the right, i.e. either home teams when home_team_side == 'right' OR away teams when home_team_side == 'left'
        left_side_shots = ((shots["team"] == shots["home_team"]) & (shots['home_team_side'] == "right")) | ((shots["team"] != shots["home_team"]) & (shots["home_team_side"] == "left"))
        
        shots["x_normalized"] = np.where(left_side_shots, 0-shots["x"], shots["x"])
        shots["y_normalized"] = np.where(left_side_shots, 0-shots["y"], shots["y"])

        # Strength derived from situation_code. We first make comparable reversed_code where the team responsible for the shoot is always on the left side of the string (instead of having the away team first). Then we compare 2nd and 3rd numbers of reversed_code (respectively the attacking and defending teams' skater numbers) and give the appropriate label for the situation. We drop the now useless reversed_code
        shots["reversed_code"] = np.where(shots["team"] == shots["home_team"], shots["situation_code"].str[::-1], shots["situation_code"])

        # First number is the shooting team
        first = shots["reversed_code"].str[1].astype(int)
        second = shots["reversed_code"].str[2].astype(int)

        shots["strength"] = np.select([first > second, first < second], ["power_play", "shorthanded"], "even")
        shots = shots.drop(columns="reversed_code")

        ### Feature engineering II ###
        shots["rebound"] = shots["previous_ev_type"].eq("shot-on-goal")

        # Angles and distance: we use normalized_x/y to always have the goal at point (89, 0)
        # In both angle and distance computation, (y_normalized - 0) is simplified to y_normalized
        # angle_from_south computed to range from 0 (south of goal, e.g. (89, -10)) to 180 (north of goal, e.g. (89, 10))
        shots["distance_from_net"] = np.sqrt((shots["x_normalized"] - 89) ** 2 + shots["y_normalized"] ** 2)
        shots["angle_from_south"] = np.degrees(np.arctan2(-(shots["x_normalized"] - 89), -shots["y_normalized"]))

        # Question 4 asks for positive values of angles, taking the west direction (e.g. at (80, 0)) as 0 degrees, so we shift all angles after computing the difference with previous rebound
        previous_shot = shots.shift()
        shots["angle_difference"] = np.where(shots["rebound"] == True, np.abs(shots["angle_from_south"]-previous_shot["angle_from_south"]), 0)
        shots["angle"] = np.abs(shots["angle_from_south"] - 90)
        shots["speed"] = shots["previous_ev_distance"] / shots["time_from_last_ev"]

        all_plays.append(shots)

    df = pd.concat(all_plays, ignore_index=True)
    df = df.astype({"x": "float64", "y": "float64"})
    return df


df = tidy_games()


"""
# For question 3.
pd.set_option("display.max_columns", None)
print(df.head(10)) 


# To download the df, uncomment here
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
result.to_csv(DATA_DIR / "tidy_games.csv", index=False)
"""


# Milestone 2 step 4.4: Bonus feature evaluation
row_number = len(df)
agreements = df[(df["home_players"] == df["situation_code"].astype(str).str[2].astype(int)) & 
                (df["away_players"] == df["situation_code"].astype(str).str[1].astype(int))
                ]
disagreements = df[~df.index.isin(agreements.index)]
agreement_number = len(agreements)
proportion = agreement_number/row_number*100

print(disagreements[["home_players", "away_players", "situation_code", "game_id", "period", "time_in_period"]].head(20))
print(f"df length: {row_number}")
print(f"number of agreements: {len(agreements)}")
print(f"disagreement number: {len(disagreements)}")
print(f"proportion: {proportion:2f}%")


# Export to wandb
import wandb

run = wandb.init(entity="faycal-kilali-university-of-montreal", project="IFT6758-2026-B03", name="part4")

# create a wandb Artifact for each meaningful step
artifact = wandb.Artifact(
    "wpg_v_wsh_2017021065",
    type="dataset"
)

# add data
my_table = wandb.Table(dataframe=df.loc[df["game_id"] == "2017021065"])
artifact.add(my_table, "wpg_v_wsh_2017021065")
run.log_artifact(artifact)