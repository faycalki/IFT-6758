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
        "time_from_last_ev": "time_from_last_ev"
    }

    raw_dir = Path(__file__).parent / "data" / "raw"
    for raw_path in tqdm(sorted(raw_dir.glob("*.json"))):

        # Reading relevant info in the json
        game = json.loads(raw_path.read_text(encoding="utf-8"))
        plays = pd.json_normalize(game["plays"])
        
        # Set the time in seconds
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

        # Add previous event info
        previous_play = plays.shift()
        
        shots["previous_ev_type"] = previous_play["typeDescKey"]
        shots["previous_ev_x"] = previous_play["details.xCoord"]
        shots["previous_ev_y"] = previous_play["details.yCoord"]
        shots["previous_ev_distance"] = np.sqrt((shots["details.xCoord"] - shots["previous_ev_x"]) ** 2 + (shots["details.yCoord"] - shots["previous_ev_y"]) ** 2)
        shots["time_from_last_ev"] = shots["secs_since_start"] - previous_play["secs_since_start"]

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

        ### Feature engineering II ###
        shots["rebound"] = shots["previous_ev_type"].eq("shot-on-goal")

        # Angles and distance: we use normalized_x/y to always have the goal at point (89, 0)
        # In both angle and distance computation, (y_normalized - 0) is simplified to y_normalized
        # angle_from_south computed to range from 0 (south of goal, e.g. (89, -10)) to 180 (north of goal, e.g. (89, 10))
        shots["distance_from_net"] = np.sqrt((shots["x_normalized"] - 89) ** 2 + shots["y_normalized"] ** 2)
        shots["angle_from_south"] = np.degrees(np.arctan2(-(shots["x_normalized"] - 89), -shots["y_normalized"]))

        # Question 4 asks for the angle taking the west as 0 (e.g. at (80, 0)), so we shift all angles after computing the difference with previous rebound
        previous_shot = shots.shift()
        shots["angle_difference"] = np.where(shots["rebound"] == True, np.abs(shots["angle_from_south"]-previous_shot["angle_from_south"]), 0)
        shots["angle"] = np.abs(shots["angle_from_south"] - 90)
        shots["speed"] = shots["previous_ev_distance"] / shots["time_from_last_ev"]

        # Remove useless columns
        shots = shots.drop(columns=["reversed_code"])


        all_plays.append(shots)
    df = pd.concat(all_plays, ignore_index=True)
    return df


result = tidy_games()



# For question 3.
pd.set_option("display.max_columns", None)
print(result.head(10)) 

# Download to a reusable .csv
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
result.to_csv(DATA_DIR / "tidy_games.csv", index=False)
