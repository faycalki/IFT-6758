from pathlib import Path
import os
import json
import pandas as pd
import time
import numpy as np

### 3. Tidy data ###

def tidy_games():
    """Takes all .json files in the (parent folder)/data/raw folder and returns a dataframe
    of all shots and goals
    """

    # 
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
        "situationCode": "situation_code"
        }

    raw_dir = Path(__file__).parent / "data" / "raw"
    for raw_path in sorted(raw_dir.glob("*.json")):

        # Reading relevant info in the json
        game = json.loads(raw_path.read_text(encoding="utf-8"))
        plays = pd.json_normalize(game["plays"])
        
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

        # Varia
        shots = shots.astype({"team": "int32", "x": "Int32", "y": "Int32"})
        shots["team"] = shots["team"].map(team_names)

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