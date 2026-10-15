from pathlib import Path
import os
import json
import pandas as pd
import requests
import time

### 3. Tidy data ###

def tidy_games():
    """Takes all .json files in the (parent folder)/data/raw folder and returns a dataframe
    of all shoots and goals
    """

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
        
        game = json.loads(raw_path.read_text(encoding="utf-8"))
        plays = pd.json_normalize(game["plays"])
          
        players = pd.json_normalize(game["rosterSpots"])
        player_names = {}
        for i in range(len(players)):
            player_names[float(players["playerId"][i])] = players["firstName.default"][i] + " " + players["lastName.default"][i]
          
        keep = plays["typeDescKey"].isin(["shot-on-goal", "goal"])
        shots = plays.loc[keep].copy()
        shots = shots.reindex(columns=list(column_names)).rename(columns=column_names)
        shots["game_id"] = game["id"]
        shots["season"] = game["season"]
        shots["game_type"] = game["gameType"]
        shots["is_goal"] = shots["event_type"].eq("goal")
        shots["shooting_player"] = shots["shooting_player"].fillna(shots["scoring_player"]).map(player_names)
        shots = shots.drop(columns="scoring_player")
        shots["goalie"] = shots["goalie"].map(player_names)
        shots = shots.astype({"team": "int32", "x": "Int32", "y": "Int32"})

        all_plays.append(shots)
    df = pd.concat(all_plays, ignore_index=True)
    return df

#print(tidy_games().head(10)) 