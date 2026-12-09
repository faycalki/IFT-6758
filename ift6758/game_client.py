from pathlib import Path
import os
import json
import pandas as pd
import numpy as np
import requests

class live_game_client:
    def __init__(self):
        self.seen_shots = set()

    def ping(self, game_id: int):
        """Takes a game id, queries the NHL API for that id. Returns a df containing shots that have not been already seen by the client, 
        with minimal feature engineering, if game_id exists. Else, returns None."""

        url = f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"
        
        # Download game
        response = requests.get(url, timeout=30)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        game = response.json()

        plays = pd.json_normalize(game["plays"])
        shots = plays.loc[plays["typeDescKey"].isin(["shot-on-goal", "goal"])].copy()
        
        ### Cleaning/transforming ###

        # Retain pertinent features
        column_names = {
                "periodDescriptor.number": "period",
                "periodDescriptor.periodType": "period_type",
                "timeInPeriod": "time_in_period",
                "typeDescKey": "event_type",
                "details.xCoord": "x",
                "details.yCoord": "y",
                "details.eventOwnerTeamId": "team",
                "situationCode": "situation_code",
                "homeTeamDefendingSide": "home_team_side"
            }
        shots = shots.reindex(columns=list(column_names)).rename(columns=column_names)

        shots["home_team"] = game["homeTeam"]["id"]
        shots["is_goal"] = shots["event_type"].eq("goal").astype(int)

        # Empty net
        code = shots["situation_code"].astype(str).str.zfill(4)
        shooter_is_home = shots["team"] == shots["home_team"]
        opp_goalie = code.str[0].where(shooter_is_home, code.str[3])  # home shooter -> away goalie digit
        shots["empty_net"] = (opp_goalie == "0").astype(int)


        # Recent years' games have a homeTeamDefendingSide. We feature-engineer those that don't
        if not shots["home_team_side"].iloc[0] in ("left", "right"):

            # Home team side 
            shots["even_period"] = (shots["period"] % 2 == 0).astype(int)
            home_grouped_shots = shots[shots["home_team"] == shots["team"]].groupby(["even_period"])
            away_grouped_shots = shots[shots["home_team"] != shots["team"]].groupby(["even_period"])

            x_home = home_grouped_shots["x"].sum()
            x_away = away_grouped_shots["x"].sum()

            # loc[0] and loc[1] correspond to uneven and even periods respectively. The substractions we use as conditions ask which 
            # side is used for attacking on uneven periods, with data augmented from even periods
            shots["home_team_side"] = "right"
            if (x_home.loc[0] - x_home.loc[1]) > 0:             # home plays left side on uneven periods
                shots["home_team_side"] = shots["home_team_side"].mask(shots["even_period"] == False, "left")
            elif (x_home.loc[0] - x_home.loc[1]) < 0:           # home plays right side on uneven periods
                shots["home_team_side"] = shots["home_team_side"].mask(shots["even_period"] == True, "left")
            else:                                               # if the home team didn't score any goal
                if (x_away.loc[0] - x_away.loc[1]) > 0:         # away plays left side on uneven periods
                    shots["home_team_side"] = shots["home_team_side"].mask(shots["even_period"] == True, "left")
                elif (x_away.loc[0] - x_away.loc[1]) < 0:       # away plays right side on uneven periods
                    shots["home_team_side"] = shots["home_team_side"].mask(shots["even_period"] == False, "left")
                else:                                           # this system cannot be trusted in games where no team has scored
                    shots["home_team_side"] = np.nan

        # Distance from net
        # Create a series and place it within the net_x column of df
        shots["net_x"] = 89  # Right side net
        
        # Coordinate of left net
        shots.loc[
            ((shots["team"] == shots["home_team"]) & (shots["home_team_side"] == "right"))
            | ((shots["team"] != shots["home_team"]) & (shots["home_team_side"] == "left")),
            "net_x",  # Select this column
        ] = -89
        
        # Create series (aka a 1-dimensional array) and place it into the shot_distance column of df
        shots["distance_from_net"] = np.sqrt((shots["x"] - shots["net_x"]) ** 2 + shots["y"] ** 2)

        # Angle from net
        delta_x = (shots["net_x"] - shots["x"]) * np.sign(shots["net_x"]) # account for direction of net
        shots["angle_from_net"] = np.degrees(np.arctan2(np.abs(shots["y"]), delta_x))

        ### Filter existing shots ### 

        # Give a unique code to every shot. We put this after feature engineering to access the 
        # position of other shots, allowing us to determine where team sides are
        shots["shot_id"] = str(game['id']) + "-" + shots.index.astype(str)

        # Keep shots whose id isn't in the list of seen shots. Update lists of shots and shot ids
        keep = shots[~(shots["shot_id"].isin(self.seen_shots))].copy()
        self.seen_shots.update(keep["shot_id"].to_list())   

        return keep
