from pathlib import Path
import os
import json
import pandas as pd
import requests
import time


# Define Constants 

#if 32 teams: 1353 is the number of games, 31 teams have 1271 games and 30 teams have 1230 games (1-indexed)
TEAMS_32_TOTAL_GAMES = 1353
TEAMS_31_TOTAL_GAMES = 1271
TEAMS_30_TOTAL_GAMES = 1230
type_of_game = {"preseason": "01", "regular": "02", "playoffs": "03", "allstar": "04"}

# Find the correct root
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)



def extract_nhl_game(gameId):
    """Copies the .json file of an NHL hockey game (almost exactly the function presented in labs) with a 0.3 sec. delay between downloads.
    Prints whether the file was saved or doesn't exist
    """

    url = f"https://api-web.nhle.com/v1/gamecenter/{gameId}/play-by-play"

    # Prepare the path for the cached raw JSON file.
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{gameId}.json"
    #print("Raw data file:", raw_path.resolve())

    # Reuse the cache or download and validate the game.
    if raw_path.exists():
        pass
    else:
        time.sleep(0.3)
        response = requests.get(url, timeout=30)
        if response.status_code == 404:
            print("Game does not exist:", gameId)
            return
        response.raise_for_status()
        downloaded_game = response.json()

        # Check we received the requested game's event data before saving it.
        assert int(downloaded_game["id"]) == int(gameId)
        assert isinstance(downloaded_game["plays"], list)
        raw_path.write_text(json.dumps(downloaded_game, indent=2), encoding="utf-8")
        print("Saved", raw_path.name)

    # Load the game from the cache so we can use it right away (needed for the loading test)
    return json.loads(raw_path.read_text(encoding="utf-8"))




def extract_all_games():
    """Ranges over all (possible) game ids and extracts their .json. If not interrupted, this should take 49 min
    """
    
    id_range = []
    playoff_numbers = [11,12,13,14,15,16,17,18,21,22,23,24,31,32,41]


    """
    32 Teams date range: 2022-Present
    31 Teams date range: 2017-2020
    30 Teams date range: Rest of years (inferred)    
    """

    for year in range(2016, 2024): # Given a year here, the game year we are looking for will be year-(year + 1), e.g; for 2016, we'd be looking at 2016-2017
        # Note: game_played range depends on number of teams of particular season, and type of game is immediately between the game ID and the plays

        # Regular Season
        if year >= 2022:
            for game_played in range(1, TEAMS_32_TOTAL_GAMES + 1):
                id_range.append(f"{year}{type_of_game.get("regular")}{game_played:04d}") 
        elif year >= 2017 and year <= 2019:
            for game_played in range(1,TEAMS_31_TOTAL_GAMES + 1):
                id_range.append(f"{year}{type_of_game.get("regular")}{game_played:04d}") 
        else:
            for game_played in range(1,TEAMS_30_TOTAL_GAMES + 1): # We make an assumption based on the old API doc here that its 30 teams since that's interpretable
                id_range.append(f"{year}{type_of_game.get("regular")}{game_played:04d}") 

        # Playoffs
        for playoff in range(len(playoff_numbers)):
            for i in range(1,8): 
                id_range.append(f"{year}{type_of_game.get("playoffs")}0{playoff_numbers[playoff]}{i}")

        # Playoffs during the pandemic season were wonky and it's hard to see the logic
        if year == 2019:                                    
            for i in range(500):
                id_range.append(f"{year}{type_of_game.get("playoffs")}0{i:03d}")

    for id in range(len(id_range)):
        extract_nhl_game(id_range[id])
    print("Done!")

               
extract_all_games()

