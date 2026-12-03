

import json
import pandas as pd
from pathlib import Path
import numpy as np

import gc


# 1. SET PATHS

#raw files generated from extract.py
RAW_DIR = Path("/content/data/raw")

TIDY_PATH = Path(
    "/content/IFT6758_new_dataset/data/tidy_games_new.csv"
)

TIDY_PATH.parent.mkdir(parents=True, exist_ok=True)


# 2. PROCESS ALL RAW JSON FILES

all_events = []

json_files = sorted(RAW_DIR.glob("*.json"))

print("Total raw JSON files:", len(json_files))

failed_files = []

for i, file_path in enumerate(json_files):

    try:
        with open(file_path, "r") as f:
            game = json.load(f)

        # Game-level information
        game_id = game.get("id", int(file_path.stem))
        season_id = game.get("season")
        game_type = game.get("gameType")

        home = game.get("homeTeam", {})
        away = game.get("awayTeam", {})

        home_id = home.get("id")
        away_id = away.get("id")

        home_team = home.get("abbrev")
        away_team = away.get("abbrev")

        # Map team IDs to abbreviations
        team_map = {
            home_id: home_team,
            away_id: away_team
        }

        # Extract play-by-play events
        plays = game.get("plays", [])

        for play in plays:

            details = play.get("details", {}) or {}

            period_info = play.get("periodDescriptor", {}) or {}

            event_type = play.get("typeDescKey")

            event_owner_id = details.get("eventOwnerTeamId")

            # Build one row per event
            row = {
                "event_id": play.get("eventId"),

                "period": period_info.get("number"),

                "period_type": period_info.get("periodType"),

                "time_in_period": play.get("timeInPeriod"),

                "time_remaining": play.get("timeRemaining"),

                "event_type": event_type,

                "team": team_map.get(event_owner_id),

                "event_owner_team_id": event_owner_id,

                "x": details.get("xCoord"),

                "y": details.get("yCoord"),

                "shot_type": details.get("shotType"),

                "shooting_player": details.get("shootingPlayerId"),

                "goalie": details.get("goalieInNetId"),

                "situation_code": play.get("situationCode"),

                "game_id": game_id,

                "season_id": season_id,

                "game_type": game_type,

                "is_goal": event_type == "goal",

                "home_team": home_team,

                "away_team": away_team,

                "home_team_id": home_id,

                "away_team_id": away_id,

                "home_team_side": play.get("homeTeamDefendingSide"),

                "empty_net_goals": (
                    details.get("emptyNet")
                    if event_type == "goal"
                    else False
                ),

                "sort_order": play.get("sortOrder"),

                "zone_code": details.get("zoneCode"),

                "reason": details.get("reason"),

                "hitting_player": details.get("hittingPlayerId"),

                "hittee_player": details.get("hitteePlayerId"),

                "scoring_player": details.get("scoringPlayerId"),

                "assist1_player": details.get("assist1PlayerId"),

                "assist2_player": details.get("assist2PlayerId")
            }

            all_events.append(row)

        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1}/{len(json_files)} games")

    except Exception as e:
        failed_files.append((file_path.name, str(e)))

# 3. CREATE DATAFRAME


tidy_df = pd.DataFrame(all_events)


# 4. SAVE CSV

tidy_df.to_csv(TIDY_PATH, index=False)



# Work exclusively from tidy_df
df = tidy_df.copy()

print("Dataset loaded:", df.shape)
print("Available columns:", df.columns.tolist())

# Verify required columns
required_columns = [
    "event_id", "period", "period_type", "time_in_period",
    "event_type", "team", "x", "y", "shot_type",
    "shooting_player", "situation_code", "game_id",
    "season_id", "game_type", "home_team", "away_team",
    "sort_order"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Convert numeric columns
numeric_columns = [
    "event_id", "period", "x", "y",
    "shooting_player", "game_id", "season_id",
    "game_type", "sort_order"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert event time to seconds
def time_to_seconds(value):
    if pd.isna(value):
        return np.nan

    try:
        minutes, seconds = str(value).split(":")
        return int(minutes) * 60 + int(seconds)
    except (ValueError, TypeError):
        return np.nan

df["period_seconds"] = df["time_in_period"].apply(time_to_seconds)

# Calculate elapsed game seconds
df["game_seconds"] = (
    (df["period"] - 1) * 1200
    + df["period_seconds"]
)

# Ensure coordinates are numeric
df["x"] = pd.to_numeric(df["x"], errors="coerce")
df["y"] = pd.to_numeric(df["y"], errors="coerce")


# Select shot-related events
shot_types = [
    "shot-on-goal",
    "goal",
    "missed-shot"
]

shots = df[
    df["event_type"].isin(shot_types)
].copy()

# Exclude shootout events
shots = shots[
    shots["period_type"] != "SO"
].copy()

# Remove events without coordinates
shots = shots.dropna(subset=["x", "y"]).copy()

# Target variable
shots["is_goal"] = (
    shots["event_type"] == "goal"
).astype(int)

"""Question 1 Basic Features"""

# 1. Game period
shots["game_period"] = pd.to_numeric(
    shots["period"], errors="coerce"
)

# 2. Game seconds
shots["game_seconds"] = (
    (shots["game_period"] - 1) * 1200
    + shots["period_seconds"]
)

# 3. Shot coordinates
shots["x_coord"] = shots["x"]
shots["y_coord"] = shots["y"]

# 4. Shot distance
shots["shot_distance"] = np.sqrt(
    (89 - shots["x_coord"]) ** 2
    + shots["y_coord"] ** 2
)

# 5. Shot angle
shots["shot_angle"] = np.degrees(
    np.arctan2(
        shots["y_coord"],
        89 - shots["x_coord"]
    )
)

"""Question 2 Previous events"""

# Sort all events chronologically within each game
df = df.sort_values(
    ["game_id", "sort_order"]
).copy()

# Previous event within the same game
grouped = df.groupby("game_id", sort=False)

df["last_event_type"] = grouped["event_type"].shift(1)
df["last_x"] = grouped["x"].shift(1)
df["last_y"] = grouped["y"].shift(1)
df["last_game_seconds"] = grouped["game_seconds"].shift(1)

# Extract previous event information
previous_events = df[
    [
        "game_id",
        "event_id",
        "last_event_type",
        "last_x",
        "last_y",
        "last_game_seconds"
    ]
].copy()

# Merge previous-event information into shots
shots = shots.merge(
    previous_events,
    on=["game_id", "event_id"],
    how="left",
    validate="one_to_one"
)

# Time since previous event
shots["time_since_last"] = (
    shots["game_seconds"] -
    shots["last_game_seconds"]
)

# Distance from previous event
shots["distance_from_last"] = np.sqrt(
    (shots["x_coord"] - shots["last_x"]) ** 2
    + (shots["y_coord"] - shots["last_y"]) ** 2
)

"""Question 3 Rebound features"""

# Rebound if immediately preceding event was a shot on goal
shots["rebound"] = (
    shots["last_event_type"] == "shot-on-goal"
)

# Previous event angle
shots["last_shot_angle"] = np.degrees(
    np.arctan2(
        shots["last_y"],
        89 - shots["last_x"]
    )
)

# Calculate angle difference
angle_difference = (
    shots["shot_angle"]
    - shots["last_shot_angle"]
    + 180
) % 360 - 180

shots["angle_change"] = np.where(
    shots["rebound"],
    np.abs(angle_difference),
    0
)

# Speed between consecutive events
shots["speed"] = np.where(
    shots["time_since_last"] > 0,
    shots["distance_from_last"] /
    shots["time_since_last"],
    np.nan
)

"""Bonus Question"""

# BONUS QUESTION: POWER PLAY FEATURES


TIDY_PATH = "/content/IFT6758_new_dataset/data/tidy_games_new.csv"


# 1. Load only required columns from CSV


required_columns = [
    "game_id",
    "event_id",
    "event_type",
    "situation_code",
    "team",
    "home_team",
    "period",
    "period_type",
    "time_in_period",
    "sort_order"
]

pp_events = pd.read_csv(
    TIDY_PATH,
    usecols=required_columns,
    dtype={
        "game_id": "int32",
        "event_id": "int32",
        "event_type": "category",
        "situation_code": "string",
        "team": "category",
        "home_team": "category",
        "period_type": "category"
    }
)



# 2. Extract skater counts


def extract_skaters(code):

    if pd.isna(code):
        return np.nan, np.nan

    try:
        code = str(int(float(code))).zfill(4)

        if len(code) != 4 or not code.isdigit():
            return np.nan, np.nan

        away = int(code[1])
        home = int(code[2])

        return away, home

    except (ValueError, TypeError):
        return np.nan, np.nan


skater_counts = pp_events["situation_code"].apply(
    extract_skaters
)

pp_events["code_away_skaters"] = [
    x[0] for x in skater_counts
]

pp_events["code_home_skaters"] = [
    x[1] for x in skater_counts
]

del skater_counts
gc.collect()

# 3. Simulated home and away skater counts

pp_events["sim_home_skaters"] = (
    pp_events["code_home_skaters"]
)

pp_events["sim_away_skaters"] = (
    pp_events["code_away_skaters"]
)

# 4. Calculate game time

def time_to_seconds(value):

    if pd.isna(value):
        return np.nan

    try:
        minutes, seconds = str(value).split(":")
        return int(minutes) * 60 + int(seconds)
    except:
        return np.nan


pp_events["period"] = pd.to_numeric(
    pp_events["period"], errors="coerce"
)

pp_events["sort_order"] = pd.to_numeric(
    pp_events["sort_order"], errors="coerce"
)

pp_events["period_seconds"] = (
    pp_events["time_in_period"].apply(time_to_seconds)
)

pp_events["game_seconds"] = (
    (pp_events["period"] - 1) * 1200
    + pp_events["period_seconds"]
)

# 5. Identify power-play situations

pp_events["pp_state"] = np.select(
    [
        pp_events["sim_home_skaters"] >
        pp_events["sim_away_skaters"],

        pp_events["sim_away_skaters"] >
        pp_events["sim_home_skaters"]
    ],
    [1, -1],
    default=0
)

# 6. Calculate time since power-play start

pp_events.sort_values(
    ["game_id", "sort_order"],
    inplace=True
)

pp_events.reset_index(drop=True, inplace=True)

# Detect changes in home and away skater counts
home_changed = (
    pp_events.groupby("game_id")["sim_home_skaters"]
    .transform(lambda x: x.ne(x.shift()))
)

away_changed = (
    pp_events.groupby("game_id")["sim_away_skaters"]
    .transform(lambda x: x.ne(x.shift()))
)

# Start a new segment when either count changes
pp_events["skater_combination_changed"] = (
    home_changed | away_changed
)

# Assign segment numbers within each game
pp_events["pp_segment"] = (
    pp_events.groupby("game_id")[
        "skater_combination_changed"
    ].cumsum()
)

# Find the beginning of each segment
pp_events["pp_start_seconds"] = (
    pp_events.groupby(
        ["game_id", "pp_segment"]
    )["game_seconds"]
    .transform("min")
)

# Calculate elapsed time during a skater advantage
pp_events["time_since_pp_start"] = np.where(
    (pp_events["pp_state"] != 0)
    & pp_events["game_seconds"].notna()
    & pp_events["pp_start_seconds"].notna(),

    pp_events["game_seconds"]
    - pp_events["pp_start_seconds"],

    np.nan
)




# 7. Friendly and opposing skaters

is_home = (
    pp_events["team"] == pp_events["home_team"]
)

pp_events["friendly_skaters"] = np.where(
    is_home,
    pp_events["sim_home_skaters"],
    pp_events["sim_away_skaters"]
)

pp_events["opposing_skaters"] = np.where(
    is_home,
    pp_events["sim_away_skaters"],
    pp_events["sim_home_skaters"]
)

# 8. Keep only shot events

shot_types = [
    "shot-on-goal",
    "goal",
    "missed-shot"
]

pp_features = pp_events.loc[
    pp_events["event_type"].isin(shot_types)
    & (pp_events["period_type"] != "SO"),
    [
        "game_id",
        "event_id",
        "time_since_pp_start",
        "friendly_skaters",
        "opposing_skaters",
        "code_home_skaters",
        "code_away_skaters",
        "sim_home_skaters",
        "sim_away_skaters"
    ]
].copy()

del pp_events
gc.collect()



# 9. Merge power-play features into shots FIRST

# Remove old bonus columns if they exist from a previous run
bonus_columns = [
    "time_since_pp_start",
    "friendly_skaters",
    "opposing_skaters",
    "sim_home_skaters",
    "sim_away_skaters"
]

shots.drop(
    columns=[
        col for col in bonus_columns
        if col in shots.columns
    ],
    inplace=True
)

# Merge power-play features
shots = shots.merge(
    pp_features[
        [
            "game_id",
            "event_id",
            "time_since_pp_start",
            "friendly_skaters",
            "opposing_skaters",
            "sim_home_skaters",
            "sim_away_skaters"
        ]
    ],
    on=["game_id", "event_id"],
    how="left",
    validate="one_to_one"
)



# 10. Extract situation-code skater counts

# Read situation_code only if it is not already in shots
if "situation_code" not in shots.columns:

    situation_lookup = pd.read_csv(
        TIDY_PATH,
        usecols=[
            "game_id",
            "event_id",
            "situation_code"
        ]
    )

    situation_lookup.drop_duplicates(
        subset=["game_id", "event_id"],
        inplace=True
    )

    shots = shots.merge(
        situation_lookup,
        on=["game_id", "event_id"],
        how="left",
        validate="one_to_one"
    )

    del situation_lookup
    gc.collect()


def extract_skaters(code):

    if pd.isna(code):
        return np.nan, np.nan

    try:
        code = str(int(float(code))).zfill(4)

        if len(code) != 4 or not code.isdigit():
            return np.nan, np.nan

        return int(code[1]), int(code[2])

    except (ValueError, TypeError):
        return np.nan, np.nan


skater_counts = shots["situation_code"].apply(
    extract_skaters
)

shots["code_away_skaters"] = [
    x[0] for x in skater_counts
]

shots["code_home_skaters"] = [
    x[1] for x in skater_counts
]

del skater_counts
gc.collect()

# 11. Compare simulated counts against situation code

valid = shots[
    [
        "sim_home_skaters",
        "sim_away_skaters",
        "code_home_skaters",
        "code_away_skaters"
    ]
].dropna()

agreement = (
    (valid["sim_home_skaters"] == valid["code_home_skaters"])
    &
    (valid["sim_away_skaters"] == valid["code_away_skaters"])
)



if len(valid) > 0:
    print(
        f"Skater agreement: {agreement.mean() * 100:.2f}%"
    )
else:
    print("No valid rows available for comparison.")

del valid, agreement
gc.collect()



# 12. Select final feature columns

final_columns = [
    "game_id",
    "event_id",
    "season_id",
    "game_type",
    "team",
    "home_team",
    "shooting_player",
    "is_goal",

    # Basic features
    "game_seconds",
    "game_period",
    "x_coord",
    "y_coord",
    "shot_distance",
    "shot_angle",
    "shot_type",

    # Previous-event features
    "last_event_type",
    "last_x",
    "last_y",
    "time_since_last",
    "distance_from_last",

    # Rebound features
    "rebound",
    "angle_change",
    "speed",

    # Bonus power-play features
    "time_since_pp_start",
    "friendly_skaters",
    "opposing_skaters"
]

missing_columns = [
    col for col in final_columns
    if col not in shots.columns
]

if missing_columns:
    raise KeyError(
        f"Missing columns: {missing_columns}"
    )

features_df = shots[final_columns].copy()

# 13. Save final dataset

OUTPUT_DIR = Path(
    "/content/IFT6758_new_dataset"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

#final datset with 26 columns generated as output
OUTPUT_PATH = OUTPUT_DIR / "features_final.csv"

features_df.to_csv(
    OUTPUT_PATH,
    index=False
)



gc.collect()
