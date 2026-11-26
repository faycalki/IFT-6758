
from pathlib import Path

PROJECT_DIR = Path("/content/IFT-6758")

files = list(PROJECT_DIR.rglob("tidy_games.csv"))

if files:
    for file in files:
        print("Dataset found:", file.resolve())
else:
    print("tidy_games.csv not found!")


"""FEATURE ENGINEERING 2"""

"#Import libraries required to visualize and run code"

import os
import time
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm




"#Set the project path and load the existing dataset"
PROJECT_DIR = Path("/content/IFT-6758")

DATA_DIR = PROJECT_DIR / "ift6758" / "data_collection" / "data"

DATA_PATH = DATA_DIR / "tidy_games.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

tidy_all = pd.read_csv(DATA_PATH)



"Prepare and filter the data"

tidy = tidy_all.copy()

# Keep regular-season games only
tidy = tidy[tidy["game_type"] == 2].copy()

# Remove shootout events
tidy = tidy[tidy["period_type"] != "SO"].copy()

# Remove rows without normalized coordinates
tidy = tidy.dropna(
    subset=["x_normalized", "y_normalized"]
).copy()

# Ensure binary target
tidy["is_goal"] = tidy["is_goal"].astype(int)

tidy = tidy.reset_index(drop=True)

"""Creates basic shot features (Part 4 – Q1)"""

NET_X = 89.0                    #Assumed = Standard NHL Coordinates from goal

def add_basic_features(df):

    df = df.copy()

    # Convert time into seconds
    time_parts = df["time_in_period"].str.split(":", expand=True).astype(int)

    df["period_seconds"] = (
        time_parts[0] * 60 + time_parts[1]
    )

    # Total game time
    df["game_seconds"] = (
        (df["period"] - 1) * 1200
        + df["period_seconds"]
    )

    # Identify whether the shooter belongs to the home team
    df["shooter_is_home"] = (
        df["team"] == df["home_team"]
    ).astype(int)

    # Determine attacking direction
    df["attack_dir"] = np.where(
        (
            (df["shooter_is_home"] == 1)
            & (df["home_team_side"] == "left")
        )
        |
        (
            (df["shooter_is_home"] == 0)
            & (df["home_team_side"] == "right")
        ),
        1,
        -1
    )

    # Use normalized coordinates
    df["x_coord"] = df["x_normalized"]
    df["y_coord"] = df["y_normalized"]

    dx = NET_X - df["x_coord"]
    dy = df["y_coord"]

    # Distance from the goal
    df["shot_distance"] = np.hypot(dx, dy)

    # Shot angle
    df["shot_angle_signed"] = np.degrees(
        np.arctan2(dy, dx)
    )

    df["shot_angle"] = np.degrees(
        np.arctan2(np.abs(dy), dx)
    )

    return df


feats = add_basic_features(tidy)



"""Download NHL play-by-play events (to calculate previous events and rebound)
it will take time aprroximately 5 minutes depends on GPU"""

API_URL = "https://api-web.nhle.com/v1/gamecenter/{}/play-by-play"

def fetch_game_json(game_id, retries=5):

    for attempt in range(retries):

        try:
            response = requests.get(
                API_URL.format(game_id),
                headers={
                    "User-Agent": "Mozilla/5.0"
                },
                timeout=30
            )

            if response.status_code == 200:
                return response.json()

            if response.status_code == 404:
                return None

        except requests.RequestException:
            pass

        time.sleep(2 ** attempt)

    return None
"convert response into structured dataframe"
def parse_game(js):

    game_id = js["id"]
    home_id = js["homeTeam"]["id"]

    rows = []

    for play in js.get("plays", []):

        if "timeInPeriod" not in play:
            continue

        details = play.get("details") or {}

        period_info = play.get("periodDescriptor") or {}

        minutes, seconds = map(
            int,
            play["timeInPeriod"].split(":")
        )

        owner = details.get("eventOwnerTeamId")

        is_penalty = (
            play.get("typeDescKey") == "penalty"
        )

        rows.append({

            "game_id": game_id,

            "event_id": play.get("eventId"),

            "sort_order": play.get(
                "sortOrder",
                play.get("eventId")
            ),

            "period": period_info.get("number"),

            "period_type": period_info.get("periodType"),

            "period_seconds": minutes * 60 + seconds,

            "type_desc": play.get("typeDescKey"),

            "x_raw": details.get("xCoord"),

            "y_raw": details.get("yCoord"),

            "owner_is_home": (
                None if owner is None
                else int(owner == home_id)
            ),

            "pen_code": (
                details.get("typeCode")
                if is_penalty else None
            ),

            "pen_duration": (
                details.get("duration")
                if is_penalty else None
            )

        })

    events = pd.DataFrame(rows)

    numeric_columns = [
        "event_id",
        "sort_order",
        "period",
        "period_seconds",
        "x_raw",
        "y_raw",
        "owner_is_home",
        "pen_duration"
    ]

    for col in numeric_columns:
        events[col] = pd.to_numeric(
            events[col],
            errors="coerce"
        )

    return events

"download events for every game in your dataset"
def fetch_and_parse(game_id):

    js = fetch_game_json(game_id)

    if js is None:
        return None

    return parse_game(js)


game_ids = sorted(feats["game_id"].unique())

print("Total games to download:", len(game_ids))

with ThreadPoolExecutor(max_workers=8) as executor:

    downloaded = list(
        tqdm(
            executor.map(fetch_and_parse, game_ids),
            total=len(game_ids),
            desc="Downloading NHL events"
        )
    )

valid_events = [
    df for df in downloaded
    if df is not None and not df.empty
]

if len(valid_events) != len(game_ids):
    failed = [
        game_ids[i]
        for i, df in enumerate(downloaded)
        if df is None or df.empty
    ]

    raise RuntimeError(
        f"Failed to retrieve events for {len(failed)} games. "
        f"First failed IDs: {failed[:10]}. "
        "Retry this step before continuing."
    )

events = pd.concat(
    valid_events,
    ignore_index=True
)

events = (
    events
    .drop_duplicates(["game_id", "event_id"])
    .sort_values(["game_id", "sort_order"])
    .reset_index(drop=True)
)

print("\nNHL events downloaded successfully!")
print("Total events:", len(events))
print("Total games:", events["game_id"].nunique())

display(events.head())

"""Question 2

"""

"""Creates previous-event features"""
def add_last_event_features(shots, events):

    ev = events.copy()

    ev = ev.sort_values(
        ["game_id", "sort_order"]
    ).reset_index(drop=True)

    # Calculate absolute game time
    ev["game_seconds"] = (
        (ev["period"] - 1) * 1200
        + ev["period_seconds"]
    )

    group = ev.groupby("game_id")

    previous_columns = [
        "type_desc",
        "x_raw",
        "y_raw",
        "game_seconds",
        "period",
        "owner_is_home"
    ]

    # Retrieve the immediately preceding event
    for col in previous_columns:

        ev["prev_ " + col] = (
            group[col].shift(1)
        )

    # Retain shot and goal events
    previous_events = ev[
        ev["type_desc"].isin(
            ["shot-on-goal", "goal"]
        )
    ][
        [
            "game_id",
            "event_id",
            "prev_ type_desc",
            "prev_ x_raw",
            "prev_ y_raw",
            "prev_ game_seconds",
            "prev_ period",
            "prev_ owner_is_home"
        ]
    ]

    # Merge previous events with the shot dataset
    result = shots.merge(
        previous_events,
        on=["game_id", "event_id"],
        how="left"
    )

    # Previous event type
    result["last_event_type"] = (
        result["prev_ type_desc"]
    )

    # Previous event coordinates in the shooter's frame
    result["last_x"] = (
        result["prev_ x_raw"] * result["attack_dir"]
    )

    result["last_y"] = (
        result["prev_ y_raw"] * result["attack_dir"]
    )

    same_period = (
        result["prev_ period"] == result["period"]
    )

    # Time since previous event
    result["time_since_last"] = (
        result["game_seconds"]
        - result["prev_ game_seconds"]
    ).where(same_period)

    # Distance from previous event
    result["distance_from_last"] = np.hypot(
        result["x_coord"] - result["last_x"],
        result["y_coord"] - result["last_y"]
    ).where(same_period)

    # Determine whether previous event belongs to shooter's team
    result["last_event_same_team"] = np.where(
        result["prev_ owner_is_home"].isna(),
        np.nan,
        (
            result["prev_ owner_is_home"]
            == result["shooter_is_home"]
        ).astype(float)
    )

    return result


feats = add_last_event_features(
    feats,
    events
)

"""Question 3"""

"""Creates rebound and speed features"""
def add_rebound_speed_features(df):

    df = df.copy()

    # Identify rebounds
    df["rebound"] = (
        df["last_event_type"] == "shot-on-goal"
    ).astype(int)

    # Calculate previous shot angle
    previous_angle = np.degrees(
        np.arctan2(
            df["last_y"],
            NET_X - df["last_x"]
        )
    )

    # Calculate angle change for rebounds
    df["angle_change"] = np.where(
        df["rebound"] == 1,
        np.abs(
            df["shot_angle_signed"] - previous_angle
        ),
        0.0
    )

    # Calculate puck movement speed
    df["speed"] = (
        df["distance_from_last"]
        / df["time_since_last"].clip(lower=1)
    )

    return df


feats = add_rebound_speed_features(feats)


"""Creates power-play and penalty features"""

#defining the penalty rules
def penalty_spec(code, duration):

    code = (
        str(code).upper()
        if code is not None and not pd.isna(code)
        else ""
    )

    # These penalties do not create a power play
    if code in ("MIS", "GAME", "GMIS", "PS"):
        return None

    if duration is None or pd.isna(duration):

        duration = {
            "MIN": 2,
            "BEN": 2,
            "MAJ": 5,
            "MAT": 5
        }.get(code)

    if duration in (2, 4):
        return int(duration), False

    if duration == 5:
        return 5, True

    return None

  #creates the power-play simulator
def simulate_powerplay(rows):

    running = {
        True: [],
        False: []
    }

    queue = {
        True: [],
        False: []
    }

    state = {
        "adv": None,
        "start": 0.0
    }

    output = []

    def update(t):

        nh = len(running[True])
        na = len(running[False])

        advantage = (
            "away" if nh > na
            else "home" if na > nh
            else None
        )

        if advantage != state["adv"]:

            state["adv"] = advantage
            state["start"] = t

    def promote(team, t):

        while queue[team] and len(running[team]) < 2:

            seconds, segments, major = queue[team].pop(0)

            running[team].append([
                t + seconds,
                segments,
                major
            ])

    def advance(t):

        while True:

            due = [
                (p[0], team, p)
                for team in (True, False)
                for p in running[team]
                if p[0] <= t
            ]

            if not due:
                break

            expiry, team, penalty = min(
                due,
                key=lambda x: x[0]
            )

            running[team].remove(penalty)

            promote(team, expiry)

            update(expiry)

    for kind, t, owner, code, duration, base, eid in rows:

        advance(t)

        owner_ok = (
            owner is not None
            and not pd.isna(owner)
        )

        if kind == "penalty":

            spec = penalty_spec(code, duration)

            if spec is None or not owner_ok:
                continue

            minutes, major = spec

            team = bool(owner)

            segments = 2 if minutes == 4 else 1

            penalty = [
                minutes * 60,
                segments,
                major
            ]

            if len(running[team]) < 2:

                running[team].append([
                    t + penalty[0],
                    segments,
                    major
                ])

            else:

                queue[team].append(tuple(penalty))

            update(t)

        else:

            nh = len(running[True])
            na = len(running[False])

            # Normal 5v5 or regular-season 3v3 overtime
            if base == 5:

                home_skaters = 5 - nh
                away_skaters = 5 - na

            else:

                home_skaters = min(
                    5,
                    3 + max(0, na - nh)
                )

                away_skaters = min(
                    5,
                    3 + max(0, nh - na)
                )

            # Record state before processing a goal
            pp_seconds = (
                t - state["start"]
                if state["adv"] is not None
                else 0.0
            )

            output.append((
                eid,
                home_skaters,
                away_skaters,
                pp_seconds
            ))

            # A power-play goal can end the opponent's minor penalty
            if kind == "goal" and owner_ok:

                scorer = bool(owner)
                opponent = not scorer

                if len(running[opponent]) > len(running[scorer]):

                    minors = [
                        p for p in running[opponent]
                        if not p[2]
                    ]

                    if minors:

                        penalty = min(
                            minors,
                            key=lambda p: p[0]
                        )

                        if penalty[0] - t > 120:

                            penalty[0] = t + 120

                        else:

                            running[opponent].remove(penalty)

                            promote(opponent, t)

                        update(t)

    return output

def add_powerplay_features(shots, events):

    ev = events[
        events["type_desc"].isin(
            ["penalty", "goal", "shot-on-goal"]
        )
    ].copy()

    ev = ev.sort_values(
        ["game_id", "sort_order"]
    )

    ev["game_seconds"] = (
        (ev["period"] - 1) * 1200
        + ev["period_seconds"]
    )

    # Regular-season overtime is 3v3
    ev["base"] = np.where(
        ev["period"] >= 4,
        3,
        5
    )

    ev["kind"] = ev["type_desc"].map({
        "penalty": "penalty",
        "goal": "goal",
        "shot-on-goal": "shot"
    })

    results = []

    columns = [
        "kind",
        "game_seconds",
        "owner_is_home",
        "pen_code",
        "pen_duration",
        "base",
        "event_id"
    ]

    for game_id, group in tqdm(
        ev.groupby("game_id"),
        desc="Calculating power-play features"
    ):

        rows = [
            tuple(row)
            for row in group[columns].itertuples(
                index=False,
                name=None
            )
        ]

        game_results = simulate_powerplay(rows)

        results.extend([
            (game_id,) + result
            for result in game_results
        ])

    pp = pd.DataFrame(
        results,
        columns=[
            "game_id",
            "event_id",
            "home_skaters",
            "away_skaters",
            "time_since_pp_start"
        ]
    )

    result = shots.merge(
        pp.drop_duplicates(
            ["game_id", "event_id"]
        ),
        on=["game_id", "event_id"],
        how="left"
    )

    is_home = result["shooter_is_home"] == 1

    result["friendly_skaters"] = np.where(
        is_home,
        result["home_skaters"],
        result["away_skaters"]
    )

    result["opposing_skaters"] = np.where(
        is_home,
        result["away_skaters"],
        result["home_skaters"]
    )

    return result


feats = add_powerplay_features(
    feats,
    events
)

"""Validating power-play features against situation codes"""
sc = feats["situation_code"].astype(str).str.zfill(4)

away_sc = sc.str[1].astype(int)
home_sc = sc.str[2].astype(int)

is_home = feats["shooter_is_home"] == 1

feats["friendly_skaters_sc"] = np.where(
    is_home,
    home_sc,
    away_sc
)

feats["opposing_skaters_sc"] = np.where(
    is_home,
    away_sc,
    home_sc
)

agree = (
    (feats["friendly_skaters"] == feats["friendly_skaters_sc"])
    &
    (feats["opposing_skaters"] == feats["opposing_skaters_sc"])
)

print(
    "Overall agreement: {:.2f}%".format(
        agree.mean() * 100
    )
)

# Exclude cases where the situation code shows a pulled goalie
six = (
    (feats["friendly_skaters_sc"] == 6)
    |
    (feats["opposing_skaters_sc"] == 6)
)

if (~six).any():

    print(
        "Agreement without pulled-goalie cases: {:.2f}%".format(
            agree[~six].mean() * 100
        )
    )

print("\nAgreement by period:")

print(
    agree.groupby(
        feats["period"].clip(upper=4)
    ).mean()
)

feats["skater_diff"] = (
    feats["friendly_skaters"]
    - feats["opposing_skaters"]
)

print("Additional features created!")

display(
    feats[
        [
            "friendly_skaters",
            "opposing_skaters",
            "skater_diff"
        ]
    ].head()
)

"""final dictionary"""

FEATURE_DICT = pd.DataFrame([

    ("game_seconds", "Total elapsed game time"),

    ("period", "Period number"),

    ("x_coord", "Normalized horizontal shot coordinate"),

    ("y_coord", "Normalized vertical shot coordinate"),

    ("shot_distance", "Distance between shot and goal"),

    ("shot_angle", "Absolute angle of the shot"),

    ("shot_type", "Type of shot"),

    ("last_event_type", "Immediately preceding event"),

    ("last_x", "Previous event X coordinate"),

    ("last_y", "Previous event Y coordinate"),

    ("time_since_last", "Time since previous event"),

    ("distance_from_last", "Distance from previous event"),

    ("rebound", "Indicates whether the shot is a rebound"),

    ("angle_change", "Change in shooting angle"),

    ("speed", "Estimated puck movement speed"),

    ("empty_net", "Indicates whether the goalie is absent"),

    ("friendly_skaters", "Number of shooting-team skaters"),

    ("opposing_skaters", "Number of opponent skaters"),

    ("time_since_pp_start", "Elapsed power-play time"),

    ("skater_diff", "Difference in skater counts"),

    ("last_event_same_team", "Whether previous event belongs to shooting team"),

    ("shooter_is_home", "Indicates whether shooter belongs to home team")

], columns=["Feature", "Description"])


display(FEATURE_DICT)

"""creating final dataset"""

ID_COLS = [
    "game_id",
    "event_id",
    "season_id",
    "game_type",
    "team",
    "home_team",
    "shooting_player"
]

NUMERIC_FEATURES = [
    "game_seconds",
    "period",
    "x_coord",
    "y_coord",
    "shot_distance",
    "shot_angle",
    "last_x",
    "last_y",
    "time_since_last",
    "distance_from_last",
    "rebound",
    "angle_change",
    "speed",
    "empty_net",
    "friendly_skaters",
    "opposing_skaters",
    "time_since_pp_start",
    "skater_diff",
    "last_event_same_team",
    "shooter_is_home"
]

CATEGORICAL_FEATURES = [
    "shot_type",
    "last_event_type"
]

ALL_FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)

final = feats[
    ID_COLS + ["is_goal"] + ALL_FEATURES
].copy()

print("Final dataset shape:", final.shape)

print("\nTarget distribution:")
print(final["is_goal"].value_counts())

print("\nFeature count:", len(ALL_FEATURES))

display(final.head())

"""Performing Data Analysis"""

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

# Goal rate by previous event
event_rate = (
    final.groupby("last_event_type")["is_goal"]
    .agg(["mean", "count"])
)

event_rate = event_rate[
    event_rate["count"] > 30
].sort_values("mean")

axes[0].barh(
    event_rate.index.astype(str),
    event_rate["mean"] * 100
)

axes[0].set_title("Goal Rate by Previous Event")
axes[0].set_xlabel("Goal Rate (%)")


# Rebound vs non-rebound
rebound_rate = (
    final.groupby("rebound")["is_goal"].mean() * 100
)

axes[1].bar(
    ["Non-rebound", "Rebound"],
    [
        rebound_rate.get(0, 0),
        rebound_rate.get(1, 0)
    ]
)

axes[1].set_title("Rebound vs Non-rebound")
axes[1].set_ylabel("Goal Rate (%)")


# Goal rate by skater difference
skater_rate = (
    final[final["empty_net"] == 0]
    .groupby("skater_diff")["is_goal"]
    .agg(["mean", "count"])
)

skater_rate = skater_rate[
    skater_rate["count"] > 30
]

axes[2].bar(
    skater_rate.index.astype(str),
    skater_rate["mean"] * 100
)

axes[2].set_title("Goal Rate by Skater Difference")
axes[2].set_xlabel("Friendly - Opposing Skaters")
axes[2].set_ylabel("Goal Rate (%)")

plt.tight_layout()
plt.show()

OUTPUT_PATH = DATA_DIR / "features_2016_2023_regular.csv"

DICTIONARY_PATH = DATA_DIR / "feature_dictionary.csv"

final.to_csv(
    OUTPUT_PATH,
    index=False
)

FEATURE_DICT.to_csv(
    DICTIONARY_PATH,
    index=False
)

print("Files saved successfully!")

print("\nFeature dataset:")
print(OUTPUT_PATH)

print("\nFeature dictionary:")
print(DICTIONARY_PATH)

print("\nFinal shape:", final.shape)

check = pd.read_csv(OUTPUT_PATH)

print("Saved dataset shape:", check.shape)

display(check.head())

"""QUESTION 5 Wandb Editing"""
#Load your final dataset
import pandas as pd

DATA_PATH = "/content/IFT-6758/ift6758/data_collection/data/features_2016_2023_regular.csv"

df = pd.read_csv(DATA_PATH)

#Filter the required game
game_df = df[df["game_id"] == 2017021065].copy()

assert not game_df.empty, "No rows found for this game ID!"
assert game_df["game_id"].nunique() == 1
assert game_df["game_id"].iloc[0] == game_id

print("Game filtering successful!")

#Upload the filtered DataFrame with all of the features that created as a CSV
import wandb
wandb.login()
run = wandb.init(project="my_project")
artifact = wandb.Artifact(
    "wpg_v_wsh_2017021065",
    type="dataset"
)

my_table = wandb.Table(dataframe=game_df)

artifact.add(
    my_table,
    "wpg_v_wsh_2017021065"
)

run.log_artifact(artifact)

print("Upload submitted!")
print("Run URL:", run.url)
print("Run path:", run.path)
wandb.finish()
