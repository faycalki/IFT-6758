"""
Milestone 3, Part 3: Streamlit app.

Run from the root of the repo:

    $ streamlit run streamlit_app.py

The url of the serving app is read from the SERVING_URL environment variable.
"""

import os

import pandas as pd
import requests
import streamlit as st

from ift6758.game_client import live_game_client
from ift6758.serving_client import ServingClient

ALL_FEATURES = ["distance_from_net", "angle_from_net"]

st.title("Hockey Visualization App")

# Objects kept between reruns of the script
if "game_client" not in st.session_state:
    st.session_state.game_client = live_game_client()
    st.session_state.serving_client = ServingClient()
    st.session_state.serving_client.base_url = os.environ.get(
        "SERVING_URL", "http://127.0.0.1:5000"
    )
    st.session_state.features = ["distance_from_net"]  # default model of the serving app
    st.session_state.games = {}  # game_id -> (shots with predictions, game json)

serving_client = st.session_state.serving_client

# Model selection
with st.sidebar:
    workspace = st.text_input(
        "Workspace", "faycal-kilali-university-of-montreal-org/wandb-registry-model"
    )
    model = st.text_input("Model", "nhl-xg-part3")
    version = st.text_input("Version", "latest")
    filename = st.text_input("Filename", "logistic_distance_from_net.npz")

    if st.button("Download model"):
        response = serving_client.download_registry_model(
            workspace, model, version, filename
        )
        if "failed" in str(response):
            st.error(response)
        else:
            # The filename tells which features the model was trained on
            st.session_state.features = [f for f in ALL_FEATURES if f in filename]
            st.success(response)

    st.write(f"Model features: {st.session_state.features}")

# Game selection
game_id = st.text_input("Game ID", "2021020329")

if st.button("Ping game"):
    new_shots = st.session_state.game_client.ping(game_id)

    if new_shots is None:
        st.error(f"Game {game_id} not found.")
    else:
        # Only the new shots are sent to the model
        if new_shots.empty:
            new_shots["xG"] = []
        else:
            X = new_shots[st.session_state.features]
            new_shots["xG"] = serving_client.predict(X)[0].values

        old_shots = st.session_state.games.get(game_id, (None, None))[0]
        shots = pd.concat([old_shots, new_shots])

        # Team names, period, time left and score
        url = f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"
        game = requests.get(url, timeout=30).json()

        st.session_state.games[game_id] = (shots, game)

if game_id in st.session_state.games:
    shots, game = st.session_state.games[game_id]
    home, away = game["homeTeam"], game["awayTeam"]
    home_name, away_name = home["commonName"]["default"], away["commonName"]["default"]

    st.subheader(f"Game {game_id}: {home_name} vs {away_name}")
    period = game.get("periodDescriptor", {}).get("number", "-")
    time_left = game.get("clock", {}).get("timeRemaining", "-")
    st.text(f"Period {period} - {time_left} left")

    col_home, col_away = st.columns(2)
    for col, team, name in [(col_home, home, home_name), (col_away, away, away_name)]:
        xg = shots.loc[shots["team"] == team["id"], "xG"].sum()
        score = team.get("score", 0)
        col.metric(
            label=f"{name} xG (actual)",
            value=f"{xg:.1f} ({score})",
            delta=f"{xg - score:.1f}",
        )

    st.subheader("Data used for predictions (and predictions)")
    st.dataframe(shots.set_index("shot_id")[ALL_FEATURES + ["is_goal", "empty_net", "xG"]])
