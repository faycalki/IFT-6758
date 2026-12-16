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

# ============================================================
# BONUS: NHL GAME ANALYTICS DASHBOARD
# ============================================================

import plotly.graph_objects as go

st.divider()
st.header("NHL Game Analytics Dashboard")

st.write(
    "Explore shot locations, expected goal probabilities, and "
    "team performance using interactive visualizations generated "
    "from live NHL play-by-play data and our trained prediction model."
)

# Work with a copy so the original prediction data is unchanged
analytics = shots.copy()

# Ensure numerical columns are valid
for column in ["x", "y", "xG", "is_goal", "period",
               "distance_from_net", "angle_from_net"]:
    if column in analytics.columns:
        analytics[column] = pd.to_numeric(
            analytics[column], errors="coerce"
        )

# Remove rows without shot coordinates
analytics = analytics.dropna(subset=["x", "y"])

if analytics.empty:
    st.info("No shot-location data is available for this game yet.")

else:
    # --------------------------------------------------------
    # 1. Interactive filters
    # --------------------------------------------------------

    st.subheader("1. Interactive Shot Map")

    home_id = home["id"]
    away_id = away["id"]

    team_names = {
        home_id: home_name,
        away_id: away_name
    }

    available_teams = [
        team for team in analytics["team"].dropna().unique()
    ]

    team_options = ["All Teams"] + [
        team_names.get(team, str(team))
        for team in available_teams
    ]

    col1, col2 = st.columns(2)

    with col1:
        selected_team = st.selectbox(
            "Select team",
            team_options,
            key="bonus_team_filter"
        )

    available_periods = sorted(
        analytics["period"].dropna().unique()
    )

    with col2:
        selected_period = st.selectbox(
            "Select period",
            ["All Periods"] + available_periods,
            key="bonus_period_filter"
        )

    filtered = analytics.copy()

    if selected_team != "All Teams":
        selected_id = next(
            team_id for team_id, name in team_names.items()
            if name == selected_team
        )
        filtered = filtered[filtered["team"] == selected_id]

    if selected_period != "All Periods":
        filtered = filtered[
            filtered["period"] == selected_period
        ]

    if filtered.empty:
        st.warning("No shots match the selected filters.")

    else:
        # ----------------------------------------------------
        # 2. Shot location visualization
        # ----------------------------------------------------

        fig = go.Figure()

        # Draw simplified hockey rink
        rink_shapes = [
            dict(
                type="rect",
                x0=-100, y0=-42.5,
                x1=100, y1=42.5,
                line=dict(color="black", width=3)
            ),
            dict(
                type="line",
                x0=0, y0=-42.5,
                x1=0, y1=42.5,
                line=dict(color="red", width=2)
            ),
            dict(
                type="line",
                x0=-25, y0=-42.5,
                x1=-25, y1=42.5,
                line=dict(color="blue", width=2)
            ),
            dict(
                type="line",
                x0=25, y0=-42.5,
                x1=25, y1=42.5,
                line=dict(color="blue", width=2)
            ),
            dict(
                type="circle",
                x0=-15, y0=-15,
                x1=15, y1=15,
                line=dict(color="red", width=1)
            )
        ]

        # Separate goals and non-goals
        non_goals = filtered[filtered["is_goal"] == 0]
        goals = filtered[filtered["is_goal"] == 1]

        hover_columns = [
            column for column in [
                "distance_from_net",
                "angle_from_net",
                "xG",
                "period",
                "time_in_period"
            ]
            if column in filtered.columns
        ]

        def add_shot_trace(data, name, color, symbol):
            if data.empty:
                return

            fig.add_trace(
                go.Scatter(
                    x=data["x"],
                    y=data["y"],
                    mode="markers",
                    name=name,
                    marker=dict(
                        size=11,
                        color=color,
                        symbol=symbol,
                        line=dict(width=1, color="white")
                    ),
                    customdata=data[hover_columns].to_numpy(),
                    hovertemplate=(
                        "<b>" + name + "</b><br>"
                        "X: %{x:.1f}<br>"
                        "Y: %{y:.1f}<br>"
                        + "<br>".join(
                            [
                                f"{column}: %{{customdata[{i}]}}"
                                for i, column in enumerate(hover_columns)
                            ]
                        )
                        + "<extra></extra>"
                    )
                )
            )

        add_shot_trace(
            non_goals, "Shots (No Goal)", "royalblue", "circle"
        )

        add_shot_trace(
            goals, "Goals", "green", "star"
        )

        fig.update_layout(
            title="NHL Shot Location Map",
            xaxis=dict(
                range=[-105, 105],
                showgrid=False,
                zeroline=False,
                title="Rink X Coordinate",
                scaleanchor="y",
                scaleratio=1
            ),
            yaxis=dict(
                range=[-47, 47],
                showgrid=False,
                zeroline=False,
                title="Rink Y Coordinate"
            ),
            shapes=rink_shapes,
            height=550,
            template="plotly_white",
            legend_title="Shot Result"
        )

        st.plotly_chart(fig, use_container_width=True)

        # ----------------------------------------------------
        # 3. Key statistics
        # ----------------------------------------------------

        st.subheader("2. Shot Performance")

        total_shots = len(filtered)
        total_goals = int(filtered["is_goal"].sum())
        shooting_percentage = (
            total_goals / total_shots * 100
            if total_shots else 0
        )

        average_xg = (
            filtered["xG"].mean()
            if "xG" in filtered.columns else 0
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric("Total Shots", total_shots)
        metric2.metric("Goals", total_goals)
        metric3.metric(
            "Shooting %",
            f"{shooting_percentage:.1f}%"
        )
        metric4.metric(
            "Average xG",
            f"{average_xg:.3f}"
        )

        # ----------------------------------------------------
        # 4. Expected goals distribution
        # ----------------------------------------------------

        st.subheader("3. Expected Goals Distribution")

        if "xG" in filtered.columns:
            xg_data = filtered.dropna(subset=["xG"])

            if not xg_data.empty:
                fig_xg = go.Figure()

                fig_xg.add_trace(
                    go.Histogram(
                        x=xg_data["xG"],
                        nbinsx=20,
                        name="Shot xG",
                        marker_color="royalblue"
                    )
                )

                fig_xg.update_layout(
                    title="Distribution of Predicted Goal Probabilities",
                    xaxis_title="Expected Goal Probability",
                    yaxis_title="Number of Shots",
                    template="plotly_white",
                    height=400
                )

                st.plotly_chart(
                    fig_xg, use_container_width=True
                )

        # ----------------------------------------------------
        # 5. Period-wise performance
        # ----------------------------------------------------

        st.subheader("4. Period-wise Performance")

        period_data = (
            analytics.groupby("period")
            .agg(
                shots=("is_goal", "count"),
                goals=("is_goal", "sum"),
                xG=("xG", "sum")
            )
            .reset_index()
        )

        if not period_data.empty:
            fig_period = go.Figure()

            fig_period.add_trace(
                go.Bar(
                    x=period_data["period"],
                    y=period_data["shots"],
                    name="Shots"
                )
            )

            fig_period.add_trace(
                go.Bar(
                    x=period_data["period"],
                    y=period_data["goals"],
                    name="Goals"
                )
            )

            fig_period.update_layout(
                title="Shots and Goals by Period",
                xaxis_title="Period",
                yaxis_title="Number of Events",
                barmode="group",
                template="plotly_white",
                height=400
            )

            st.plotly_chart(
                fig_period, use_container_width=True
            )

            st.dataframe(
                period_data.rename(
                    columns={
                        "period": "Period",
                        "shots": "Total Shots",
                        "goals": "Goals",
                        "xG": "Expected Goals"
                    }
                ),
                hide_index=True,
                use_container_width=True
            )

st.write(
    "**Bonus functionality:** This dashboard provides interactive "
    "NHL shot-location visualization, team and period filters, "
    "expected-goal probability distributions, and period-wise "
    "performance statistics. Plotly is used to create interactive "
    "visualizations from live NHL game data and predictions produced "
    "by our deployed machine-learning model."
)
