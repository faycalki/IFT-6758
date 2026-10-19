import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from scipy import stats
from PIL import Image

df = pd.read_csv(Path(__file__).resolve().parents[1] / "data_collection" / "data" / "tidy_games.csv") 

def map_shots(plays):
    """Takes a df of plays, each having "x_normalized" and "y_normalized" coordinates, and creates a df mapping the number of shots per coordinate pair"""

    coordinate_frame = pd.DataFrame(0, index=range(-42, 43, 5), columns=range(25, 101, 5))

    # Removing NaNs and shots in the defensive/neutral zones
    plays = plays[plays["x_normalized"].notna() & plays["y_normalized"].notna() & (plays["x_normalized"] >= 25)].reset_index(drop=True)
    
    for play in range(len(plays)):
        x = plays["x_normalized"][play]
        y = plays["y_normalized"][play]
        coordinate_frame.loc[int(round(y/5) * 5 - 2), int(round(x/5) * 5)] += 1

    return coordinate_frame

def shot_map_figure(df, season):
    """Takes a df listing shots and goals specs, and a year. Returns a figure showing a team's shot map compared with the league's average for the year. The figure is interactive so that you can choose a specific team. The variable season needs to be of a form like 20162017, with two concatenated years"""

    # Isolating and counting games. Report NaNs for later
    season_plays = df[df["season_id"] == season]
    season_game_number = season_plays["game_id"].nunique()
    na_number = season_plays[season_plays["x_normalized"].isna() | season_plays["y_normalized"].isna()].shape[0]

    # Building a league_average df giving the average shot per hour of every coordinate. follows the formula suggested in the assignment
    league_average = map_shots(season_plays).div(2 * season_game_number)

    # Counting teams participating that year
    team_list = sorted(season_plays["team"].unique())

    # For each team, generate a heatmap comparing its shots to the league average using the provided formula
    team_shot_maps = {}
    team_excess_shots_per_hour = {}

    for team in team_list:
        team_plays = season_plays[season_plays["team"] == team].reset_index(drop=True)
        team_game_number = team_plays["game_id"].nunique()
        team_shot_maps.update({team: map_shots(team_plays).div(team_game_number).sub(league_average)})
        team_excess_shots_per_hour.update({team: team_shot_maps[team].values.sum()})
    
    # Create figure
    fig = go.Figure()

    # Create a trace heatmap for every team. Only the alphabetically first one is visible
    first = True
    for team in team_shot_maps:
        df = team_shot_maps[team].T
        fig.add_trace(go.Heatmap(z=df, x=df.columns, y=df.index, colorscale="RdBu_r", zmax=0.15, zmin=-0.15, zsmooth="best", visible=first))
        first = False

    # Create a dictionary of lists (each one having only True value) for every team to ensure only one is visible at a time
    buttons_dict = {}
    for i in range(len(team_list)):
        condition = []
        for j in range(len(team_list)):
            condition.append(i == j)
        buttons_dict.update({team_list[i]: condition})

    # Prepare a button for every team
    buttons = []
    for team in team_list:
        team_entry = dict(
            label=team,
            method="update",
            args=[
                {"visible": buttons_dict[team]},
                {"title.subtitle.text": f"{team}'s excess shot rate per hour: {team_excess_shots_per_hour[team]:5f}. {na_number} empty coordinates were excluded"}
            ]
        )
        buttons.append(team_entry)

    # Plot sizing, appearance
    fig.update_layout(
        width=850,
        height=750,
        autosize=False,
        margin=dict(t=100, b=0, l=0, r=0),
    )

    # Arena layer still doesn't work. Not crucial as I understand it
    """
    rink = Image.open(Path(__file__).resolve().parents[2] / "figures" / "nhl_rink.png")
    rink = rink.rotate(90, expand=True)
    w, h = rink.size
    #print(w, h)
    rink = rink.crop((0, 0, w, (h * 75 / 200)))
    w, h = rink.size
    #print(w, h)
    
    fig.add_layout_image(
            source=rink,
        xref="x", yref="y",
        x=-75, y=42,         
        sizex=175, sizey=84,
        xanchor="left", yanchor="top",
        sizing="stretch", layer="below", opacity=1,
    )
    """

    # Title, button-dependent
    fig.update_layout(
        title=dict(
            text=("Heatmap of shots during the " + str(season)[:4] + " season compared to the league average"), 
            x=0.1, 
            xanchor="left", 
            subtitle=dict(text=f"ANA's excess shot rate per hour: {team_excess_shots_per_hour['ANA']:5f}. {na_number} empty coordinates were excluded")),
        updatemenus=[dict(buttons=buttons, direction="down", x=0.0, y=1.15)])

    # No need to show it to download it
    #fig.show()

    dir_path = Path(__file__).resolve().parents[2] / f"Blog Post Template/_includes"
    fig.write_html(dir_path / f"heatmap{season}.html", include_plotlyjs='cdn', full_html=False)

shot_map_figure(df, 20162017)
shot_map_figure(df, 20172018)
shot_map_figure(df, 20182019)
shot_map_figure(df, 20192020)
shot_map_figure(df, 20202021)
