import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

df = pd.read_csv(Path(__file__).resolve().parents[1] / "data_collection" / "data" / "tidy_games.csv") 

def shot_map(df, season):
    """Takes a df listing shots and goals specs, and a year. Returns a figure showing a team's shot map compared with the league's average for the year. The figure is interactive so that you can choose a specific team. Variable year needs to be of a form like 20162017, with two concatenated years"""

    # Isolating and counting games
    season_plays = df[df["season_id"] == season]
    game_number = season_plays["game_id"].nunique()
    
    # Report NaNs and remove them. Also remove event under -75 (normalized), which are in the team's defensive zone and
    # do not need to be treated
    na_number = season_plays[season_plays["x_normalized"].isna()].shape[0]
    season_plays = season_plays[season_plays["x_normalized"].notna() & (season_plays["x_normalized"] >= -75)].reset_index(drop=True)

    # Building a league_average df giving the average shot per hour of every coordinate. follows the formula suggested in the assignment
    league_average = pd.DataFrame(0, index=range(-42, 43), columns=range(-75, 101))
    for play in range(len(season_plays)):
        x = season_plays["x_normalized"][play]
        y = season_plays["y_normalized"][play]
        league_average.loc[int(y), int(x)] += 1
    league_average = league_average.div(2 * game_number)


    
    print(league_average)


pd.set_option("display.max_columns", None)
shot_map(df, 20162017)





### EXEMPLE ###
# load dataset
df = pd.read_csv("https://raw.githubusercontent.com/plotly/datasets/master/volcano.csv")

# Create figure
fig = go.Figure()

# Add surface trace
fig.add_trace(go.Heatmap(z=df.values.tolist(), colorscale="Viridis"))

# Update plot sizing
fig.update_layout(
    width=800,
    height=900,
    autosize=False,
    margin=dict(t=100, b=0, l=0, r=0),
)

# Update 3D scene options
fig.update_scenes(
    aspectratio=dict(x=1, y=1, z=0.7),
    aspectmode="manual"
)

# Add dropdowns
button_layer_1_height = 1.08
fig.update_layout(
    updatemenus=[
        dict(
            buttons=list([
                dict(
                    args=["colorscale", "Viridis"],
                    label="Viridis",
                    method="restyle"
                ),
                dict(
                    args=["colorscale", "Cividis"],
                    label="Cividis",
                    method="restyle"
                ),
                dict(
                    args=["colorscale", "Blues"],
                    label="Blues",
                    method="restyle"
                ),
                dict(
                    args=["colorscale", "Greens"],
                    label="Greens",
                    method="restyle"
                ),
            ]),
            direction="down",
            pad={"r": 10, "t": 10},
            showactive=True,
            x=0.1,
            xanchor="left",
            y=button_layer_1_height,
            yanchor="top"
        ),
        dict(
            buttons=list([
                dict(
                    args=["reversescale", False],
                    label="False",
                    method="restyle"
                ),
                dict(
                    args=["reversescale", True],
                    label="True",
                    method="restyle"
                )
            ]),
            direction="down",
            pad={"r": 10, "t": 10},
            showactive=True,
            x=0.37,
            xanchor="left",
            y=button_layer_1_height,
            yanchor="top"
        ),
        dict(
            buttons=list([
                dict(
                    args=[{"contours.showlines": False, "type": "contour"}],
                    label="Hide lines",
                    method="restyle"
                ),
                dict(
                    args=[{"contours.showlines": True, "type": "contour"}],
                    label="Show lines",
                    method="restyle"
                ),
            ]),
            direction="down",
            pad={"r": 10, "t": 10},
            showactive=True,
            x=0.58,
            xanchor="left",
            y=button_layer_1_height,
            yanchor="top"
        ),
    ]
)

fig.update_layout(
    annotations=[
        dict(text="colorscale", x=0, xref="paper", y=1.06, yref="paper",
                             align="left", showarrow=False),
        dict(text="Reverse<br>Colorscale", x=0.25, xref="paper", y=1.07,
                             yref="paper", showarrow=False),
        dict(text="Lines", x=0.54, xref="paper", y=1.06, yref="paper",
                             showarrow=False)
    ])

#fig.show()
#print(df.head(10))