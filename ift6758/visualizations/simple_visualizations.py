import ift6758.data_collection.data_processing as dp
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from pathlib import Path
from ift6758.data_collection.data_processing import tidy_games

def prepare_season_shots(season):
    """
    Prepares shots over all the passed-in data, over a particular season, for each particular shot type.

    Finding net coordinate:
        The  (0,0) coordinate is the center of the hockey game, with the nets being symmetrical in terms of the origin. 

        The pixel distance in a particular zoom to the CENTER of the ice rink from the left net is 930px (horizontally) (this is at x = 0)

        The pixel distance in the same zoom level between the net at x = unknown and the x = -75 coordinate is 145px

        We now can we use porportions since the image is of the same scale everywhere

        so label x' as the x we don't know and are trying to find (the net x coordinate for the left team), we have

        930/x' = 145/(-75 - x'), solve to get x' ~ -88.85

        By symmetry then, the right-side net is approximately 88.85        

    Distance to net:
        By the Pythagorean theorem since the euclidean model is a pretty accurate representation of our world sqrt( (x_coordinate_shooter - x_coordinate_net)^2 + (y_coordinate_shooter - y_coordinate_net)^2) we ignore the y net coordinate because its centered at y = 0

    Which shots are aimed towards the left side net? There are 2^2 possible scenarios:

    a. The home team shoots towards the LEFT net
     aa. and their net is in the RIGHT
     ab. their net is in the LEFT
    b. the visiting team shoots towards the LEFT net
        ba. their net is at the RIGHT
        bb. their right is in the LEFT

    However, ab and bb are already accounted for by the NHL's rules -- when such a goal happens, they credit the last opposing team's last player to touch the puck with the goal, so we only have to consider two cases aa and ba.
    
        

    Args: 
        season (string): the season to limit the scope of the aggregation to

    Returns:
        prepared_shots (Pandas DataFrame): season_id, shot_type, is_goal, x, y, home_team_side, team, home_team, net_x, shot_distance


    Q3: Produce a figure comparing the shot types over all teams (i.e. just aggregate all of the shots), 
    in a season of your choosing. Overlay the number of goals overtop the number of shots. 
    What appears to be the most dangerous type of shot (highest goal percentage, not highest goal count)? 
    The most common type of shot? Why did you choose this figure? Add this figure and discussion to your blog post.

    What is the relationship between the distance a shot was taken and the chance it was a goal?
      Produce a figure for each season between 2018-19 to 2020-21 to answer this, 
      and add it to your blog post along with a couple of sentences describing your figure. 
      Has there been much change over the past three seasons? Why did you choose this figure?


      Combine the information from the previous sections to produce a figure that shows the goal percentage
        (100 × # goals / # shots) as a function of both distance from the net, and the category of shot types
          (you can pick a single season of your choice). Briefly discuss your findings; e.g. what might be the most dangerous types of shots?

    """
    df = tidy_games()

    # SELECT shot_type, is_goal, x, y, rinkSide FROM df where (season column is equal to parameter season)
    #SQL-way of doing this, I'm more comfortable with this so we'll do it this way
    df = df.query("season_id == @season")[['shot_type', 'is_goal', 'x', 'y', "home_team_side", "team", "home_team"]]

    # Older approach of doing the preceding step
    #df = df.loc[
        #df["season_id"] == season, # Select the rows with this column value
    #['shot_type', 'is_goal', 'x', 'y', "rinkSide"] # Select the following columns
     #]

    # Create a series and place it within the net_x column of df
    df["net_x"] = 89 # Right side net


    # Need to consider side
    #df.loc[df["rinkSide"] == "left", "net_x"] = -89 # Left side net

    # Coordinate of left net
    df.loc[
        ((df["team"] == df["home_team"]) & (df["home_team_side"] == "right")) |
        ((df["team"] != df["home_team"]) & (df["home_team_side"] == "left"))
        ] = -89

# Create series (aka a 1-dimensional array) and place it into the shot_distance column of df
    df["shot_distance"] = np.sqrt( 
        (df["x"] - df["net_x"])**2 + df["y"]**2 
    )


    return df



def overlay_goals_overtop_number_of_shots(df):
    """
    A histogram figure would likely be appropriate for this task
    """
    # Counts of shots per type
    shots_per_type = df["shot_type"].value_counts()

    # Counts of goals by shot type
    goals_per_type = df[df["is_goal"] == True]
    goals_per_type = goals_per_type["shot_type"].value_counts()

    goal_percentage = (goals_per_type / shots_per_type).fillna(0) * 100 # Multiplied with 100 to get a percentage value, we use fillna because there are shot types with zero goals and those don't appear in the filtered df and thus the value_counts() operations omit them, which results in na values appearing in the division

    # Implicit histogram figure (overlays goals on top of shots, also shows percentages separately of goals relative to shots)
    plt.figure()
    plt.hist(x=shots_per_type, y=goals_per_type)
    plt.title("Shots by type vs goals by same type")
    plt.savefig()
    plt.show()


def distance_of_shot_vs_chance_of_goal(df):
    """
    For this, we'll use a curve fit to extrapolate to additional data
    """
    



def goal_percentage_vs_distance_from_net_and_category_of_shot_type(df):
    """

    """
    pass
