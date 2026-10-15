import ift6758.data_collection.data_processing as dp
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from pathlib import Path
from ift6758.data_collection.data_processing import tidy_games

def aggregate_shots(season):
    """
    Aggregates shots over all the passed-in data, over a particular season, for each particular shot type.

    Finding net coordinate:
        The  (0,0) coordinate is the center of the hockey game, with the nets being symmetrical in terms of the origin. 

        The pixel distance in a particular zoom to the CENTER of the ice rink from the left net is 930px (horizontally) (this is at x = 0)

        The pixel distance in the same zoom level between the net at x = unknown and the x = -75 coordinate is 145px

        We now can we use porportions since the image is of the same scale everywhere

        so label x' as the x we don't know and are trying to find (the net x coordinate for the left team), we have

        930/x' = 145/(-75 - x'), solve to get x' ~ -88.85

        By symmetry then, the right-side net is approximately 88.85        

    Args: 
        data_path (string): the path relative to the directory of where the json play-by-play data is
        season (string): the season to limit the scope of the aggregation to

    Returns:
        aggregated_shots (dictionary): a dictionary of key shot_type and values (number of shots, goals)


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

    # SELECT * FROM df where (season column is equal to parameter season) and shot_type, is_goal are columns
    df = df[df["season_id" == season] and ['shot_type', 'is_goal', 'x', 'y', "rinkSide", ]]


    # SELECT shot_type, shot_distance (calculated with x and y coordinates of shot through pythagorean theorem),
    #df_shot_distance = df[[np.sqrt()]] # sqrt( (x_coordinate_shooter - x_coordinate_net)^2 + (y_coordinate_shooter - y_coordinate_net)^2)


def overlay_goals_overtop_number_of_shots(df):
    pass


def distance_of_shot_vs_chance_of_goal(season):
    pass

def goal_percentage_vs_distance_from_net_and_category_of_shot_type():
    pass




def 