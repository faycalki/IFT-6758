from pathlib import Path
import sys
# So that this looks for the imported modules from two parents up
sys.path.insert(0, "../..")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import statsmodels

sns.set_theme() # Set seaborn defaults for matplotlib

def prepare_season_shots(data_path, season):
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
        data_path (string): location of tidied data that Pandas can load into a DF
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

    df = pd.read_csv(data_path)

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
        , "net_x" # Select this column
        ] = -89

# Create series (aka a 1-dimensional array) and place it into the shot_distance column of df
    df["shot_distance"] = np.sqrt( 
        (df["x"] - df["net_x"])**2 + df["y"]**2 
    )


    return df



def overlay_goals_overtop_number_of_shots(df):
    """
    A histogram/bar figure would be appropriate for this task
    
    For season 20162017:
    * the most dangerous type of shot appears to be the deflected at a rate of 19.80% goals.
    * Most common shot is the wrist
    * Reason for shooting this figure is that bar plots are quite good for showing categorical variables (and thus, features), and they are clear for showing the distinction of the conditions on the variables (e.g; whether a shot was a goal or not) through overlaying the bars on each other. Furthemore, there's nothing to fit a curve into for this question, so this remains a decent way to view the differences between the shot types and their goals.
    * TODO: add the above answers and this discussion and the svg figure to the blog post 
    """
    # Counts of shots per type
    shots_per_type = df["shot_type"].value_counts()

    # Counts of goals by shot type
    goals_per_type = df[df["is_goal"] == True]
    goals_per_type = goals_per_type["shot_type"].value_counts()

    # Ensure the ordering of those two series is the same
    goals_per_type = goals_per_type.reindex(shots_per_type.index, fill_value=0)


    # Multiplied with 100 to get a percentage value, we use fillna because there are shot types with zero goals and those don't appear in the filtered df and thus the value_counts() operations omit them, which results in na values appearing in the division
    goal_percentage = (goals_per_type / shots_per_type).fillna(0) * 100 


    """Plotting
    Note: could've done this with histograms as follows
    plt.hist(x=df["shot_type"].dropna(), label="Shots")
    plt.hist(x=df[df["is_goal"] == True]["shot_type"].dropna())
    But I already had done the math above, so we'll use bar plotting
    """

    # Implicit bar figure (overlays goals on top of shots, also shows percentages separately of goals relative to shots)
    fig = plt.figure()
    plt.bar(x=shots_per_type.index, height=shots_per_type.values, color="blue", width=1)
    bars_of_goals = plt.bar(x=goals_per_type.index, height=goals_per_type.values, color="orange", width=0.75)
    plt.bar_label(bars_of_goals, labels=[f"{gp:.2f}%" for gp in goal_percentage], color="#FFFF00", padding=3)
    
    plt.title("Shots vs goals (by shot type) over season")
    plt.ylabel("Total Shots / Goals")
    plt.xlabel("Type of Shot")
    plt.legend(title="Percentages indicate goal rate")
    plt.savefig("Overlayed_goals_overtop_number_of_shots.svg", bbox_inches="tight")
    plt.show()


def distance_of_shot_vs_chance_of_goal(df):
    """
    For this, we'll use a curve fit to extrapolate to additional data
    Note when the question says every season between 2018-2019 and 2020-2021, I assume it means including the endpoints.
    TODO: add the above answers and this discussion and the svg figure to the blog post 
    """
    
    # Two approaches: logistic regression because the values will fall between 0 and 1, and won't require binning, or binning and fitting a curve to the bins.
    
    fig, axs = plt.subplots((1,2))
    
    x = df["shot_distance"]
    y = df["is_goal"]
   
   # Logistic Regression 
    sns.regplot(x=x, y=y, logistic=True, scatter=False, ax=axs[0])
    
    # Binning (tuple bins, consisting of (distance, is_goal))
    argsort_keys = np.argsort(x)
    
    bins = []
    bin_width =  10


    #TODO: Finish the binning
    for arg_key in argsort_keys:
        bins.append()
        
    axs.plot(x=[for i in range(x.shape[0]) / 10: [x[i:i]]], y)

    plt.show()
    
    




def goal_percentage_vs_distance_from_net_and_category_of_shot_type(df):
    """
        * TODO: add the above answers and this discussion and the svg figure to the blog post 
    """
    pass


data_path = "../data_collection/data/tidy_games.csv"

df = prepare_season_shots(data_path, 20162017)
overlay_goals_overtop_number_of_shots(df)
distance_of_shot_vs_chance_of_goal(df)
