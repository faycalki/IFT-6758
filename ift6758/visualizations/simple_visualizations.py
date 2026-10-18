import sys

# So that this looks for the imported modules from two parents up
sys.path.insert(0, "../..")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme()  # Set seaborn defaults for matplotlib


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
    # SQL-way of doing this, I'm more comfortable with this so we'll do it this way
    df = df.query("season_id == @season")[
        ["shot_type", "is_goal", "x", "y", "home_team_side", "team", "home_team"]
    ]

    # Older approach of doing the preceding step
    # df = df.loc[
    # df["season_id"] == season, # Select the rows with this column value
    # ['shot_type', 'is_goal', 'x', 'y', "rinkSide"] # Select the following columns
    # ]

    # Create a series and place it within the net_x column of df
    df["net_x"] = 89  # Right side net

    # Need to consider side
    # df.loc[df["rinkSide"] == "left", "net_x"] = -89 # Left side net

    # Coordinate of left net
    df.loc[
        ((df["team"] == df["home_team"]) & (df["home_team_side"] == "right"))
        | ((df["team"] != df["home_team"]) & (df["home_team_side"] == "left")),
        "net_x",  # Select this column
    ] = -89

    # Create series (aka a 1-dimensional array) and place it into the shot_distance column of df
    df["shot_distance"] = np.sqrt((df["x"] - df["net_x"]) ** 2 + df["y"] ** 2)

    return df


def overlay_goals_overtop_number_of_shots(df, season):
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
    fig = plt.figure(figsize=(12, 5))
    fig.subplots_adjust(bottom=0.2)
    plt.bar(x=shots_per_type.index, height=shots_per_type.values, color="blue", width=1)
    bars_of_goals = plt.bar(
        x=goals_per_type.index, height=goals_per_type.values, color="orange", width=0.75
    )
    plt.bar_label(
        bars_of_goals,
        labels=[f"{gp:.2f}%" for gp in goal_percentage],
        color="#FFFF00",
        padding=3,
    )

    plt.title(
        "Shots vs goals (by shot type) over season %s"
        % (str(season)[0:4] + "-" + str(season)[4:8])
    )
    plt.ylabel("Total Shots / Goals")
    plt.xlabel("Type of Shot")
    plt.legend(title="Percentages indicate goal rate")

    season_str = str(season)[0:4] + "-" + str(season)[4:8]
    plt.savefig(
        "Overlayed_goals_overtop_number_of_shots_season_" + season_str + ".svg",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.show()


def distance_of_shot_vs_chance_of_goal(dfs, seasons):
    """
    For this, we'll use a curve fit to extrapolate to additional data
    Note when the question says every season between 2018-2019 and 2020-2021, I assume it means including the endpoints.
    TODO: add the above answers and this discussion and the svg figure to the blog post
    """
    for index in range(len(dfs)):
        fig, axs = plt.subplots(figsize=(12, 8), layout="constrained")

        df = dfs[index]
        # Two approaches: logistic regression because the values will fall between 0 and 1, and won't require binning, or binning and fitting a curve to the bins.

        x = df["shot_distance"]
        y = df["is_goal"]

        # Logistic Regression
        sns.regplot(x=x, y=y, logistic=True, scatter=False)
        axs.set_title(
            "Shot Distance VS Goal Percentage (Logistic Regression) over season %s"
            % (str(seasons[index])[0:4] + "-" + str(seasons[index])[4:8])
        )
        axs.set_xlabel("Shot Distance")
        axs.set_ylabel("Goal Percentage")

        # Binning (tuple bins, consisting of (distance, is_goal))
        argsort_keys = np.argsort(x)

        bins = []
        bin = []
        bin_size = 500
        count = 0

        for arg_key in argsort_keys:
            if count == bin_size:
                bins.append(bin)
                bin = []
                count = 0
            bin.append((x.iloc[arg_key], y.iloc[arg_key]))
            count += 1

        if bin != []:
            bins.append(bin)

        bin_distances = []
        bin_goal_rates = []
        for bin in bins:
            distances, goals = zip(*bin)

            bin_distances.append(np.mean(distances))
            bin_goal_rates.append(np.mean(goals))

        axs.scatter(
            bin_distances,
            bin_goal_rates,
            c="orange",
            label="Binned Distances with Goal Rates",
        )

        # It makes more sense to overlay the two graphs and use scatter for the bins to provide more information on the means
        # axs[index, 1].set_title("Shot Distance VS Goal Percentage (Through Binning)")
        # axs[index, 1].set_ylabel("Goal Percentage")
        # axs[index, 1 ].set_xlabel("Bins of Shot Distance")
        # fig.supxlabel("Two side by side columns of figures with each row corresponding to the same season: the figures at the left column uses a fitted logistic regression, whilst the figures at the right-side use a binning method of %d bin size to attempt to soften the curve. \n The two columns are presented side by side to showcase how much better logistic regression is for this type of problem." % bin_size)
        fig.subplots_adjust(bottom=0.25)
        fig.supxlabel(
            "Logistical Regression fitted into the shot distance vs goal percentage, with sorted binning of size %d to show how well the logistical regression fits relative\n to the means at every such bin size"
            % bin_size
        )
        plt.savefig(
            "shot_distance_vs_goal_percentage_" + str(seasons[index]) + ".svg",
            bbox_inches="tight",
            pad_inches=0.15,
        )

    plt.show()


def goal_percentage_vs_distance_from_net_and_category_of_shot_type(df, season):
    """
    Let f(d,s) = P(Goal | D = d, S = s), where D is the distance and S is the shot type. This is the relation we need to plot. Empirically, this is hat{f}(D_i,s) = 100 * (total number of goals at a particular interval D_i with shot s)/(total number of shots of type s at a particualr interval D_i)
    TODO: add the above answers and this discussion and the svg figure to the blog post
    """

    # So we need to bin by distance and then grouping by shot type.  let the x axis be the distance (or category of shot, doesn't matter), and y axis the other variable, and the z axis the dependent variable.

    df = df.dropna(subset=["shot_distance", "shot_type", "is_goal"])
    distances = df["shot_distance"]

    # We gotta bin the distances for intervals D_i
    # Binning (each one consists of the shots and their associated data)
    argsort_keys = np.argsort(distances)

    bins = []
    bin = []
    bin_size = 500
    count = 0

    for arg_key in argsort_keys:
        if count == bin_size:
            bins.append(bin)
            bin = []
            count = 0
        bin.append(arg_key)  # store row position
        count += 1

    if bin != []:
        bins.append(bin)

    x = []
    y = []
    z = []

    # We wanna have the bars be based on each unique shot type
    shot_types = sorted(df["shot_type"].unique())

    for bin in bins:
        bin_df = df.iloc[
            bin
        ]  # SELECT the rows from the bin (each row is basically a truple of shot_distance, shot_type, and is_goal, but as columns/features)

        bin_distance_mean = np.mean(bin_df["shot_distance"])

        # Copied from the first question here, this could be refactored perhaps in the future:
        # Counts of shots per type
        shots_per_type = bin_df["shot_type"].value_counts()

        # Counts of goals by shot type
        goals_per_type = bin_df[bin_df["is_goal"] == True]
        goals_per_type = goals_per_type["shot_type"].value_counts()

        # Ensure the ordering of those two series is the same
        goals_per_type = goals_per_type.reindex(shots_per_type.index, fill_value=0)

        # Multiplied with 100 to get a percentage value
        goal_percentage = (goals_per_type / shots_per_type).fillna(0) * 100

        # Assigns the x, y, z for each shot type in this bin
        for shot_type in shots_per_type.index:  # For each index of the counts
            x.append(bin_distance_mean)  # The first component is the mean distance
            y.append(shot_types.index(shot_type))  # Second coordinate is the shot type
            z.append(
                goal_percentage.loc[shot_type]
            )  # Third coordinate is the dependent variable, which is the goal percentage

    # Plots
    fig, axs = plt.subplots(subplot_kw={"projection": "3d"})

    axs.bar3d(x, y, 0, 0.5, 1, z, color="orange")  # (x,y,z,dx,dy,dz)

    axs.set_title(
        "Shot Type & Distance vs Goal Percentage %s"
        % (str(season)[0:4] + "-" + str(season)[4:8])
    )

    axs.set_ylabel("Type of Shot")
    axs.set_xlabel("Distance")
    axs.set_zlabel("Goal Percentage")

    # Change the ticks, in particular, we want to display shot-type names rather than their positions
    axs.set_yticks(range(len(shot_types)))  # How many ticks
    axs.set_yticklabels(shot_types)  # Type of tick

    axs.legend(title="Bar Height (z) indicates goal percentage")

    season_str = str(season)[0:4] + "-" + str(season)[4:8]
    plt.savefig(
        "shot_type_and_shot_distance_vs_goal_percentage_season" + season_str + ".svg",
        bbox_inches="tight",
        pad_inches=0.15,
    )

    plt.show()


data_path = "../data_collection/data/tidy_games.csv"

df = prepare_season_shots(data_path, 20162017)

# Question 1
overlay_goals_overtop_number_of_shots(df, 20162017)


# Question 2
seasons = [20182019, 20192020, 20202021]

# Season 2018-2019
df_2018_2019 = prepare_season_shots(data_path, 20182019)

# Season 2019-2020
df_2019_2020 = prepare_season_shots(data_path, 20192020)

# Season 2020-2021
df_2020_2021 = prepare_season_shots(data_path, 20202021)


distance_of_shot_vs_chance_of_goal([df_2018_2019, df_2019_2020, df_2020_2021], seasons)
goal_percentage_vs_distance_from_net_and_category_of_shot_type(df_2018_2019, 20182019)
