"""
Any and all figures should be observed and discussed in the blog post.
Author: Faycal Kilali
AI Disclosure: ChatGPT (assistance with some concepts/general assistance and diagnosis of failure to compile)
"""
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()

# Go up once
sys.path.insert(0, "./ift6758")
DATA_PATH = "./ift6758/data_collection/data/tidy_games.csv"


def select_columns(in_df, columns):
    """Selects the columns within the passed in columns parameter, which is expected to be a list."""
    return in_df[columns]

def split_data_by_session_id(df:pd.Dataframe, upper_boundary_session_id):
    bounded_from_above_df = df[df["season_id"] % 10000 <= upper_boundary_session_id]
    bounded_from_below_df = df[df["season_id"] % 10000 > upper_boundary_session_id]
    return bounded_from_above_df, bounded_from_below_df

def filter_by_event_types(in_df, event_types):
    return in_df[in_df["event_type"].isin(event_types)]

def distance_from_net(in_df):
    # Create a series and place it within the net_x column of df
    in_df["net_x"] = 89  # Right side net

    # Coordinate of left net
    in_df.loc[
        ((in_df["team"] == in_df["home_team"]) & (in_df["home_team_side"] == "right"))
        | ((in_df["team"] != in_df["home_team"]) & (in_df["home_team_side"] == "left")),
        "net_x",  # Select this column
    ] = -89

    # Create series (aka a 1-dimensional array) and place it into the shot_distance column of df
    in_df["distance_from_net"] = np.sqrt((in_df["x"] - in_df["net_x"]) ** 2 + in_df["y"] ** 2)

    return in_df

def angle_from_net(in_df):
    delta_x = (in_df["net_x"] - in_df["x"]) * np.sign(in_df["net_x"]) # account for direction of net
    in_df["angle_from_net"] = np.arctan2(np.abs(in_df["y"]), delta_x)
    in_df["angle_from_net"] = np.degrees(in_df["angle_from_net"]) # Convert to degrees
    return in_df

# Human-readable axis labels (with units) for the engineered features
AXIS_LABELS = {
    "distance_from_net": "Distance from net (ft)",
    "angle_from_net": "Angle from net (degrees)",
}

def plot_histogram(in_df, feature_to_count, bin_feature, y_label="Number of shots", true_label=None, false_label=None):
    fig = plt.figure()
    bins = np.histogram_bin_edges(in_df[bin_feature].dropna(), bins=20)
    feature_to_count_wrt_bin_feature_true = in_df.loc[in_df[feature_to_count] == 1, bin_feature]
    feature_to_count_wrt_bin_feature_false = in_df.loc[in_df[feature_to_count] == 0, bin_feature]

    plt.hist(x=feature_to_count_wrt_bin_feature_true, color="green", label=true_label or f"{feature_to_count} is true", stacked=False, alpha=0.5, histtype="step", linewidth=3, bins=bins)
    plt.hist(x=feature_to_count_wrt_bin_feature_false, color="red", label=false_label or f"{feature_to_count} is false", stacked=False, alpha=0.5, histtype="step", linewidth=3, bins=bins)

    # Log scale: the two groups differ by an order of magnitude and the long-distance / high-angle tails are otherwise invisible
    plt.yscale("log")
    plt.xlabel(AXIS_LABELS.get(bin_feature, bin_feature))
    plt.ylabel(f"{y_label} (log scale)")
    plt.title(f"{feature_to_count} by {bin_feature} bins")
    plt.legend()
    plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")

    plt.show()

def plot_2d_hist(in_df, bin_horizontal, bin_vertical):
    fig = plt.figure()

    dropped_na = in_df.dropna(subset=[bin_horizontal, bin_vertical])

    plt.hist2d(data=dropped_na, x=bin_horizontal, y=bin_vertical)
    
    plt.xlabel(AXIS_LABELS.get(bin_horizontal, bin_horizontal))
    plt.ylabel(AXIS_LABELS.get(bin_vertical, bin_vertical))
    plt.title(f"Shot counts by {bin_horizontal} and {bin_vertical} bins")
    plt.colorbar(label="Number of shots")
    plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")

    plt.show()

def feature_engineer() -> tuple[pd.DataFrame, pd.Dataframe]:
    df = pd.read_csv(DATA_PATH) # 2016-2024

    # Training set (break up to validation as well)
    train_df_raw, test_df_raw = split_data_by_session_id(df, 2023)

    # Training/validation data is the 2016/17 - 2022/23 regular season only (game_type 2); playoffs (game_type 3) are excluded
    train_df_raw = train_df_raw[train_df_raw["game_type"] == 2]

    # We'll make copies so we don't edit the original raw dfs
    train_df = train_df_raw.copy()
    test_df = test_df_raw.copy()

    train_df = distance_from_net(train_df)
    train_df = angle_from_net(train_df)

    # Milestone 2.2.3
    train_df[(train_df["empty_net"] == False) & (train_df["is_goal"] == True) & (train_df["distance_from_net"] > 90)].head(3).to_csv("./ift6758/data_collection/data/candidates.csv")


    train_df = filter_by_event_types(train_df, ["shot-on-goal", "goal"])
    train_df = select_columns(train_df, ["distance_from_net", "angle_from_net", "is_goal", "empty_net"])
    return train_df, test_df


def plot_the_histograms_part2_and_part3():
    
    train_df, test_df = feature_engineer()

    # Histograms
    plot_histogram(train_df, "is_goal", "distance_from_net", true_label="Goals", false_label="No goals")
    plot_histogram(train_df, "is_goal", "angle_from_net", true_label="Goals", false_label="No goals")


    plot_2d_hist(train_df, "distance_from_net", "angle_from_net")

    # 3. of Milestone 2
    # Lets do the plots for 3. in milestone 2.

    # Note: the amount of samples of high angles are very low (that have goals and or no goals), thus we see a trend that's mostly due to a low amount of data
    for bin_feature in["distance_from_net","angle_from_net",]:
        dropped_na_df = train_df.dropna(subset=["is_goal", bin_feature])
        bins = pd.cut(dropped_na_df[bin_feature], bins=20) # Technically intervals are returned, but its a bit more nuanced
        goal_rate = dropped_na_df.groupby(bins, observed=True)["is_goal"].mean()
        centers_of_bins=[interval.mid for interval in goal_rate.index]
        plt.figure()
        plt.plot(centers_of_bins, goal_rate.values, marker="x")
        plt.xlabel(AXIS_LABELS.get(bin_feature, bin_feature))
        plt.ylabel("Goal rate (#goals / #shots)")
        plt.title(f"goal rates by {bin_feature} bins")
        plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
        plt.show()
        
        # Milestone 2, part 3
    dropped_na_df = train_df.dropna(subset=["is_goal", "empty_net", "distance_from_net"])
    dropped_na_df = dropped_na_df[dropped_na_df["is_goal"] == True]
    plot_histogram(dropped_na_df, "empty_net", "distance_from_net", y_label="Number of goals", true_label="Empty net", false_label="Non-empty net")


if __name__ == "__main__":
    plot_the_histograms_part2_and_part3()





    





