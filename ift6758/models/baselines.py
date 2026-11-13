"""
Baseline models for Milestone 2, part 3
Author: faycal kilali
"""
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()

# Go up once
sys.path.insert(0, "./ift6758")
import numpy as np
import sklearn
from features.feature_engineering import feature_engineer

import random
import wandb


# Start a new wandb run to track this script.
run = wandb.init(
    # Set the wandb entity where your project will be logged (generally your team name).
    entity="faycal-kilali-university-of-montreal",
    # Set the wandb project where this run will be logged.
    project="IFT6758-2026-B03",
    # Track hyperparameters and run metadata.
    config={
        "dataset": "NHL 2016-2023",
    },
)



raw_train_df, raw_test_df = feature_engineer()
train_df, test_df = raw_train_df.copy(), raw_test_df.copy()

print(train_df.isna().sum()) # Roughly 17 NaNs in distance_from_net and in angle_from_net

"""
We'll produce a few simple models based on distance to net and angle from net features that we had engineered.
"""


# We need to drop or impute the NaNs before training the model, for convenience we'll drop/impute them immediately prior to performing the split
train_df = train_df.dropna()

X_train, X_validate, Y_train, Y_validate = sklearn.model_selection.train_test_split(train_df.iloc[:,:-1], train_df.iloc[:,-1], random_state=40, shuffle=True)

classifier = sklearn.linear_model.LogisticRegression()

# Recall df[df[...]] selects rows, but df[[...]] selects columns as a DF, whilst df[""]... selects a particular column into a series. Sometimes, we need to return dfs even if theey are a series.
classifier.fit(X_train[["distance_from_net"]], Y_train)


print(np.unique(classifier.predict(X_validate[["distance_from_net"]]))) # Observe the classifier classifies anything below 1 to 0

accuracy = sklearn.metrics.accuracy_score(y_true=Y_validate, y_pred=classifier.predict(X_validate[["distance_from_net"]]))
loss = 1 - accuracy
print(f"Accuracy Score of first baseline model: {accuracy}" + "\n")
print("We observe that the model makes all its predictions as 0 (not a goal)! Because shots as goals are relatively rare to shots as non-goals, the accuracy ends up high, even though the model has predicted non-goal in every sample, so in other words we have a class imbalance in the dataset")
    
run.log({"acc": accuracy, "loss": loss})
run.finish()










