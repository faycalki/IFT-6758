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

import wandb
import scipy



def wandb_save(classifier, in_columns:list, bias:float, model_number, additional_tag_name, additional_tag_information) -> None:
    model_name = "logistic_" + "_".join(in_columns)
    np.savez(
        f"{model_name}.npz",  
        weights=classifier.coef_,
        bias=classifier.intercept_,
        classes=classifier.classes_,
        features=in_columns 
    )

    run.log_model(path=f"{model_name}.npz", name=model_name)
    run.log({"weights": wandb.Table(data=[classifier.coef_[0].tolist()], 
                                    columns=in_columns), 
             "bias": float(classifier.intercept_[0]),
         #"figure": wandb.Image(plt.gcf()), 
         "Model Number": model_number, additional_tag_name: additional_tag_information})
    

    

# Start a new wandb run to track this script.
run = wandb.init(
    # Set the wandb entity where your project will be logged (generally your team name).
    entity="faycal-kilali-university-of-montreal",
    # Set the wandb project where this run will be logged.
    project="IFT6758-2026-B03",
    # Track hyperparameters and run metadata.
    config={
        "model_type": "baseline",
        "dataset": "NHL 2016-2023",
    },
)



raw_train_df, raw_test_df = feature_engineer()
train_df, test_df = raw_train_df.copy(), raw_test_df.copy()

print(train_df.isna().sum()) # Roughly 17 NaNs in distance_from_net and in angle_from_net

"""
We'll produce a few simple models based on distance to net and angle from net features that we had engineered.
"""

# Part 1, question 3


# We need to drop or impute the NaNs before training the model, for convenience we'll drop/impute them immediately prior to performing the split
train_df = train_df.dropna()

X_train, X_validate, Y_train, Y_validate = sklearn.model_selection.train_test_split(train_df.drop(columns=["is_goal"]), train_df["is_goal"], random_state=40, shuffle=True)

classifier = sklearn.linear_model.LogisticRegression()

# Recall df[df[...]] selects rows, but df[[...]] selects columns as a DF, whilst df[""]... selects a particular column into a series. Sometimes, we need to return dfs even if theey are a series.
classifier.fit(X_train[["distance_from_net"]], Y_train)


#print(np.unique(classifier.predict(X_validate[["distance_from_net"]]))) 

accuracy = sklearn.metrics.accuracy_score(y_true=Y_validate, y_pred=classifier.predict(X_validate[["distance_from_net"]]))
loss = 1 - accuracy
print(f"Accuracy Score of first baseline model: {accuracy}" + "\n")
#print("We observe that the model makes all its predictions as False (not a goal)! Because shots as goals are relatively rare to shots as non-goals, the accuracy ends up high, even though the model has predicted non-goal in every sample, so in other words we have a class imbalance in the dataset")   
run.log({"acc": accuracy, "loss": loss, "baseline_model_number": 1, "interpretation": "this model makes all its predictions as a binary 0, not a probability. Since shots as goals are relatively rare to shots as non-goals, the accuracy ends up being very high. Thus, we have a class imbalance."})


# Part 2, question 3
print(classifier.classes_) # [0, 1], we want the probability of the class '1'
Y_hat = classifier.predict_proba(X_validate[["distance_from_net"]])[:, -1]


# Random Baseline
X = scipy.stats.Uniform(a=0, b=1)
Y_hat_uniform_random = X.sample(shape=(len(Y_validate),), rng=10)
fpr_random, tpr_random, threshold_random = sklearn.metrics.roc_curve(y_true=Y_validate,y_score=Y_hat_uniform_random)
roc_auc_random = sklearn.metrics.auc(fpr_random,tpr_random)
random_roc = sklearn.metrics.RocCurveDisplay(fpr=fpr_random, tpr=tpr_random, roc_auc=roc_auc_random, name="Uniform Distribution Random Classifier")

# ROC
fpr, tpr, thresholds = sklearn.metrics.roc_curve(y_true=Y_validate, y_score=Y_hat)
roc_auc = sklearn.metrics.auc(fpr, tpr)
roc_curve = sklearn.metrics.RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc, name="Logistical Regression Classifier on Distance vs Binary Goals")

# Plot
roc_curve.plot()
random_roc.plot(ax=roc_curve.ax_, curve_kwargs={"linestyle": "--"})

plt.title("ROC Curve Comparison between Uniform Classifier and Logistical Classifier trained on Distance from Net vs Binary Goals")
#run.log({"roc_auc": roc_auc, "random_roc_auc": roc_auc_random, "baseline_model_number": 2, "interpretation": "The model now provides probabilities about the class its predicting, in here we use the ROC curve as the measurement metric. We observe that the curve steadily rises from left to right, with an AUC of 0.69", "figure": wandb.Image(plt.gcf())})
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")



# Metric: Goal prob/(goal prob + not goal prob)
#metric = np.sum(Y_hat)/Y_hat.shape[0] # This wasn't right

# Create the percentiles of each prediction
percentiles = pd.Series(Y_hat) # Create series based on predictions
percentiles = percentiles.rank(pct=True) * 100 # Compute percentiles

# Create the bins and their indices
bins = np.arange(0, 102, 3) # Bins of 3 width
bin_index = pd.cut(percentiles, bins=bins, include_lowest=True)


# Plotting vs the bin's midpoints
df = pd.DataFrame({"bin": bin_index, "is_goal": Y_validate.values})

goal_rate = df.groupby("bin", observed=True)["is_goal"].mean()
bin_midpoints = [interval.mid for interval in goal_rate.index]
plt.figure() # New figure, otherwise this is drawn on top of the ROC axes
plt.plot(bin_midpoints, goal_rate.values*100)
plt.gca().invert_xaxis() # Highest percentiles on the left, as in Fig. 1 of the instructions
plt.xlabel("Shot probability model percentile")
plt.ylabel("Goal rate (%)")
plt.title("Observed goal rate vs predicted probability percentile (clf trained on Distance only)")

#run.log({"figure": wandb.Image(plt.gcf()),  "baseline_model_number": 3, "interpretation": "Observed goal rate as a function of predicted goal probabilities, we observe the curve initially sharply drops then climbs up in a non-steady manner. It is likely that the lower pcentiels represent shots farther from the net (generally), whilst higher pecrcentiles represent the shots closer to the net, since the model was trained on distance to net only."})
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")

plt.show()



# Cumulative Proportion of goals
goals_per_bin=df.groupby("bin", observed=True)["is_goal"].sum() # Sum the goals in each bin
goals_per_bin = goals_per_bin.iloc[::-1] # Start from the highest percentiles, as in Fig. 1 of the instructions
cumsum_goals_per_bin=goals_per_bin.cumsum() # Cumulatively sum over the bins (e.g; as you go through each entry, you add the last entries value to it, unless its an NA)
cumulative_goal_prop = cumsum_goals_per_bin/goals_per_bin.sum() # cumulative goals (of the bins series)/goals per bin (summed over each bin)

bin_lower_edges = [max(interval.left, 0) for interval in goals_per_bin.index]
plt.figure() # New figure, otherwise this is drawn on top of the previous plot
plt.plot([100] + bin_lower_edges, [0] + list(cumulative_goal_prop.values*100))
plt.gca().invert_xaxis()
plt.xlabel("Shot probability model percentile")
plt.ylabel("Cumulative Proportion of goals (%)")
plt.title("Cumulativ Proportion of goals vs predicted probability percentile (clf trained on distance)")

#run.log({"figure": wandb.Image(plt.gcf()),  "baseline_model_number": 4, "interpretation": "Much smoother curve, more steepily increasing as the shot probability model percentile increases, which is good for this type of metric. This means the model decently captures the relationship"})
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")

plt.show()



# Reliability Diagram
disp = sklearn.calibration.CalibrationDisplay.from_predictions(y_true=Y_validate, y_prob=Y_hat, n_bins=10, strategy="quantile")
plt.title("Reliability Diagram of classifier trained on distance vs probability of goal being true")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")

#run.log({"figure": wandb.Image(plt.gcf()),  "baseline_model_number": 5, "interpretation": ""})
plt.show()



# Part 3.3, milestone 2
clf_angle = sklearn.linear_model.LogisticRegression()
clf_angle_and_dist = sklearn.linear_model.LogisticRegression()


clf_angle.fit(X_train[["angle_from_net"]], Y_train)
clf_angle_and_dist.fit(X_train[["distance_from_net", "angle_from_net"]], Y_train)

Y_hat_angle_and_dist = clf_angle_and_dist.predict_proba(X_validate[["distance_from_net", "angle_from_net"]])[:,-1] # Get the true class only
Y_hat_angle = clf_angle.predict_proba(X_validate[["angle_from_net"]])[:,-1] # Scikit expects dfs instead of series

# 4 Models per figure, four figures in total, same as above. Include the random classifier.
# All models have been trained appropriately.
# Now only need to plog the figures and interpret the results

# Lets save time by making some lists
predictions = [Y_hat, Y_hat_angle, Y_hat_angle_and_dist, Y_hat_uniform_random]
names = ["Distance", "Angle", "Distance + Angle", "Uniform Random"]

# ROC stuff
plt.figure()
roc_aucs = []
for name, prediction in zip(names, predictions):
    fpr,tpr,thresholds=sklearn.metrics.roc_curve(y_true=Y_validate,y_score=prediction)
    roc_auc = sklearn.metrics.auc(fpr,tpr)
    roc_aucs.append(roc_auc)
    plt.plot(fpr,tpr,label=f"{name}, AUC = {roc_auc:.3f}",  linestyle="--" if name == "Uniform Random" else ":" if name == "Angle" else "-." if name == "Distance + Angle" else "-")
    

plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC Curve Comparison 4 models")
plt.legend()
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")






# Goal Rate vs Shot Probability Model Percentile
plt.figure()

for name, prediction in zip(names, predictions):
    percentiles = pd.Series(prediction)
    percentiles = percentiles.rank(pct=True) * 100

    bins = np.append(np.arange(0, 100, 3), 100)  
    bin_index = pd.cut(percentiles, bins=bins, include_lowest=True)

    df = pd.DataFrame({"bin": bin_index, "is_goal": Y_validate.values})

    goal_rate = df.groupby("bin", observed=True)["is_goal"].mean()
    bin_midpoints = [interval.mid for interval in goal_rate.index]  # The real bin midpoints

    plt.plot(bin_midpoints, goal_rate.values * 100, label=name, linestyle="--" if name == "Uniform Random" else ":" if name == "Angle" else "-." if name == "Distance + Angle" else "-")

plt.gca().invert_xaxis() # Highest percentiles on the left, as in Fig. 1 of the instructions
plt.xlabel("Shot Probability Model Percentile")
plt.ylabel("Goal Rate (%)")
plt.title("Goal Rate Comparison 4 models")
plt.legend()
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")

plt.show()


# Cumulative Proportion of Goals
plt.figure()

for name, prediction in zip(names, predictions):
    percentiles = pd.Series(prediction)
    percentiles = percentiles.rank(pct=True) * 100

    bin_index = pd.cut(percentiles, bins=bins, include_lowest=True)
    df = pd.DataFrame({"bin": bin_index, "is_goal": Y_validate.values})

    goals_per_bin = df.groupby("bin", observed=True)["is_goal"].sum()
    goals_per_bin = goals_per_bin.iloc[::-1] # Start from the highest percentiles, as in Fig. 1 of the instructions
    cumsum_goals_per_bin = goals_per_bin.cumsum()
    cumulative_goal_prop = cumsum_goals_per_bin / goals_per_bin.sum()

    bin_lower_edges = [max(interval.left, 0) for interval in goals_per_bin.index]

    plt.plot([100] + bin_lower_edges, [0] + list(cumulative_goal_prop.values * 100),
         label=name,
         linestyle="--" if name == "Uniform Random" else ":" if name == "Angle" else "-." if name == "Distance + Angle" else "-")


plt.gca().invert_xaxis()
plt.xlabel("Shot Probability Model Percentile")
plt.ylabel("Cumulative Proportion of Goals (%)")
plt.title("Cumulative Goals Comparison 4 models")
plt.legend()
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")

plt.show()


# Reliability Diagram
plt.figure()

for name, prediction in zip(names, predictions):
    disp = sklearn.calibration.CalibrationDisplay.from_predictions(
        y_true=Y_validate,
        y_prob=prediction,
        n_bins=10,
        strategy="quantile",
        name=name,
        ax=plt.gca(), # plot on same axes (all the curves)
        linestyle="--" if name == "Uniform Random" else ":" if name == "Angle" else "-." if name == "Distance + Angle" else "-"
    )

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.title("Reliability Diagram Comparison 4 models")
plt.legend()
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".svg")
plt.savefig("./figures/ms2/" + plt.gca().get_title()+ ".png")

plt.show()



classifiers = [classifier, clf_angle, clf_angle_and_dist]
model_names = ["Distance", "Angle", "Distance + Angle"]
model_columns = [
    ["distance_from_net"],
    ["angle_from_net"],
    ["distance_from_net", "angle_from_net"]
]


for i, (clf, name, columns) in enumerate(zip(classifiers, model_names, model_columns)):
    if i == 0: # Same run as what we had already initialized, just name it appropriately        
        run.name = "Logistic Regression - Distance"
    else:
        # Generate an entry for each different classifier
        run = wandb.init(
        entity="faycal-kilali-university-of-montreal",
        project="IFT6758-2026-B03",
        name=f"Logistic Regression - {name}",
        config={"model_type": "baseline", "dataset": "NHL 2016-2023", "features": columns})
    run.tags = ("milestone_2", "logistic-regression", name, "baseline")
    
    # Save the paramater file using the function I made
    wandb_save(clf, columns, clf.intercept_[0], i + 1, "features", ", ".join(columns))
    
    # Log it (across the four curves for each figure)
    run.log({
        "roc_auc": roc_aucs[i],
        "random_roc_auc": roc_aucs[3],
        "accuracy": sklearn.metrics.accuracy_score(Y_validate, clf.predict(X_validate[columns])),
        "brier_score": sklearn.metrics.brier_score_loss(Y_validate, predictions[i]),
        "roc_comparison": wandb.Image("./figures/ms2/ROC Curve Comparison 4 models.png"),
        "goal_rate_comparison": wandb.Image("./figures/ms2/Goal Rate Comparison 4 models.png"),
        "cumulative_goals_comparison": wandb.Image("./figures/ms2/Cumulative Goals Comparison 4 models.png"),
        "reliability_comparison": wandb.Image("./figures/ms2/Reliability Diagram Comparison 4 models.png")
    })
    
    model_name = "logistic_" + "_".join(columns)
    try:
        run.link_model(
        path=f"{model_name}.npz",
        name=model_name,
        registered_model_name=f"NHL Goal Prediction - {name}",
        aliases=["baseline"])
    except Exception as err:
        print(f"We ran into an error, but the model was still uploaded. Error info: {err}")
        
    print(f"{name} W&B Link: {run.url}")
    run.finish()
        
print("ROC AUC Results:")
for name, roc_auc in zip(names, roc_aucs):
    print(f"{name}: {roc_auc}")
