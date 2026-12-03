"""
Part 6 figures: ROC, goal rate, cumulative goals and reliability diagram for the
best models, all on the same plots, plus a uniform random baseline.

Uses the validation predictions saved by best_shot.py in preds/ (columns y, p).
Run from the repo root: uv run python -m ift6758.models.best_shot_figures
"""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.calibration
import sklearn.metrics

# {legend name: run name in preds/}
models = {
    "HistGradientBoosting (tuned)": "part6-hgb-tuned-20iter",
    "Random Forest (tuned)": "part6-rf-tuned-5iter",
    "MLP": "part6-mlp",
}

# Load predictions (all runs use the same validation shots)
predictions: dict[str, np.ndarray] = {
    name: pd.read_csv(f"preds/{run}.csv")["p"].to_numpy() for name, run in models.items()
}
Y_validate = pd.read_csv(f"preds/{models['MLP']}.csv")["y"].astype(int).to_numpy()
predictions["Uniform Random"] = np.random.default_rng(10).uniform(size=len(Y_validate))

bins = list(range(0, 105, 5))  # percentile bins of width 5: 0, 5, ..., 100


def save(title):
    plt.title(title)
    plt.legend()
    os.makedirs("./figures/ms2/part-6", exist_ok=True)
    plt.savefig("./figures/ms2/part-6/" + title + ".svg")
    plt.savefig("./figures/ms2/part-6/" + title + ".png")
    plt.show()


# 1. ROC curve and AUC
plt.figure()
for name, prediction in predictions.items():
    fpr, tpr, thresholds = sklearn.metrics.roc_curve(y_true=Y_validate, y_score=prediction)
    auc = sklearn.metrics.roc_auc_score(Y_validate, prediction)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linestyle="--" if name == "Uniform Random" else "-")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
save("Part 6 ROC Curve Comparison")

# 2. Goal rate vs shot probability model percentile
plt.figure()
for name, prediction in predictions.items():
    percentiles = pd.Series(prediction).rank(pct=True) * 100
    df = pd.DataFrame({"bin": pd.cut(percentiles, bins=bins, include_lowest=True), "is_goal": Y_validate})
    goal_rate = df.groupby("bin", observed=True)["is_goal"].mean()
    bin_midpoints = [interval.mid for interval in goal_rate.index]
    plt.plot(bin_midpoints, goal_rate.to_numpy() * 100, label=name, linestyle="--" if name == "Uniform Random" else "-")
plt.xlim(100, 0)  # highest-probability shots on the left
plt.xlabel("Shot Probability Model Percentile")
plt.ylabel("Goal Rate (%)")
save("Part 6 Goal Rate Comparison")

# 3. Cumulative proportion of goals vs shot probability model percentile
plt.figure()
for name, prediction in predictions.items():
    percentiles = pd.Series(prediction).rank(pct=True) * 100
    df = pd.DataFrame({"bin": pd.cut(percentiles, bins=bins, include_lowest=True), "is_goal": Y_validate})
    goals_per_bin = df.groupby("bin", observed=True)["is_goal"].sum()[::-1]  # start from the highest percentiles
    cumulative_goal_prop = goals_per_bin.cumsum() / goals_per_bin.sum()
    bin_lower_edges = [100] + [interval.left for interval in goals_per_bin.index]  # curve starts at (100, 0%)
    plt.plot(bin_lower_edges, [0] + list(cumulative_goal_prop.to_numpy() * 100), label=name, linestyle="--" if name == "Uniform Random" else "-")
plt.xlim(100, 0)
plt.ylim(0, 100)
plt.xlabel("Shot Probability Model Percentile")
plt.ylabel("Cumulative Proportion of Goals (%)")
save("Part 6 Cumulative Goals Comparison")

# 4. Reliability diagram
plt.figure()
for name, prediction in predictions.items():
    sklearn.calibration.CalibrationDisplay.from_predictions(
        y_true=Y_validate, y_prob=prediction, n_bins=10, strategy="quantile", name=name,
        ax=plt.gca(), linestyle="--" if name == "Uniform Random" else "-")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
save("Part 6 Reliability Diagram Comparison")