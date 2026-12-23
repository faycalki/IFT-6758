# NHL Expected Goals (xG)

How likely is a shot to become a goal? This project answers that for every shot on goal in the NHL. It covers the whole path: collecting play-by-play data from the NHL API, engineering features, training and comparing models, and serving predictions to a web app.

It was built by a [team of four](#team) for IFT6758, a data science course at Université de Montréal.

**Highlights**

- **Data:** 519,122 regular-season shots from 2016-17 to 2022-23 for training and validation, of which 9.7% were goals. The full 2023-24 season was held out as the test set.
- **Best model:** a tuned gradient boosting classifier with a **ROC AUC of 0.767** on the 2023-24 regular season and **0.758** on the playoffs. The logistic regression baseline scored 0.714 and 0.689.
- **What that means on the ice:** the 5% of shots the model rated highest became goals 37% of the time.
- **Deployment:** a Flask prediction API and a Streamlit app, each in its own Docker container, with models pulled from a Weights & Biases registry and build scripts for Google Cloud.

## Results

All models were tested on the 2023-24 season, which was not used for training or tuning.

| Model | Features | AUC, regular season | AUC, playoffs |
|---|---|---:|---:|
| **HistGradientBoosting, tuned** ("Best model" in the figures) | 17 shot and game-context features | **0.767** | **0.758** |
| XGBoost, tuned | 10 selected shot and game-context features | 0.744 | 0.733 |
| TabFM (tabular foundation model) | Same as XGBoost, without shot type | 0.737 | 0.736 |
| Logistic regression | Distance + angle | 0.714 | 0.689 |
| Logistic regression | Distance | 0.689 | 0.661 |
| Logistic regression | Angle | 0.561 | 0.576 |

<p align="center">
  <img src="./figures/ms2/part-8/Part%208%20ROC%20Curve%20-%202023-24%20Regular%20Season.png" alt="ROC curves of the six models on the 2023-24 regular season. The best model has the highest curve, with an AUC of 0.767." width="48%">
  <img src="./figures/ms2/part-8/Part%208%20Goal%20Rate%20-%202023-24%20Regular%20Season.png" alt="Goal rate by model percentile on the 2023-24 regular season. Shots in the best model's top 5% become goals about 37% of the time." width="48%">
</p>

What we found along the way:

- **Accuracy is misleading here.** The first baseline was 90.3% accurate, but only because it never predicted a goal. We compared models on ROC AUC, goal rate by percentile, cumulative goals and calibration instead.
- **Distance matters most, and context adds the rest.** Distance alone gives an AUC of 0.689, and adding the angle brings it to 0.714. Features such as the previous event, rebounds, speed, shot type and strength take the best model to 0.767.
- **The best model's probabilities are close to the observed goal rates**, except for its highest-rated shots, where it slightly overestimates. That matters because expected goals are added up over a game.
- **The foundation model was not worth its cost.** TabFM scored about the same as XGBoost, but took about half an hour to score the test shots, against less than a second.
- **Some of the data is wrong.** Looking into goals scored from "impossible" distances turned up incorrect coordinates in the NHL data, and errors in how our own pipeline inferred which side a team was attacking in overtime.

The full analysis, with every figure, is in the two write-ups: [Milestone 1](./Blog%20Post%20Template/_posts/2026-10-19-milestone-1.md) (data and visualizations) and [Milestone 2](./Blog%20Post%20Template/_posts/2026-11-27-milestone-2.md) (features and models).

## How it works

```mermaid
flowchart LR
    API[NHL API] --> Raw[Raw play-by-play JSON]
    Raw --> Tidy[Tidy shots table]
    Tidy --> Features[Feature engineering]
    Features --> Models[Model training]
    Models --> Registry[(W&B model registry)]
    Registry --> Service[Flask prediction service]
    API --> App[Streamlit app]
    App <--> Service
```

**The app.** Enter a game ID and the Streamlit app fetches the game from the NHL API, sends its shots to the prediction service, and shows each team's expected goals next to the actual score. It also has a shot map with team and period filters, the distribution of shot probabilities, and a breakdown by period. Pinging the same game again only sends the new shots.

**The prediction service.** A Flask API that loads its model from the W&B registry and can switch to another one while running. It serves the logistic regression models, not the gradient boosting model.

| Endpoint | Method | What it does |
|---|---|---|
| `/predict` | POST | Returns a goal probability for each shot |
| `/download_registry_model` | POST | Switches to another registered model, and keeps the current one if that fails |
| `/logs` | GET | Returns the service logs |

**Questions in plain English.** [`nhl_query.py`](./ift6758/llm/nhl_query.py) lets you ask things like "Compare wrist-shot goal percentages for Montréal and Toronto in 2020-21". A local LLM (Qwen3-4B) picks one of our own pandas functions and its arguments, which are validated before anything runs, so no generated code is executed. It answered all 8 of our evaluation questions correctly, including declining one that the data can't answer.

## Repository layout

| Path | Contents |
|---|---|
| [`ift6758/data_collection/`](./ift6758/data_collection) | Download from the NHL API and tidy the shots |
| [`ift6758/features/`](./ift6758/features) | Feature engineering |
| [`ift6758/models/`](./ift6758/models) | Training and test-set evaluation |
| [`ift6758/visualizations/`](./ift6758/visualizations) | Shot charts and team heatmaps |
| [`ift6758/llm/`](./ift6758/llm) | Plain-English queries with Qwen3-4B |
| [`serving/app.py`](./serving/app.py) | Flask prediction service |
| [`streamlit_app.py`](./streamlit_app.py) | Streamlit app |
| [`release/`](./release) | Dockerfiles, Docker Compose and Google Cloud Build scripts |
| [`notebooks/`](./notebooks) | Interactive play-by-play viewer and LLM experiments |
| [`figures/`](./figures) | Figures from both milestones |
| [`Blog Post Template/`](./Blog%20Post%20Template) | Jekyll site with the write-ups |

## Getting started

The project uses [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage Python and its dependencies. From the root of the repository:

    uv sync

### Run the app

The prediction service downloads its models from the team's W&B registry, so you need a W&B API key with access to it.

    export WANDB_API_KEY=<your key>
    uv run gunicorn --chdir serving --bind 127.0.0.1:5000 app:app

Then, in a second terminal:

    uv run streamlit run streamlit_app.py

Open http://localhost:8501, enter a game ID such as `2021020329`, and click **Ping game**. The dashboard shows an error until the first game is loaded.

To run both in Docker instead, build the two images from the root of the repository, then start them:

    docker build -f release/Dockerfile -t ift6758/streamlit:latest .
    docker build -f release/Dockerfile.serving -t ift6758/serving:latest .
    docker compose -f release/docker-compose.yaml up

### Rebuild the dataset and train the best model

The data is not stored in the repository. The download script needs Python 3.12 or newer, unlike the rest of the project, so it runs in its own environment. It makes one request per game, so it takes a while, and it skips games you already have.

    uv run --no-project --python 3.12 --with pandas --with requests python ift6758/data_collection/extract.py

Tidy the raw games into one table of shots:

    WANDB_MODE=disabled uv run python -c "from ift6758.data_collection.data_processing import df; df.to_csv('ift6758/data_collection/data/tidy_games.csv', index=False)"

Train a model (`hgb`, `rf` or `mlp`), with `--tune` to search for hyperparameters. Without `WANDB_MODE=disabled`, the run is logged to the team's W&B project.

    WANDB_MODE=disabled uv run python -m ift6758.models.best_shot --model hgb --tune

### Run the LLM queries

These need extra dependencies, and a GPU is recommended. The first run downloads about 8 GB of weights.

    uv sync --extra llm
    uv run python -m ift6758.llm.qwen

[`notebooks/Question4LLM.ipynb`](./notebooks/Question4LLM.ipynb) has the full example with its evaluation, set up to run on Google Colab.

## Team

Main contributions, based on the commit history:

| | Main contributions |
|---|---|
| [Faycal Kilali](https://github.com/faycalki) | Game ID ranges for the data download, shot visualizations, distance/angle/empty-net features, logistic regression baselines, Flask prediction service |
| [Anthony Nguyen](https://github.com/anthonyng041) | Play-by-play viewer, LLM queries, best model, test-set evaluation, Streamlit app |
| [Manuel Archambault](https://github.com/Kijete) | Data download and tidying, team heatmaps, game-context features, TabFM comparison, live game client |
| [Nirmit Mukeshkumar Rathod](https://github.com/nirmit234) | Game-context features, XGBoost models and feature selection, Docker and Google Cloud deployment, analytics dashboard |
