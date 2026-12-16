"""
Author: Faycal Kilali
AI disclosure: implementation guidance, debugging and code review
"""

"""
If you are in the same directory as this file (app.py), you can run run the app using gunicorn:

    $ gunicorn --bind 0.0.0.0:<PORT> app:app

gunicorn can be installed via:

    $ uv add gunicorn
"""


import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from flask import Flask, jsonify, request

LOG_FILE = os.environ.get("FLASK_LOG", "flask.log")

app = Flask(__name__)


# Making some helper methods, note that I saved my Wandb models as npz files rather than sklearn objects, so this will be done slightly differently


def download_model(workspace, model_name, version, filename):
    api = wandb.Api()

    artifact = api.artifact(
        f"{workspace}/{model_name}:{version}",
        type="model",
    )

    artifact_directory = (
        Path("artifacts") / artifact.digest
    )  # artifact.digest prevents loading outdated models when the latest alias changes
    model_path = artifact_directory / filename

    # If the file isn't locally available
    if not model_path.is_file():
        app.logger.info(f"Downloading model: {filename}")
        artifact.download(root=str(artifact_directory))
    else:
        # Otherwise, we have it, so don't re-download it
        app.logger.info(f"Using locally stored model: {filename}")

    return load_model(model_path)


def load_model(model_path):
    """Extracts the components of an .npz file

    Args:
        model_path (_type_): the path to the .npz file

    Returns:
        numpy.ndarray, numpy.ndarray: weights (W) and biases (b)
    """
    with np.load(model_path) as model:
        W = model["weights"]  # More than a single coefficeint
        b = model["bias"]
    return W, b


def predict_proba(X):
    """This performs direct inference strictly for logistic regression

    Args:
        X (pd.Dataframe): data to use for inference
        model (weights, biases): model to inference through

    Returns:
        numpy.ndarray: probabilities
    """
    # Recall logistical regression is sigmoid(affine scoring function) = sigmoid(W^T X + b) = 1/(1 + e^(-{W^TX + b})
    # Actually sci-kit learn uses a different convention for X, it stores it as samples in rows and features in cols, so we need XW^T + b = z instead
    z = X @ W.T + b
    prob = 1 / (1 + np.e ** (-z))
    return prob.ravel()  # Break into a flattened array (because we want our result to be the probabilities, so should match in dimension to the inputs, so should be of shape d)


# Any initialization before the first request (e.g. load model, setup logging handler, etc.)
# goes here: this code runs once, when the app starts.

# TODO: setup basic logging configuration
logging.basicConfig(filename=LOG_FILE, level=logging.INFO)

# TODO: any other initialization before the first request (e.g. load default model)

# Load the default model (as weights and biases)
W, b = download_model(
    workspace="faycal-kilali-university-of-montreal-org/wandb-registry-model",
    model_name="nhl-xg-part3",
    version="latest",
    filename="logistic_distance_from_net.npz",
)

app.logger.info(
    "Default model (logistic regression based on distance from net) is loaded"
)


@app.route("/logs", methods=["GET"])
def logs():
    """Reads data from the log file and returns them as the response"""

    # TODO: read the log file specified and return the data
    with open(LOG_FILE, "r") as log_file:
        response = log_file.read()

    return jsonify(response)


@app.route("/download_registry_model", methods=["POST"])
def download_registry_model():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/download_registry_model

    The Wandb API key should be retrieved from the ${WANDB_API_KEY} environment variable.

    Recommend (but not required) json with the schema:

        {
            workspace: (required),
            model: (required),
            version: (required),
            filename: (required)
            ... (other fields if needed) ...
        }

    """

    # Get POST json data
    json = request.get_json()
    app.logger.info(json)

    # TODO: implement the model swap
    global W, b  # This is actually bad software engineering design to use global variables, but, we aren't asked to make this in proper software engineering fashion

    try:
        filename = json["filename"]

        # Ensure  that we are dealing with a npz file
        if Path(filename).name != filename or not filename.endswith(".npz"):
            raise ValueError("Invalid filename")

        W, b = download_model(
            workspace=json["workspace"],
            model_name=json["model"],
            version=json["version"],
            filename=filename,
        )

        response = f"Model: {filename} loaded from the cloud"
        app.logger.info(response)
        return jsonify(response), 200

    except Exception:
        response = "Model loading failed, so we keep the same model."
        app.logger.exception(response)

        return jsonify(response), 500


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/predict

    Returns predictions
    """
    # Get POST json data
    json = request.get_json()
    app.logger.info(json)

    try:
        X = pd.DataFrame(json).to_numpy()
        response = predict_proba(X).tolist()
        app.logger.info(response)
        return jsonify(response), 200
    except Exception as e:
        app.logger.exception(f"There was an exception: {e}")
        return jsonify(f"there was an exception: {e}"), 400
