import logging

import pandas as pd
import requests

logger = logging.getLogger(__name__)


class ServingClient:
    def __init__(self, ip: str = "0.0.0.0", port: int = 5000, features=None):
        self.base_url = f"http://{ip}:{port}"
        logger.info(f"Initializing client; base URL: {self.base_url}")

        if features is None:
            features = ["distance"]
        self.features = features

        # any other potential initialization

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Formats the inputs into an appropriate payload for a POST request, and queries the
        prediction service. Retrieves the response from the server, and processes it back into a
        dataframe that corresponds index-wise to the input dataframe.

        Args:
            X (Dataframe): Input dataframe to submit to the prediction service.
        """
        payload = X.to_json()
        response = requests.post(
            url=self.base_url + "/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        response.raise_for_status()
        df = pd.DataFrame(response.json(), index=X.index)
        return df

    def logs(self) -> str:
        """Get server logs"""
        response = requests.get(url=self.base_url + "/logs")
        response.raise_for_status()
        return response.json()

    def download_registry_model(
        self, workspace: str, model: str, version: str, filename: str
    ) -> str:
        """
        Triggers a "model swap" in the service; the workspace, model, and model version are
        specified and the service looks for this model in the model registry and tries to
        download it.

        See more here:

            https://docs.coreweave.com/products/registry/download_use_artifact

        Args:
            workspace (str): The Wandb workspace
            model (str): The model in the Wandb registry to download
            version (str): The model version to download
        """
        payload = {
            "workspace": workspace,
            "model": model,
            "version": version,
            "filename": filename,
        }
        response = requests.post(
            url=self.base_url + "/download_registry_model", json=payload
        )
        return response.json()
