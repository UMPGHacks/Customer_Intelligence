import joblib
import pandas as pd

from .config import (
    SEGMENTATION_ARTIFACT_PATH,
    RETENTION_MODEL_PATH,
)


class SegmentationModel:
    def __init__(self):
        if not SEGMENTATION_ARTIFACT_PATH.exists():
            raise FileNotFoundError(
                f"Missing segmentation artifact: "
                f"{SEGMENTATION_ARTIFACT_PATH}"
            )

        artifact = joblib.load(SEGMENTATION_ARTIFACT_PATH)

        self.model = artifact["model"]
        self.scaler = artifact["scaler"]
        self.features = artifact["features"]
        self.segment_names = artifact["segment_names"]

    def predict(self, features: dict):
        missing = [
            col for col in self.features
            if col not in features
        ]

        if missing:
            raise ValueError(
                f"Missing segmentation features: {missing}"
            )

        X = pd.DataFrame(
            [[features[col] for col in self.features]],
            columns=self.features,
        )

        X_scaled = self.scaler.transform(X)
        cluster = int(self.model.predict(X_scaled)[0])

        return cluster, self.segment_names.get(
            cluster,
            f"Cluster {cluster}"
        )


class RetentionModel:
    def __init__(self):
        if not RETENTION_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing retention model: "
                f"{RETENTION_MODEL_PATH}"
            )

        artifact = joblib.load(RETENTION_MODEL_PATH)

        self.model = artifact["model"]
        self.features = artifact["features"]
        self.threshold = float(artifact["threshold"])
        self.model_name = artifact.get(
            "model_name",
            "Unknown"
        )

    def predict(self, features: dict):
        missing = [
            col for col in self.features
            if col not in features
        ]

        if missing:
            raise ValueError(
                f"Missing retention features: {missing}"
            )

        X = pd.DataFrame(
            [[features[col] for col in self.features]],
            columns=self.features,
        )

        probability = float(
            self.model.predict_proba(X)[0, 1]
        )

        retained = int(
            probability >= self.threshold
        )

        return probability, retained
