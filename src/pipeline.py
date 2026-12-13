from .models import SegmentationModel, RetentionModel
from .business_logic import risk_band


class CustomerPipeline:
    def __init__(self):
        self.segmentation = SegmentationModel()
        self.retention = RetentionModel()

    def predict_segment(self, features: dict):
        cluster, segment = self.segmentation.predict(features)

        return {
            "cluster_id": cluster,
            "segment": segment,
        }

    def predict_retention(self, features: dict):
        probability, retained = self.retention.predict(
            features
        )

        risk = risk_band(probability)

        return {
            "retention_probability": round(
                probability, 6
            ),
            "retention_risk": round(
                1 - probability, 6
            ),
            "predicted_retained": retained,
            "predicted_status": (
                "Retained"
                if retained
                else "Disengaged"
            ),
            "risk_level": risk,
        }

    def predict_customer(self, features: dict):
        segment_result = self.predict_segment(features)
        retention_result = self.predict_retention(features)

        spend = float(
            features.get("total_spend", 0)
        )

        # For online inference, value-tier thresholds are
        # supplied by the API from the historical customer base.
        return {
            **segment_result,
            **retention_result,
            "total_spend": spend,
        }
