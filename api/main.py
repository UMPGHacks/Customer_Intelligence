from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import RETENTION_INTELLIGENCE_PATH
from src.pipeline import CustomerPipeline
from src.business_logic import (
    value_tier,
    recommended_action,
)


app = FastAPI(
    title="Customer Segmentation & Retention API",
    version="1.0.0",
    description=(
        "Production ML API for customer segmentation, "
        "retention prediction, risk scoring and actions."
    ),
)

_pipeline = None
_customer_data = None
_value_thresholds = None


class PredictionRequest(BaseModel):
    customer_id: str | None = None
    features: dict[str, Any] = Field(
        default_factory=dict
    )


def get_pipeline():
    global _pipeline

    if _pipeline is None:
        _pipeline = CustomerPipeline()

    return _pipeline


def get_customer_data():
    global _customer_data

    if _customer_data is None:
        if not RETENTION_INTELLIGENCE_PATH.exists():
            raise FileNotFoundError(
                f"Customer intelligence file not found: "
                f"{RETENTION_INTELLIGENCE_PATH}"
            )

        _customer_data = pd.read_csv(
            RETENTION_INTELLIGENCE_PATH
        )

    return _customer_data


def get_value_thresholds():
    global _value_thresholds

    if _value_thresholds is None:
        df = get_customer_data()

        if "total_spend" not in df.columns:
            raise ValueError(
                "retention_intelligence.csv must contain "
                "'total_spend'."
            )

        q1, q2, q3 = df["total_spend"].quantile(
            [0.25, 0.50, 0.75]
        )

        _value_thresholds = {
            "q1": float(q1),
            "q2": float(q2),
            "q3": float(q3),
        }

    return _value_thresholds


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "customer-ml-api",
        "version": "1.0.0",
    }


@app.post("/predict/segment")
def predict_segment(request: PredictionRequest):
    try:
        result = get_pipeline().predict_segment(
            request.features
        )

        return {
            "customer_id": request.customer_id,
            **result,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


@app.post("/predict/retention")
def predict_retention(request: PredictionRequest):
    try:
        result = get_pipeline().predict_retention(
            request.features
        )

        return {
            "customer_id": request.customer_id,
            **result,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


@app.post("/predict/customer")
def predict_customer(request: PredictionRequest):
    try:
        result = get_pipeline().predict_customer(
            request.features
        )

        thresholds = get_value_thresholds()

        value = value_tier(
            result["total_spend"],
            thresholds,
        )

        action = recommended_action(
            result["risk_level"],
            value,
        )

        return {
            "customer_id": request.customer_id,
            "segment": result["segment"],
            "cluster_id": result["cluster_id"],
            "retention_probability": result[
                "retention_probability"
            ],
            "risk_level": result["risk_level"],
            "value_tier": value,
            "recommended_action": action,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


@app.get("/customer/{customer_id}")
def get_customer(customer_id: str):
    try:
        df = get_customer_data()

        if "Survey ResponseID" not in df.columns:
            raise ValueError(
                "Customer intelligence file does not contain "
                "'Survey ResponseID'."
            )

        matches = df[
            df["Survey ResponseID"].astype(str)
            == str(customer_id)
        ]

        if matches.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Customer '{customer_id}' not found.",
            )

        row = matches.iloc[0].replace(
            {np.nan: None}
        )

        return row.to_dict()

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )
