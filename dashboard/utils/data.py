"""Data loading, feature engineering, and inference helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.business_logic import recommended_action, value_tier  # noqa: E402
from src.pipeline import CustomerPipeline  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DATA_PATH = os.getenv(
    "RETENTION_INTELLIGENCE_PATH",
    str(REPO_ROOT / "data" / "processed" / "retention_intelligence.csv"),
)

RISK_ORDER = ["Critical Risk", "High Risk", "Moderate Risk", "Low Risk"]
VALUE_ORDER = ["Very High Value", "High Value", "Medium Value", "Low Value"]
PRIORITY_ORDER = ["Critical", "High", "Medium", "Low"]

RISK_COLORS = {
    "Critical Risk": "#F87171",
    "High Risk": "#FB923C",
    "Moderate Risk": "#FBBF24",
    "Low Risk": "#34D399",
}

RISK_BADGE_COLORS = {
    "Critical Risk": "red",
    "High Risk": "orange",
    "Moderate Risk": "yellow",
    "Low Risk": "green",
}

PRIORITY_BADGE_COLORS = {
    "Critical": "red",
    "High": "orange",
    "Medium": "yellow",
    "Low": "gray",
}

# Fallback segment playbook matching artifacts/segment_action_plan.csv
DEFAULT_ACTION_PLAN = [
    {
        "segment": "Champions",
        "priority": "High",
        "objective": "Protect and expand high-value relationships",
        "action": "VIP rewards, early access, loyalty benefits, premium cross-sell",
        "channel": "Loyalty program + personalized email/app",
    },
    {
        "segment": "Loyal / Growth Customers",
        "priority": "High",
        "objective": "Increase purchase frequency and customer value",
        "action": "Bundles, personalized recommendations, loyalty milestones",
        "channel": "Email/app personalization",
    },
    {
        "segment": "Emerging / Low-Engagement",
        "priority": "Medium",
        "objective": "Move customers toward repeat purchasing",
        "action": "Category discovery, starter bundles, targeted incentives",
        "channel": "Email/app/promotion",
    },
    {
        "segment": "Potential Customers",
        "priority": "Medium",
        "objective": "Nurture repeat purchase cadence and category breadth",
        "action": "Targeted onboarding, bundles, and milestone incentives",
        "channel": "Email/app personalization",
    },
    {
        "segment": "At-Risk / Low-Activity",
        "priority": "High",
        "objective": "Recover customers before further inactivity",
        "action": "Time-sensitive reactivation, personalized offer, reminder",
        "channel": "Email/app retargeting",
    },
    {
        "segment": "Dormant / Low-Value",
        "priority": "Low",
        "objective": "Test inexpensive reactivation",
        "action": "Low-cost win-back campaign; suppress if response is poor",
        "channel": "Low-cost automated campaign",
    },
]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


@st.cache_data(ttl="15m", max_entries=4)
def load_retention_intelligence() -> pd.DataFrame:
    """Load the primary retention intelligence dataset."""
    path = _resolve_path(DATA_PATH)
    df = pd.read_csv(path)
    if "Survey ResponseID" in df.columns:
        df["Survey ResponseID"] = df["Survey ResponseID"].astype(str)
    return df


@st.cache_data(ttl="30m", max_entries=12)
def load_optional_csv(relative_path: str) -> pd.DataFrame | None:
    """Load an optional project CSV if present on disk."""
    path = REPO_ROOT / relative_path
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl="30m", max_entries=2)
def load_exact_ml_features() -> pd.DataFrame:
    """Load pre-engineered ML features when local processed datasets exist."""
    frames: list[pd.DataFrame] = []
    for rel in (
        "data/processed/customer_features_ml.csv",
        "data/processed/retention_model_dataset.csv",
    ):
        path = REPO_ROOT / rel
        if path.exists():
            part = pd.read_csv(path)
            if "Survey ResponseID" in part.columns:
                part["Survey ResponseID"] = part["Survey ResponseID"].astype(str)
                part = part.drop_duplicates("Survey ResponseID").set_index(
                    "Survey ResponseID"
                )
                frames.append(part)

    if not frames:
        return pd.DataFrame()

    combined = frames[0]
    for extra in frames[1:]:
        new_cols = [c for c in extra.columns if c not in combined.columns]
        if new_cols:
            combined = combined.join(extra[new_cols], how="outer")
    return combined


@st.cache_resource
def get_local_pipeline() -> CustomerPipeline | None:
    """Load the local joblib ML pipeline as an offline fallback."""
    try:
        return CustomerPipeline()
    except Exception:
        return None


@st.cache_data(ttl="30s", max_entries=2)
def check_api_health(api_url: str = API_URL) -> bool:
    """Check whether the FastAPI inference service is reachable."""
    try:
        response = requests.get(f"{api_url}/health", timeout=2)
        return response.ok
    except requests.RequestException:
        return False


def compute_value_thresholds(df: pd.DataFrame) -> dict[str, float]:
    """Compute historical spend quartile thresholds matching the FastAPI service."""
    q1, q2, q3 = df["total_spend"].quantile([0.25, 0.50, 0.75])
    return {"q1": float(q1), "q2": float(q2), "q3": float(q3)}


def build_inference_features(
    base_features: dict[str, Any],
    df_ref: pd.DataFrame,
    customer_id: str | None = None,
    use_exact_lookup: bool = True,
) -> dict[str, float]:
    """Construct the complete feature payload expected by both ML models."""
    features: dict[str, float] = {}

    if use_exact_lookup and customer_id:
        ml_lookup = load_exact_ml_features()
        if not ml_lookup.empty and customer_id in ml_lookup.index:
            row = ml_lookup.loc[customer_id].to_dict()
            for key, val in row.items():
                if isinstance(val, (int, float, np.number)) and not pd.isna(val):
                    features[key] = float(val)

    for key, val in base_features.items():
        if key == "Survey ResponseID":
            continue
        if isinstance(val, (int, float, np.number)) and not pd.isna(val):
            features.setdefault(key, float(val))

    recency_days = float(features.get("recency_days", 0.0))
    purchase_count = max(float(features.get("purchase_count", 1.0)), 1.0)
    total_spend = max(float(features.get("total_spend", 0.0)), 0.0)
    avg_purchase_value = float(
        features.get("avg_purchase_value", total_spend / purchase_count)
    )
    unique_products = max(float(features.get("unique_products", 1.0)), 1.0)
    unique_categories = max(float(features.get("unique_categories", 1.0)), 1.0)
    customer_lifetime_days = max(
        float(features.get("customer_lifetime_days", 1.0)), 1.0
    )
    active_months = max(float(features.get("active_months", 1.0)), 1.0)
    avg_interval = max(float(features.get("avg_purchase_interval", 0.0)), 0.0)
    median_interval = max(
        float(features.get("median_purchase_interval", avg_interval)), 0.0
    )
    std_interval = max(float(features.get("std_purchase_interval", 0.0)), 0.0)
    max_interval = max(float(features.get("max_purchase_interval", avg_interval)), 0.0)
    purchases_per_month = float(
        features.get("purchases_per_active_month", purchase_count / active_months)
    )
    spend_per_month = float(
        features.get("spend_per_active_month", total_spend / active_months)
    )
    repeat_ratio = float(features.get("repeat_purchase_ratio", 0.0))

    recency = float(features.get("Recency", recency_days))
    active_days = float(
        features.get(
            "active_days",
            min(
                purchase_count,
                max(
                    active_months,
                    round(purchase_count * max(0.2, 1.0 - 0.5 * repeat_ratio)),
                ),
            ),
        )
    )
    interval_cv = float(
        features.get(
            "interval_cv",
            std_interval / avg_interval if avg_interval > 0 else 0.0,
        )
    )
    product_diversity_ratio = float(
        features.get("product_diversity_ratio", unique_products / purchase_count)
    )
    categories_per_purchase = float(
        features.get("categories_per_purchase", unique_categories / purchase_count)
    )
    active_month_ratio = float(
        features.get(
            "active_month_ratio",
            active_months / (customer_lifetime_days / 30.44),
        )
    )
    recency_to_avg_interval = float(
        features.get(
            "recency_to_avg_interval",
            recency / max(avg_interval, 1e-6),
        )
    )

    recency_median = float(df_ref["recency_days"].median()) if "recency_days" in df_ref else 255.0
    freq_median = float(df_ref["purchase_count"].median()) if "purchase_count" in df_ref else 150.0
    spend_month_median = (
        float(df_ref["spend_per_active_month"].median())
        if "spend_per_active_month" in df_ref
        else 95.0
    )

    defaults = {
        "Recency": recency,
        "recency_days": recency_days,
        "purchase_count": purchase_count,
        "total_spend": total_spend,
        "avg_purchase_value": avg_purchase_value,
        "unique_products": unique_products,
        "unique_categories": unique_categories,
        "active_days": active_days,
        "active_months": active_months,
        "customer_lifetime_days": customer_lifetime_days,
        "avg_purchase_interval": avg_interval,
        "median_purchase_interval": median_interval,
        "std_purchase_interval": std_interval,
        "max_purchase_interval": max_interval,
        "interval_cv": interval_cv,
        "purchases_per_active_month": purchases_per_month,
        "spend_per_active_month": spend_per_month,
        "repeat_purchase_ratio": repeat_ratio,
        "product_diversity_ratio": product_diversity_ratio,
        "categories_per_purchase": categories_per_purchase,
        "active_month_ratio": active_month_ratio,
        "recency_to_avg_interval": recency_to_avg_interval,
        "high_recency_flag": 1.0 if recency > recency_median else 0.0,
        "high_frequency_flag": 1.0 if purchase_count >= freq_median else 0.0,
        "high_value_flag": 1.0 if spend_per_month >= spend_month_median else 0.0,
        "multi_category_flag": 1.0 if unique_categories >= 2.0 else 0.0,
        "log_purchase_count": float(np.log1p(purchase_count)),
        "log_total_spend": float(np.log1p(total_spend)),
        "log_avg_purchase_value": float(np.log1p(max(avg_purchase_value, 0.0))),
        "log_unique_products": float(np.log1p(unique_products)),
        "log_unique_categories": float(np.log1p(unique_categories)),
        "log_customer_lifetime_days": float(np.log1p(customer_lifetime_days)),
        "log_active_months": float(np.log1p(active_months)),
        "log_avg_purchase_interval": float(np.log1p(avg_interval)),
        "log_median_purchase_interval": float(np.log1p(median_interval)),
        "log_max_purchase_interval": float(np.log1p(max_interval)),
        "log_purchases_per_active_month": float(np.log1p(max(purchases_per_month, 0.0))),
        "log_spend_per_active_month": float(np.log1p(max(spend_per_month, 0.0))),
    }

    for key, val in defaults.items():
        features.setdefault(key, float(val))

    return features


def score_customer(
    customer_id: str | None,
    features: dict[str, float],
    df_ref: pd.DataFrame,
    prefer_api: bool = True,
) -> tuple[dict[str, Any], str]:
    """Score a customer via FastAPI when available, or fall back to local models."""
    payload = {
        "customer_id": customer_id,
        "features": features,
    }

    if prefer_api:
        try:
            response = requests.post(
                f"{API_URL}/predict/customer",
                json=payload,
                timeout=10,
            )
            response.raise_for_status()
            return response.json(), "FastAPI service"
        except requests.RequestException:
            pass

    pipeline = get_local_pipeline()
    if pipeline is None:
        raise RuntimeError(
            "Both FastAPI service and local ML artifacts are unavailable."
        )

    result = pipeline.predict_customer(features)
    thresholds = compute_value_thresholds(df_ref)
    v_tier = value_tier(result["total_spend"], thresholds)
    action = recommended_action(result["risk_level"], v_tier)

    return (
        {
            "customer_id": customer_id,
            "segment": result["segment"],
            "cluster_id": result["cluster_id"],
            "retention_probability": result["retention_probability"],
            "risk_level": result["risk_level"],
            "value_tier": v_tier,
            "recommended_action": action,
        },
        "Local ML pipeline",
    )


def risk_badge(risk_level: str) -> str:
    """Return a Streamlit inline colored badge string for a risk band."""
    color = RISK_BADGE_COLORS.get(risk_level, "gray")
    return f":{color}-badge[{risk_level}]"


def priority_badge(priority: str) -> str:
    """Return a Streamlit inline colored badge string for a priority level."""
    color = PRIORITY_BADGE_COLORS.get(priority, "gray")
    return f":{color}-badge[{priority}]"
