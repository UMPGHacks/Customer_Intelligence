def risk_band(probability: float) -> str:
    if probability >= 0.75:
        return "Low Risk"
    if probability >= 0.50:
        return "Moderate Risk"
    if probability >= 0.25:
        return "High Risk"
    return "Critical Risk"


def value_tier(total_spend: float, thresholds: dict) -> str:
    q1 = thresholds["q1"]
    q2 = thresholds["q2"]
    q3 = thresholds["q3"]

    if total_spend >= q3:
        return "Very High Value"
    if total_spend >= q2:
        return "High Value"
    if total_spend >= q1:
        return "Medium Value"
    return "Low Value"


def recommended_action(
    risk: str,
    value: str,
) -> str:

    if (
        risk == "Critical Risk"
        and value in {"Very High Value", "High Value"}
    ):
        return (
            "Immediate VIP win-back: personal outreach, "
            "exclusive offer, loyalty incentive"
        )

    if (
        risk == "High Risk"
        and value in {"Very High Value", "High Value"}
    ):
        return (
            "Priority retention campaign: personalized "
            "offer + loyalty reward"
        )

    if (
        risk in {"Critical Risk", "High Risk"}
        and value == "Medium Value"
    ):
        return (
            "Targeted reactivation: personalized "
            "recommendation + limited-time offer"
        )

    if risk == "High Risk" and value == "Low Value":
        return "Low-cost reactivation: email/push recommendation"

    if (
        risk == "Moderate Risk"
        and value in {"Very High Value", "High Value"}
    ):
        return "Proactive engagement: loyalty benefits + cross-sell"

    if risk == "Moderate Risk":
        return "Engagement campaign: recommendations and bundles"

    return (
        "Maintain relationship: loyalty, cross-sell "
        "and personalized content"
    )
