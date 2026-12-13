"""Altair visualization builders for the Customer Intelligence dashboard."""

from __future__ import annotations

import altair as alt
import pandas as pd

from utils.data import PRIORITY_ORDER, RISK_COLORS, RISK_ORDER, VALUE_ORDER


def risk_distribution_chart(df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar chart of customer counts and spend by retention risk band."""
    summary = (
        df.groupby("risk_band", dropna=False)
        .agg(
            customers=("Survey ResponseID", "count"),
            total_spend=("total_spend", "sum"),
        )
        .reindex(RISK_ORDER, fill_value=0)
        .reset_index()
    )
    total = max(int(summary["customers"].sum()), 1)
    summary["share"] = summary["customers"] / total

    color_scale = alt.Scale(
        domain=RISK_ORDER,
        range=[RISK_COLORS[r] for r in RISK_ORDER],
    )

    bars = (
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            x=alt.X("customers:Q", title="Customers"),
            y=alt.Y("risk_band:N", sort=RISK_ORDER, title=None),
            color=alt.Color("risk_band:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("risk_band:N", title="Risk band"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
                alt.Tooltip("total_spend:Q", title="Historical spend", format="$,.0f"),
            ],
        )
        .properties(height=240)
    )
    return bars


def risk_value_heatmap(df: pd.DataFrame) -> alt.Chart:
    """Heatmap matrix crossing customer value tier against retention risk band."""
    matrix = (
        df.groupby(["value_tier", "risk_band"])
        .agg(
            customers=("Survey ResponseID", "count"),
            total_spend=("total_spend", "sum"),
        )
        .reset_index()
    )

    base = alt.Chart(matrix).encode(
        x=alt.X("risk_band:N", sort=RISK_ORDER, title="Retention risk"),
        y=alt.Y("value_tier:N", sort=VALUE_ORDER, title="Value tier"),
        tooltip=[
            alt.Tooltip("value_tier:N", title="Value tier"),
            alt.Tooltip("risk_band:N", title="Risk band"),
            alt.Tooltip("customers:Q", title="Customers", format=","),
            alt.Tooltip("total_spend:Q", title="Historical spend", format="$,.0f"),
        ],
    )

    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color(
            "customers:Q",
            title="Customers",
            scale=alt.Scale(range=["#172030", "#1E40AF", "#B45309"]),
        )
    )

    text = base.mark_text(fontWeight="bold").encode(
        text=alt.Text("customers:Q", format=","),
        color=alt.value("#F9FAFB"),
    )

    return (rect + text).properties(height=260)


def retention_histogram(df: pd.DataFrame) -> alt.Chart:
    """Histogram of predicted retention probabilities colored by risk band."""
    chart = (
        alt.Chart(df)
        .mark_bar(opacity=0.88)
        .encode(
            x=alt.X(
                "retention_probability:Q",
                bin=alt.Bin(maxbins=24),
                title="Retention probability",
            ),
            y=alt.Y("count()", title="Customers"),
            color=alt.Color(
                "risk_band:N",
                sort=RISK_ORDER,
                scale=alt.Scale(
                    domain=RISK_ORDER,
                    range=[RISK_COLORS[r] for r in RISK_ORDER],
                ),
                title="Risk band",
            ),
            tooltip=[
                alt.Tooltip("risk_band:N", title="Risk band"),
                alt.Tooltip("count()", title="Customers", format=","),
            ],
        )
        .properties(height=280)
    )
    return chart


def spend_vs_retention_scatter(df: pd.DataFrame, max_points: int = 1200) -> alt.Chart:
    """Interactive scatter plot of customer spend vs retention probability."""
    sample = (
        df.sample(n=max_points, random_state=42)
        if len(df) > max_points
        else df
    )

    chart = (
        alt.Chart(sample)
        .mark_circle(size=55, opacity=0.72)
        .encode(
            x=alt.X("retention_probability:Q", title="Retention probability"),
            y=alt.Y(
                "total_spend:Q",
                title="Total spend ($)",
                scale=alt.Scale(type="symlog"),
            ),
            color=alt.Color(
                "risk_band:N",
                sort=RISK_ORDER,
                scale=alt.Scale(
                    domain=RISK_ORDER,
                    range=[RISK_COLORS[r] for r in RISK_ORDER],
                ),
                title="Risk band",
            ),
            tooltip=[
                alt.Tooltip("Survey ResponseID:N", title="Customer ID"),
                alt.Tooltip("segment_name:N", title="Segment"),
                alt.Tooltip("retention_probability:Q", title="Retention", format=".1%"),
                alt.Tooltip("total_spend:Q", title="Total spend", format="$,.2f"),
                alt.Tooltip("purchase_count:Q", title="Purchases", format=","),
                alt.Tooltip("recency_days:Q", title="Recency (days)", format=","),
            ],
        )
        .interactive()
        .properties(height=320)
    )
    return chart


def priority_breakdown_chart(df: pd.DataFrame) -> alt.Chart:
    """Bar chart showing customers and revenue at risk by retention priority."""
    summary = (
        df.groupby("retention_priority", dropna=False)
        .agg(
            customers=("Survey ResponseID", "count"),
            total_spend=("total_spend", "sum"),
        )
        .reindex(PRIORITY_ORDER, fill_value=0)
        .reset_index()
    )

    priority_colors = ["#F87171", "#FB923C", "#FBBF24", "#9CA3AF"]
    chart = (
        alt.Chart(summary)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("retention_priority:N", sort=PRIORITY_ORDER, title="Retention priority"),
            y=alt.Y("total_spend:Q", title="Historical spend ($)"),
            color=alt.Color(
                "retention_priority:N",
                sort=PRIORITY_ORDER,
                scale=alt.Scale(domain=PRIORITY_ORDER, range=priority_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("retention_priority:N", title="Priority"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
                alt.Tooltip("total_spend:Q", title="Historical spend", format="$,.0f"),
            ],
        )
        .properties(height=280)
    )
    return chart


def segment_comparison_chart(df: pd.DataFrame) -> alt.Chart:
    """Compare average retention probability and customer count across segments."""
    summary = (
        df.groupby("segment_name", dropna=False)
        .agg(
            customers=("Survey ResponseID", "count"),
            avg_retention=("retention_probability", "mean"),
            total_spend=("total_spend", "sum"),
        )
        .reset_index()
        .sort_values("customers", ascending=False)
    )

    chart = (
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            x=alt.X("avg_retention:Q", title="Average retention probability", axis=alt.Axis(format=".0%")),
            y=alt.Y("segment_name:N", sort="-x", title=None),
            color=alt.Color("segment_name:N", legend=None),
            tooltip=[
                alt.Tooltip("segment_name:N", title="Segment"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
                alt.Tooltip("avg_retention:Q", title="Avg retention", format=".1%"),
                alt.Tooltip("total_spend:Q", title="Total spend", format="$,.0f"),
            ],
        )
        .properties(height=240)
    )
    return chart


def model_comparison_chart(comparison_df: pd.DataFrame) -> alt.Chart:
    """Grouped bar chart comparing classification metrics across candidate models."""
    metric_cols = [
        c for c in ["ROC_AUC", "PR_AUC", "Precision", "Recall", "F1", "Accuracy"]
        if c in comparison_df.columns
    ]
    melted = comparison_df.melt(
        id_vars=["Model"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metric:N", sort=metric_cols, title=None),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            xOffset="Model:N",
            color=alt.Color("Model:N", title="Model"),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Score:Q", title="Score", format=".4f"),
            ],
        )
        .properties(height=320)
    )
    return chart
