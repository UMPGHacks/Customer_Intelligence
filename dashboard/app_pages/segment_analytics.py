"""Segment analytics and marketing playbook page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import risk_distribution_chart, spend_vs_retention_scatter
from utils.data import (
    DEFAULT_ACTION_PLAN,
    load_optional_csv,
    load_retention_intelligence,
)

df = st.session_state.get("filtered_df")
if df is None:
    df = load_retention_intelligence()

if df.empty:
    st.warning("No customers match the active sidebar filters.", icon=":material/filter_alt_off:")
    st.stop()

segments = sorted(df["segment_name"].dropna().unique().tolist())

selected_segment = st.segmented_control(
    "Select segment",
    segments,
    default=segments[0],
    key="segment_analytics_picker",
)
if not selected_segment:
    selected_segment = segments[0]

seg_df = df[df["segment_name"] == selected_segment].copy()

with st.container(horizontal=True):
    st.metric(
        "Segment customers",
        f"{len(seg_df):,}",
        f"{len(seg_df) / len(df):.1%} of filtered base",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Average retention",
        f"{seg_df['retention_probability'].mean():.1%}",
        border=True,
    )
    st.metric(
        "Total spend",
        f"${seg_df['total_spend'].sum():,.0f}",
        f"${seg_df['total_spend'].mean():,.0f} avg / customer",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Avg purchase count",
        f"{seg_df['purchase_count'].mean():,.1f}",
        f"{seg_df['recency_days'].median():.0f}d median recency",
        delta_color="off",
        border=True,
    )

col_l, col_r = st.columns(2)

with col_l.container(border=True, height="stretch"):
    st.subheader("Risk mix in segment", anchor=False)
    st.altair_chart(risk_distribution_chart(seg_df))

with col_r.container(border=True, height="stretch"):
    st.subheader("Spend vs retention in segment", anchor=False)
    st.altair_chart(spend_vs_retention_scatter(seg_df, max_points=800))

with st.container(border=True):
    st.subheader("Customer-level action distribution", anchor=False)
    action_summary = (
        seg_df.groupby("recommended_action")
        .agg(
            customers=("Survey ResponseID", "count"),
            total_spend=("total_spend", "sum"),
            avg_retention=("retention_probability", "mean"),
        )
        .sort_values("customers", ascending=False)
        .reset_index()
    )
    st.dataframe(
        action_summary,
        hide_index=True,
        column_config={
            "recommended_action": st.column_config.TextColumn("Recommended action", width="large"),
            "customers": st.column_config.NumberColumn("Customers", format="%,d"),
            "total_spend": st.column_config.NumberColumn("Total spend", format="$%,.0f"),
            "avg_retention": st.column_config.ProgressColumn(
                "Avg retention", min_value=0.0, max_value=1.0, format="%.1f%%"
            ),
        },
    )

with st.container(border=True):
    st.subheader("Strategic segment playbook", anchor=False)
    st.caption("Cluster-level marketing objectives and primary engagement channels.")
    playbook = load_optional_csv("artifacts/segment_action_plan.csv")
    if playbook is None:
        playbook = pd.DataFrame(DEFAULT_ACTION_PLAN)

    st.dataframe(
        playbook,
        hide_index=True,
        column_config={
            "cluster": st.column_config.NumberColumn("Cluster", format="%d"),
            "segment": st.column_config.TextColumn("Segment"),
            "customers": st.column_config.NumberColumn("Customers", format="%,d"),
            "customer_pct": st.column_config.NumberColumn("Share (%)", format="%.2f%%"),
            "priority": st.column_config.TextColumn("Priority"),
            "objective": st.column_config.TextColumn("Objective"),
            "action": st.column_config.TextColumn("Primary action", width="large"),
            "channel": st.column_config.TextColumn("Channel"),
        },
    )
