"""Executive overview page."""

from __future__ import annotations

import streamlit as st

from utils.charts import (
    retention_histogram,
    risk_distribution_chart,
    risk_value_heatmap,
    segment_comparison_chart,
)
from utils.data import load_retention_intelligence

df = st.session_state.get("filtered_df")
if df is None:
    df = load_retention_intelligence()

if df.empty:
    st.warning("No customers match the active sidebar filters.", icon=":material/filter_alt_off:")
    st.stop()

total_customers = len(df)
high_risk_mask = df["risk_band"].isin(["Critical Risk", "High Risk"])
high_risk_count = int(high_risk_mask.sum())
high_risk_pct = high_risk_count / total_customers
avg_retention = float(df["retention_probability"].mean())
predicted_retained_pct = float(df["predicted_retained"].mean())
total_spend = float(df["total_spend"].sum())
at_risk_spend = float(df.loc[high_risk_mask, "total_spend"].sum())
at_risk_spend_pct = at_risk_spend / total_spend if total_spend > 0 else 0.0

with st.container(horizontal=True):
    st.metric(
        "Customers in scope",
        f"{total_customers:,}",
        f"{df['segment_name'].nunique()} segments",
        delta_color="off",
        border=True,
    )
    st.metric(
        "High or critical risk",
        f"{high_risk_count:,}",
        f"{high_risk_pct:.1%} of portfolio",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Average retention probability",
        f"{avg_retention:.1%}",
        f"{predicted_retained_pct:.1%} predicted retained",
        delta_color="normal",
        border=True,
    )
    st.metric(
        "Revenue at high/critical risk",
        f"${at_risk_spend:,.0f}",
        f"{at_risk_spend_pct:.1%} of ${total_spend:,.0f} total",
        delta_color="inverse",
        border=True,
    )

col_left, col_right = st.columns(2)

with col_left.container(border=True, height="stretch"):
    st.subheader("Retention risk distribution", anchor=False)
    st.caption("Customer volume across predicted retention risk bands.")
    st.altair_chart(risk_distribution_chart(df))

with col_right.container(border=True, height="stretch"):
    st.subheader("Value tier by retention risk", anchor=False)
    st.caption("Cross-tabulation of historical spend quartiles against retention risk.")
    st.altair_chart(risk_value_heatmap(df))

col_seg, col_hist = st.columns(2)

with col_seg.container(border=True, height="stretch"):
    st.subheader("Average retention by segment", anchor=False)
    st.caption("Behavioral cluster retention performance.")
    st.altair_chart(segment_comparison_chart(df))

with col_hist.container(border=True, height="stretch"):
    st.subheader("Retention probability distribution", anchor=False)
    st.caption("Score density across the customer base.")
    st.altair_chart(retention_histogram(df))

with st.container(border=True):
    st.subheader("Segment portfolio summary", anchor=False)
    segment_summary = (
        df.groupby("segment_name", dropna=False)
        .agg(
            customers=("Survey ResponseID", "count"),
            avg_retention=("retention_probability", "mean"),
            high_risk_share=("risk_band", lambda s: s.isin(["Critical Risk", "High Risk"]).mean()),
            avg_spend=("total_spend", "mean"),
            total_spend=("total_spend", "sum"),
        )
        .sort_values("total_spend", ascending=False)
        .reset_index()
    )

    st.dataframe(
        segment_summary,
        hide_index=True,
        column_config={
            "segment_name": st.column_config.TextColumn("Segment"),
            "customers": st.column_config.NumberColumn("Customers", format="%,d"),
            "avg_retention": st.column_config.ProgressColumn(
                "Avg retention", min_value=0.0, max_value=1.0, format="%.1f%%"
            ),
            "high_risk_share": st.column_config.NumberColumn(
                "High/critical share", format="percent"
            ),
            "avg_spend": st.column_config.NumberColumn("Avg spend", format="$%,.2f"),
            "total_spend": st.column_config.NumberColumn("Total spend", format="$%,.0f"),
        },
    )
