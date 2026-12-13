"""Retention risk and priority queue page."""

from __future__ import annotations

import streamlit as st

from utils.charts import priority_breakdown_chart, spend_vs_retention_scatter
from utils.data import (
    PRIORITY_ORDER,
    RISK_ORDER,
    VALUE_ORDER,
    load_retention_intelligence,
    priority_badge,
    risk_badge,
)

df = st.session_state.get("filtered_df")
if df is None:
    df = load_retention_intelligence()

if df.empty:
    st.warning("No customers match the active sidebar filters.", icon=":material/filter_alt_off:")
    st.stop()

with st.container(border=True):
    f1, f2 = st.columns(2)
    with f1:
        selected_risks = st.pills(
            "Risk band",
            RISK_ORDER,
            selection_mode="multi",
            default=["Critical Risk", "High Risk"],
            key="risk_queue_bands",
        )
    with f2:
        selected_priorities = st.pills(
            "Retention priority",
            PRIORITY_ORDER,
            selection_mode="multi",
            default=PRIORITY_ORDER,
            key="risk_queue_priorities",
        )

    f3, f4 = st.columns(2)
    with f3:
        selected_values = st.multiselect(
            "Value tier",
            VALUE_ORDER,
            default=VALUE_ORDER,
            key="risk_queue_values",
        )
    with f4:
        min_spend = st.number_input(
            "Minimum historical spend ($)",
            min_value=0.0,
            value=0.0,
            step=100.0,
            key="risk_queue_min_spend",
        )

filtered = df[
    df["risk_band"].isin(selected_risks or RISK_ORDER)
    & df["retention_priority"].isin(selected_priorities or PRIORITY_ORDER)
    & df["value_tier"].isin(selected_values or VALUE_ORDER)
    & (df["total_spend"] >= min_spend)
].sort_values(
    ["priority_score", "total_spend", "retention_risk"],
    ascending=[False, False, False],
)

if filtered.empty:
    st.info("No customers match the selected risk queue filters.", icon=":material/info:")
    st.stop()

with st.container(horizontal=True):
    st.metric("Matching customers", f"{len(filtered):,}", border=True)
    st.metric("Historical spend", f"${filtered['total_spend'].sum():,.0f}", border=True)
    st.metric(
        "Average retention",
        f"{filtered['retention_probability'].mean():.1%}",
        border=True,
    )
    st.metric(
        "Critical priority",
        f"{int((filtered['retention_priority'] == 'Critical').sum()):,}",
        border=True,
    )

chart_left, chart_right = st.columns(2)
with chart_left.container(border=True, height="stretch"):
    st.subheader("Spend vs retention probability", anchor=False)
    st.caption("Sampled up to 1,200 matching customers; hover for details.")
    st.altair_chart(spend_vs_retention_scatter(filtered))

with chart_right.container(border=True, height="stretch"):
    st.subheader("Historical spend by priority", anchor=False)
    st.caption("Total revenue concentration across intervention priority tiers.")
    st.altair_chart(priority_breakdown_chart(filtered))

with st.container(border=True):
    header_col, export_col = st.columns([3, 1], vertical_alignment="center")
    with header_col:
        st.subheader("Actionable retention queue", anchor=False)
        st.caption("Select any row to inspect customer details or launch live scoring.")
    with export_col:
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export queue CSV",
            data=csv_bytes,
            file_name="retention_priority_queue.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    display_cols = [
        c
        for c in [
            "Survey ResponseID",
            "segment_name",
            "retention_probability",
            "risk_band",
            "value_tier",
            "retention_priority",
            "priority_score",
            "total_spend",
            "recency_days",
            "purchase_count",
            "recommended_action",
        ]
        if c in filtered.columns
    ]

    display_df = filtered[display_cols].reset_index(drop=True)
    selection = st.dataframe(
        display_df,
        key="retention_queue_table",
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        column_config={
            "Survey ResponseID": st.column_config.TextColumn("Customer ID", pinned=True),
            "segment_name": st.column_config.TextColumn("Segment"),
            "retention_probability": st.column_config.ProgressColumn(
                "Retention prob.", min_value=0.0, max_value=1.0, format="%.1f%%"
            ),
            "risk_band": st.column_config.TextColumn("Risk band"),
            "value_tier": st.column_config.TextColumn("Value tier"),
            "retention_priority": st.column_config.TextColumn("Priority"),
            "priority_score": st.column_config.NumberColumn("Score", format="%d"),
            "total_spend": st.column_config.NumberColumn("Total spend", format="$%,.2f"),
            "recency_days": st.column_config.NumberColumn("Recency (days)", format="%d"),
            "purchase_count": st.column_config.NumberColumn("Purchases", format="%,d"),
            "recommended_action": st.column_config.TextColumn("Recommended action", width="large"),
        },
    )

selected_rows = selection.selection.rows if selection and selection.selection else []
if selected_rows:
    row = display_df.iloc[selected_rows[0]]
    cid = str(row["Survey ResponseID"])
    with st.container(border=True):
        top_left, top_right = st.columns([3, 1], vertical_alignment="center")
        with top_left:
            st.subheader(f"Selected customer: {cid}", anchor=False)
            st.markdown(
                f"{risk_badge(str(row['risk_band']))}  "
                f"{priority_badge(str(row['retention_priority']))}  "
                f":blue-badge[{row['value_tier']}]"
            )
        with top_right:
            if st.button(
                "Open in explorer",
                type="primary",
                icon=":material/person_search:",
                width="stretch",
            ):
                st.session_state["selected_customer_id"] = cid
                st.switch_page("app_pages/customer_explorer.py")

        st.info(
            f"**Recommended action:** {row['recommended_action']}",
            icon=":material/campaign:",
        )
