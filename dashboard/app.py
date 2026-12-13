"""Customer Intelligence — Streamlit multipage application entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from utils.data import (  # noqa: E402
    VALUE_ORDER,
    check_api_health,
    get_local_pipeline,
    load_retention_intelligence,
)

st.set_page_config(
    page_title="Customer Intelligence",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("selected_customer_id", None)

try:
    df = load_retention_intelligence()
except Exception as exc:
    st.error(
        f"Unable to load retention intelligence dataset: {exc}",
        icon=":material/error:",
    )
    st.stop()

page = st.navigation(
    {
        "Intelligence": [
            st.Page(
                "app_pages/executive_overview.py",
                title="Executive overview",
                icon=":material/dashboard:",
                default=True,
            ),
            st.Page(
                "app_pages/retention_risk.py",
                title="Retention risk",
                icon=":material/warning:",
            ),
            st.Page(
                "app_pages/segment_analytics.py",
                title="Segment analytics",
                icon=":material/donut_large:",
            ),
        ],
        "Inference & ML": [
            st.Page(
                "app_pages/customer_explorer.py",
                title="Customer explorer",
                icon=":material/person_search:",
            ),
            st.Page(
                "app_pages/model_performance.py",
                title="Model performance",
                icon=":material/model_training:",
            ),
        ],
    },
    position="sidebar",
)

with st.sidebar:
    st.subheader("Global filters", anchor=False)
    all_segments = sorted(df["segment_name"].dropna().unique().tolist())
    selected_segments = st.multiselect(
        "Segments",
        options=all_segments,
        default=all_segments,
        key="global_segments",
    )
    selected_values = st.multiselect(
        "Value tiers",
        options=VALUE_ORDER,
        default=VALUE_ORDER,
        key="global_value_tiers",
    )

    filtered_df = df[
        df["segment_name"].isin(selected_segments or all_segments)
        & df["value_tier"].isin(selected_values or VALUE_ORDER)
    ].copy()
    st.session_state["filtered_df"] = filtered_df

    st.caption(f"Showing {len(filtered_df):,} of {len(df):,} customers")

    api_online = check_api_health()
    local_ready = get_local_pipeline() is not None
    if api_online:
        st.success("FastAPI inference: Online", icon=":material/cloud_done:")
    elif local_ready:
        st.info(
            "FastAPI offline — local ML pipeline active",
            icon=":material/memory:",
        )
    else:
        st.warning(
            "Inference engine unavailable — analytics mode only",
            icon=":material/cloud_off:",
        )

st.title(f"{page.icon} {page.title}", anchor=False)
st.caption(
    "Customer segmentation, retention probability scoring, and targeted retention playbooks."
)

page.run()
