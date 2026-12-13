"""Customer lookup, live ML scoring, and behavioral what-if simulator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data import (
    build_inference_features,
    check_api_health,
    load_retention_intelligence,
    priority_badge,
    risk_badge,
    score_customer,
)

full_df = load_retention_intelligence()
api_online = check_api_health()

mode = st.segmented_control(
    "Explorer mode",
    ["Customer lookup", "What-if simulator"],
    default="Customer lookup",
    key="explorer_mode",
)

if mode == "Customer lookup":
    ordered_df = full_df.sort_values(
        ["priority_score", "total_spend"], ascending=[False, False]
    )
    customer_ids = ordered_df["Survey ResponseID"].tolist()

    preselected = st.session_state.get("selected_customer_id")
    default_index = customer_ids.index(preselected) if preselected in customer_ids else 0

    with st.container(border=True):
        c_select, c_search = st.columns([2, 1])
        with c_select:
            selected_id = st.selectbox(
                "Select customer ID (sorted by priority)",
                options=customer_ids,
                index=default_index,
                key="explorer_customer_select",
            )
        with c_search:
            typed_id = st.text_input(
                "Or jump to exact ID",
                placeholder="e.g. R_2zzG1u6pYDToyGD",
                key="explorer_typed_id",
            ).strip()

    target_id = typed_id if typed_id else selected_id
    match = full_df[full_df["Survey ResponseID"] == target_id]

    if match.empty:
        st.error(
            f"Customer `{target_id}` was not found in the dataset.",
            icon=":material/error:",
        )
        st.stop()

    st.session_state["selected_customer_id"] = target_id
    customer = match.iloc[0].to_dict()

    with st.container(border=True):
        head_l, head_r = st.columns([3, 1], vertical_alignment="center")
        with head_l:
            st.subheader(f"Customer {target_id}", anchor=False)
            st.markdown(
                f"{risk_badge(str(customer.get('risk_band', 'Unknown')))}  "
                f"{priority_badge(str(customer.get('retention_priority', 'Low')))}  "
                f":blue-badge[{customer.get('value_tier', 'Unknown')}]"
            )
        with head_r:
            run_live = st.button(
                "Run live ML scoring",
                type="primary",
                icon=":material/model_training:",
                width="stretch",
            )

        with st.container(horizontal=True):
            st.metric("Segment", str(customer.get("segment_name", "—")), border=True)
            st.metric(
                "Stored retention prob.",
                f"{float(customer.get('retention_probability', 0.0)):.1%}",
                str(customer.get("predicted_status", "—")),
                delta_color="off",
                border=True,
            )
            st.metric(
                "Total spend",
                f"${float(customer.get('total_spend', 0.0)):,.2f}",
                f"{int(customer.get('purchase_count', 0)):,} purchases",
                delta_color="off",
                border=True,
            )
            st.metric(
                "Recency",
                f"{int(customer.get('recency_days', 0))} days",
                f"{int(customer.get('active_months', 0))} active months",
                delta_color="off",
                border=True,
            )

        st.info(
            f"**Recommended action:** {customer.get('recommended_action', '—')}",
            icon=":material/campaign:",
        )

    if run_live:
        with st.spinner("Computing engineered features and scoring..."):
            try:
                features = build_inference_features(
                    customer,
                    full_df,
                    customer_id=target_id,
                    use_exact_lookup=True,
                )
                prediction, engine = score_customer(
                    target_id,
                    features,
                    full_df,
                    prefer_api=api_online,
                )

                with st.container(border=True):
                    st.subheader("Live production ML result", anchor=False)
                    st.caption(f"Scored via: {engine}")

                    with st.container(horizontal=True):
                        st.metric("Predicted segment", prediction["segment"], border=True)
                        st.metric(
                            "Retention probability",
                            f"{prediction['retention_probability']:.1%}",
                            border=True,
                        )
                        st.metric("Risk level", prediction["risk_level"], border=True)
                        st.metric("Value tier", prediction["value_tier"], border=True)

                    st.success(
                        f"**Action recommendation:** {prediction['recommended_action']}",
                        icon=":material/check_circle:",
                    )
            except Exception as exc:
                st.error(f"Live scoring failed: {exc}", icon=":material/error:")

    with st.container(border=True):
        st.subheader("Behavioral profile", anchor=False)
        profile_cols = [
            "recency_days",
            "purchase_count",
            "total_spend",
            "avg_purchase_value",
            "unique_products",
            "unique_categories",
            "customer_lifetime_days",
            "active_months",
            "avg_purchase_interval",
            "median_purchase_interval",
            "std_purchase_interval",
            "max_purchase_interval",
            "purchases_per_active_month",
            "spend_per_active_month",
            "repeat_purchase_ratio",
        ]
        profile_rows = [
            {"Feature": col.replace("_", " ").capitalize(), "Value": float(customer[col])}
            for col in profile_cols
            if col in customer and not pd.isna(customer[col])
        ]
        st.dataframe(
            pd.DataFrame(profile_rows),
            hide_index=True,
            column_config={
                "Feature": st.column_config.TextColumn("Behavioral metric"),
                "Value": st.column_config.NumberColumn("Value", format="%.2f"),
            },
        )

    feat_exp = st.expander(
        "Inspect engineered model input vector",
        icon=":material/data_object:",
        on_change="rerun",
    )
    if feat_exp.open:
        with feat_exp:
            engineered = build_inference_features(
                customer,
                full_df,
                customer_id=target_id,
                use_exact_lookup=True,
            )
            st.dataframe(
                pd.DataFrame(
                    [{"Feature": k, "Value": v} for k, v in engineered.items()]
                ),
                hide_index=True,
            )

else:
    with st.container(border=True):
        st.subheader("Behavioral what-if simulator", anchor=False)
        st.caption(
            "Adjust customer activity metrics to simulate how segmentation and retention risk respond."
        )

        with st.form("what_if_form", border=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                sim_recency = st.slider("Recency (days)", 1, 900, 45)
                sim_purchases = st.number_input("Purchase count", min_value=1, max_value=3000, value=120)
                sim_spend = st.number_input(
                    "Total spend ($)", min_value=10.0, max_value=200000.0, value=3200.0, step=50.0
                )
            with col2:
                sim_products = st.number_input("Unique products", min_value=1, max_value=2500, value=95)
                sim_categories = st.number_input("Unique categories", min_value=1, max_value=500, value=45)
                sim_months = st.slider("Active months", 1, 72, 24)
            with col3:
                sim_lifetime = st.slider("Customer lifetime (days)", 30, 2500, 1200)
                sim_avg_interval = st.number_input(
                    "Avg purchase interval (days)", min_value=0.5, max_value=365.0, value=10.0, step=0.5
                )
                sim_repeat_ratio = st.slider("Repeat purchase ratio", 0.0, 1.0, 0.08, step=0.01)

            submitted = st.form_submit_button(
                "Simulate prediction",
                type="primary",
                icon=":material/science:",
            )

    if submitted:
        sim_input = {
            "recency_days": float(sim_recency),
            "Recency": float(sim_recency),
            "purchase_count": float(sim_purchases),
            "total_spend": float(sim_spend),
            "avg_purchase_value": float(sim_spend) / max(float(sim_purchases), 1.0),
            "unique_products": float(sim_products),
            "unique_categories": float(sim_categories),
            "active_months": float(sim_months),
            "customer_lifetime_days": float(sim_lifetime),
            "avg_purchase_interval": float(sim_avg_interval),
            "median_purchase_interval": float(sim_avg_interval) * 0.8,
            "std_purchase_interval": float(sim_avg_interval) * 0.9,
            "max_purchase_interval": float(sim_avg_interval) * 4.0,
            "purchases_per_active_month": float(sim_purchases) / max(float(sim_months), 1.0),
            "spend_per_active_month": float(sim_spend) / max(float(sim_months), 1.0),
            "repeat_purchase_ratio": float(sim_repeat_ratio),
        }

        try:
            features = build_inference_features(
                sim_input,
                full_df,
                customer_id=None,
                use_exact_lookup=False,
            )
            prediction, engine = score_customer(
                "SIMULATED_CUSTOMER",
                features,
                full_df,
                prefer_api=api_online,
            )

            with st.container(border=True):
                st.subheader("Simulation result", anchor=False)
                st.caption(f"Scored via: {engine}")

                with st.container(horizontal=True):
                    st.metric("Predicted segment", prediction["segment"], border=True)
                    st.metric(
                        "Retention probability",
                        f"{prediction['retention_probability']:.1%}",
                        border=True,
                    )
                    st.metric("Risk level", prediction["risk_level"], border=True)
                    st.metric("Value tier", prediction["value_tier"], border=True)

                st.info(
                    f"**Recommended action:** {prediction['recommended_action']}",
                    icon=":material/campaign:",
                )
        except Exception as exc:
            st.error(f"Simulation failed: {exc}", icon=":material/error:")
