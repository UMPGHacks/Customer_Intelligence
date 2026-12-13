"""Model performance, threshold trade-offs, and diagnostic artifacts page."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from utils.charts import model_comparison_chart
from utils.data import REPO_ROOT, get_local_pipeline, load_optional_csv

pipeline = get_local_pipeline()
comparison_df = load_optional_csv("data/processed/retention_model_comparison.csv")
threshold_df = load_optional_csv("data/processed/retention_threshold_analysis.csv")
seg_metrics_df = load_optional_csv("data/processed/final_segmentation_metrics.csv")

active_model = pipeline.retention.model_name if pipeline else "HistGradientBoosting"
active_threshold = pipeline.retention.threshold if pipeline else 0.41
n_ret_features = len(pipeline.retention.features) if pipeline else 29
n_seg_features = len(pipeline.segmentation.features) if pipeline else 21

with st.container(horizontal=True):
    st.metric("Production retention model", active_model, border=True)
    st.metric("Decision threshold", f"{active_threshold:.2f}", border=True)
    st.metric("Retention features", str(n_ret_features), border=True)
    st.metric("Segmentation clusters", "K = 5", f"{n_seg_features} features", delta_color="off", border=True)

if comparison_df is not None and not comparison_df.empty:
    with st.container(border=True):
        st.subheader("Retention model benchmark", anchor=False)
        st.caption("Validation performance across candidate classification algorithms.")
        st.altair_chart(model_comparison_chart(comparison_df))
        st.dataframe(
            comparison_df,
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model"),
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
                "ROC_AUC": st.column_config.NumberColumn("ROC AUC", format="%.4f"),
                "PR_AUC": st.column_config.NumberColumn("PR AUC", format="%.4f"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "F1": st.column_config.NumberColumn("F1 score", format="%.4f"),
                "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
            },
        )
else:
    st.info(
        "Model benchmark CSV (`data/processed/retention_model_comparison.csv`) is not bundled in this runtime.",
        icon=":material/info:",
    )

col_thresh, col_seg = st.columns(2)

with col_thresh.container(border=True, height="stretch"):
    st.subheader("Threshold operating point", anchor=False)
    if threshold_df is not None and not threshold_df.empty:
        st.dataframe(
            threshold_df,
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model"),
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "F1": st.column_config.NumberColumn("F1 score", format="%.4f"),
            },
        )
    else:
        st.caption("Threshold analysis CSV not found in this environment.")

with col_seg.container(border=True, height="stretch"):
    st.subheader("Clustering quality (K-Means)", anchor=False)
    if seg_metrics_df is not None and not seg_metrics_df.empty:
        st.dataframe(
            seg_metrics_df,
            hide_index=True,
            column_config={
                "metric": st.column_config.TextColumn("Metric"),
                "value": st.column_config.NumberColumn("Value", format="%.4f"),
            },
        )
    else:
        st.caption("Segmentation metrics CSV not found in this environment.")

diag_exp = st.expander(
    "Evaluation plots & diagnostics",
    icon=":material/insights:",
    on_change="rerun",
)
if diag_exp.open:
    with diag_exp:
        plot_specs = [
            ("ROC curves", REPO_ROOT / "data/processed/retention_roc_curves.png"),
            ("Precision-recall curves", REPO_ROOT / "data/processed/retention_pr_curves.png"),
            ("Confusion matrix", REPO_ROOT / "data/processed/retention_confusion_matrix.png"),
            ("Feature importance", REPO_ROOT / "data/processed/retention_feature_importance.png"),
            ("Segmentation PCA projection", REPO_ROOT / "data/processed/segmentation_pca.png"),
        ]
        available = [(title, p) for title, p in plot_specs if Path(p).exists()]
        if not available:
            st.caption("Diagnostic PNG plots are not present in this runtime.")
        else:
            for idx in range(0, len(available), 2):
                cols = st.columns(2)
                for col, (title, img_path) in zip(cols, available[idx : idx + 2]):
                    with col.container(border=True):
                        st.markdown(f"**{title}**")
                        st.image(str(img_path))
