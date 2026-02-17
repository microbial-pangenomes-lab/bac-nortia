"""Recover dropped correlated features for top important features."""

from __future__ import annotations

import pandas as pd

from bac_nortia.preprocessing.correlation import CorrelationFilter


def recover_cluster_members(
    shap_importance: pd.DataFrame,
    corr_filter: CorrelationFilter,
    top_n: int = 20,
) -> pd.DataFrame:
    """For each top feature, list all correlated dropped features.

    Args:
        shap_importance: DataFrame from get_shap_importance (feature, mean_abs_shap, rank).
        corr_filter: Fitted CorrelationFilter with cluster info.
        top_n: Number of top features to recover clusters for.

    Returns:
        DataFrame: feature, mean_abs_shap, rank, cluster_members, cluster_size
    """
    top = shap_importance.head(top_n).copy()

    cluster_members_list = []
    cluster_sizes = []

    for _, row in top.iterrows():
        feat = row["feature"]
        members = corr_filter.clusters.get(feat, [])
        member_str = "; ".join(members) if members else ""
        cluster_members_list.append(member_str)
        cluster_sizes.append(len(members))

    top["cluster_members"] = cluster_members_list
    top["cluster_size"] = cluster_sizes

    return top
