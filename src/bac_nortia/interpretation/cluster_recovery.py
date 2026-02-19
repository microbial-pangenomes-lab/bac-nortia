"""Recover dropped correlated features for top important features."""

from __future__ import annotations

import pandas as pd

from bac_nortia.preprocessing.correlation import CorrelationFilter


def recover_cluster_members(
    shap_importance: pd.DataFrame,
    corr_filter: CorrelationFilter,
    top_n: int = 20,
    strategy: str = "expand",
) -> pd.DataFrame:
    """For each top feature, list all correlated dropped features.

    Args:
        shap_importance: DataFrame from get_shap_importance (feature, mean_abs_shap, rank).
        corr_filter: Fitted CorrelationFilter with cluster info.
        top_n: Number of top features to recover clusters for.
        strategy: How to handle cluster members:
            - "representative": Only return kept features (original behavior).
            - "expand": Include all dropped features, assigning them the SHAP value of their cluster representative.

    Returns:
        DataFrame containing feature importance with cluster information.
        For "representative" strategy: feature, mean_abs_shap, rank, cluster_members, cluster_size
        For "expand" strategy: feature, mean_abs_shap, rank, in_cluster, cluster_representative, was_dropped, original_rank
    """
    if strategy not in ["representative", "expand"]:
        raise ValueError(f"strategy must be 'representative' or 'expand', got '{strategy}'")

    top = shap_importance.head(top_n).copy()

    if strategy == "representative":
        # Original behavior: only kept features with cluster members as string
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

    else:  # strategy == "expand"
        # Create expanded rows including dropped features
        expanded_rows = []

        for idx, row in top.iterrows():
            feat = row["feature"]
            shap_val = row["mean_abs_shap"]
            original_rank = row["rank"]

            # Add the representative (kept) feature
            expanded_rows.append({
                "feature": feat,
                "shap_value": shap_val,
                "rank": None,  # Will be recalculated after expansion
                "in_cluster": True if corr_filter.clusters.get(feat) else False,
                "cluster_representative": feat,
                "was_dropped": False,
                "original_rank": original_rank,
            })

            # Add dropped cluster members with same SHAP value
            members = corr_filter.clusters.get(feat, [])
            for member in members:
                expanded_rows.append({
                    "feature": member,
                    "shap_value": shap_val,  # Inherit SHAP value from representative
                    "rank": None,  # Will be recalculated after expansion
                    "in_cluster": True,
                    "cluster_representative": feat,
                    "was_dropped": True,
                    "original_rank": None,
                })

        # Create DataFrame and recalculate ranks based on original SHAP values
        result_df = pd.DataFrame(expanded_rows)

        # Sort by SHAP value descending and assign new ranks
        result_df = result_df.sort_values("shap_value", ascending=False).reset_index(drop=True)
        result_df["rank"] = result_df.index + 1

        # Reorder columns for readability
        result_df = result_df[[
            "feature", "shap_value", "rank", "in_cluster", "cluster_representative",
            "was_dropped", "original_rank"
        ]]

        return result_df


def extract_top_n_features(
    importance_df: pd.DataFrame,
    n: int,
) -> pd.DataFrame:
    """Extract top N features from importance DataFrame.

    Args:
        importance_df: DataFrame from recover_cluster_members with expanded features.
        n: Number of top features to extract.

    Returns:
        DataFrame with top N features.
    """
    return importance_df.head(n).copy()


def apply_importance_threshold(
    importance_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Filter features above SHAP importance threshold.

    Args:
        importance_df: DataFrame from recover_cluster_members with expanded features.
        threshold: Minimum absolute SHAP value to include feature.

    Returns:
        DataFrame with features above threshold.
    """
    return importance_df[importance_df["shap_value"] >= threshold].copy()


def get_unique_important_features(
    importance_df: pd.DataFrame,
    top_n: int | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Get unique important features filtered by top N and/or threshold.

    Args:
        importance_df: DataFrame from recover_cluster_members with expanded features.
        top_n: Optional, keep only top N features.
        threshold: Optional, keep only features with SHAP >= threshold.
                  If both top_n and threshold are provided, both filters are applied.

    Returns:
        DataFrame with filtered important features.
    """
    result = importance_df.copy()

    if threshold is not None:
        result = apply_importance_threshold(result, threshold)

    if top_n is not None:
        result = extract_top_n_features(result, top_n)

    return result
