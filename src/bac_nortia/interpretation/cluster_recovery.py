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
    """Attach dropped correlated features to the top_n: "expand" adds them as rows with their representative's SHAP, "representative" as a column."""
    if strategy not in ["representative", "expand"]:
        raise ValueError(f"strategy must be 'representative' or 'expand', got '{strategy}'")

    top = shap_importance.head(top_n).copy()

    if strategy == "representative":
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

    else:
        expanded_rows = []

        for idx, row in top.iterrows():
            feat = row["feature"]
            shap_val = row["mean_abs_shap"]
            original_rank = row["rank"]

            expanded_rows.append({
                "feature": feat,
                "shap_value": shap_val,
                "rank": None,
                "in_cluster": True if corr_filter.clusters.get(feat) else False,
                "cluster_representative": feat,
                "was_dropped": False,
                "original_rank": original_rank,
            })

            # dropped members inherit the representative's SHAP value
            members = corr_filter.clusters.get(feat, [])
            for member in members:
                expanded_rows.append({
                    "feature": member,
                    "shap_value": shap_val,
                    "rank": None,
                    "in_cluster": True,
                    "cluster_representative": feat,
                    "was_dropped": True,
                    "original_rank": None,
                })

        result_df = pd.DataFrame(expanded_rows)

        result_df = result_df.sort_values("shap_value", ascending=False).reset_index(drop=True)
        result_df["rank"] = result_df.index + 1

        result_df = result_df[[
            "feature", "shap_value", "rank", "in_cluster", "cluster_representative",
            "was_dropped", "original_rank"
        ]]

        return result_df


def extract_top_n_features(
    importance_df: pd.DataFrame,
    n: int,
) -> pd.DataFrame:
    """Top n rows of importance_df."""
    return importance_df.head(n).copy()


def apply_importance_threshold(
    importance_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Rows of importance_df with shap_value >= threshold."""
    return importance_df[importance_df["shap_value"] >= threshold].copy()


def get_unique_important_features(
    importance_df: pd.DataFrame,
    top_n: int | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Filter importance_df by threshold, then top_n; either may be None."""
    result = importance_df.copy()

    if threshold is not None:
        result = apply_importance_threshold(result, threshold)

    if top_n is not None:
        result = extract_top_n_features(result, top_n)

    return result
