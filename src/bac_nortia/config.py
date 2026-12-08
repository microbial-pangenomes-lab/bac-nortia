"""Load YAML config and merge CLI overrides into NortiaConfig."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

# Removed config keys and the hint logged when a config still sets them
REMOVED_KEYS = {
    "use_gpu_correlation": "removed in 0.2.0; correlation filtering now follows use_gpu",
}


@dataclass
class NortiaConfig:
    """Pipeline configuration."""

    phenotype_path: Optional[str] = None
    phenotype_column: Optional[str] = None
    variant_inputs: list[tuple[str, str]] = field(default_factory=list)  # [(type, path), ...]

    min_af: float = 0.01
    max_af: float = 0.99
    correlation_threshold: float = 0.95
    correlation_chunk_size: int = 1000

    test_size: float = 0.2
    val_size: float = 0.1
    random_seed: int | None = None
    # balance classes across splits (binary only); independent of clusters_path
    stratify_split: bool = True

    # binary only: "fixed" uses decision_threshold, "val_mcc" tunes it on the validation split
    threshold_strategy: str = "fixed"
    decision_threshold: float = 0.5

    model: str = "catboost"
    n_optuna_trials: int = 50
    cv_folds: int = 5
    # binary tuning score: "mcc", "auc" or "f1"
    tuning_metric: str = "mcc"
    # rounds without validation improvement (XGBoost, LightGBM, CatBoost)
    early_stopping_rounds: int = 50

    # {model: {param: value or [min, max] Optuna range}}
    model_hyperparams: Optional[dict] = None

    tabpfn_max_features: int = 100

    tabicl_max_features: int = 500

    shap_max_samples: int = 100
    # KernelExplainer only (TabPFN, TabICL, TabNet); nsamples = evaluations per row
    shap_background_samples: int = 20
    shap_nsamples: int | str = "auto"
    shap_top_n: int = 20

    # "representative" or "expand" (include dropped cluster members)
    shap_cluster_handling: str = "expand"
    shap_importance_threshold: Optional[float] = None
    export_all_important_features: bool = True

    # readable SHAP labels for panfeed hashes (optional)
    panfeed_kmers: Optional[str] = None  # panfeed kmers_to_hashes.tsv
    panaroo_csv: Optional[str] = None  # panaroo gene_presence_absence.csv
    gff_list: Optional[str] = None  # per-sample GFFs with ##FASTA, one path per line
    reference_strains: Optional[list[str]] = None  # samples giving the reference allele
    label_max_genes: int = 5
    label_phi_gene: float = 0.9
    label_sample_cap: int = 150
    label_min_support: float = 0.7
    # top SHAP features labelled; the aggregated plot sums SHAP over their variant/gene groups
    label_top_n: int = 100

    n_jobs: int = 8
    use_gpu: bool = True

    output_dir: str = "results"
    save_model: bool = True


def load_config(yaml_path: Optional[str] = None, cli_overrides: Optional[dict] = None) -> NortiaConfig:
    """Load YAML config (default.yaml if None) and apply non-None CLI overrides."""
    config_dict = {}
    valid_fields = {f.name for f in NortiaConfig.__dataclass_fields__.values()}

    if yaml_path is None:
        # only in a source checkout; installs fall back to the matching dataclass defaults
        default_path = Path(__file__).parent.parent.parent / "config" / "default.yaml"
        if default_path.exists():
            yaml_path = default_path

    if yaml_path is not None:
        with open(yaml_path) as f:
            config_dict = yaml.safe_load(f) or {}
        _warn_unknown_keys(config_dict, valid_fields, yaml_path)

    if cli_overrides:
        for key, value in cli_overrides.items():
            if value is not None:
                config_dict[key] = value

    variant_inputs = config_dict.pop("variant_inputs", [])

    filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
    config = NortiaConfig(**filtered)

    if variant_inputs:
        config.variant_inputs = variant_inputs

    return config


def _warn_unknown_keys(config_dict: dict, valid_fields: set[str], path) -> None:
    for key in sorted(k for k in config_dict if k not in valid_fields):
        hint = REMOVED_KEYS.get(key, "not a bac-nortia setting (misspelt?)")
        logger.warning("Ignoring config key '%s' in %s: %s", key, path, hint)
