"""Configuration management: YAML loading + CLI merge into NortiaConfig dataclass."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class NortiaConfig:
    """Central configuration for bac-nortia pipeline."""

    # Data paths
    phenotype_path: Optional[str] = None
    phenotype_column: Optional[str] = None
    variant_inputs: list[tuple[str, str]] = field(default_factory=list)  # [(type, path), ...]

    # Preprocessing
    min_af: float = 0.01
    max_af: float = 0.99
    correlation_threshold: float = 0.95
    correlation_chunk_size: int = 1000

    # Data splitting
    test_size: float = 0.2
    val_size: float = 0.1
    random_seed: int | None = None
    # Balance the phenotype classes across splits (binary targets only).
    # Independent of clusters_path, which groups by lineage/ST.
    stratify_split: bool = True

    # Decision threshold (binary tasks)
    # "val_mcc" tunes the cut-off on the validation split, "fixed" keeps decision_threshold
    threshold_strategy: str = "val_mcc"
    decision_threshold: float = 0.5

    # Model
    model: str = "xgboost"
    n_optuna_trials: int = 50
    cv_folds: int = 5
    early_stopping_rounds: int = 50

    # Model-specific hyperparameters
    # Format: {"model_name": {"param_name": value_or_range, ...}}
    # - Fixed value: use that exact value, skip tuning
    # - List/tuple [min, max]: use as Optuna range
    model_hyperparams: Optional[dict] = None

    # TabPFN specific
    tabpfn_max_features: int = 100

    # TabICL specific
    tabicl_max_features: int = 500

    # SHAP
    shap_max_samples: int = 100
    shap_top_n: int = 20

    # Feature importance handling
    # Options: "representative" (only kept features) or "expand" (include dropped cluster members)
    shap_cluster_handling: str = "expand"
    # Optional threshold to filter features by SHAP importance
    shap_importance_threshold: Optional[float] = None
    # Whether to export complete feature importance list (including dropped features)
    export_all_important_features: bool = True

    # Resources
    n_jobs: int = 8
    use_gpu: bool = True

    # Output
    output_dir: str = "results"
    save_model: bool = True


def load_config(yaml_path: Optional[str] = None, cli_overrides: Optional[dict] = None) -> NortiaConfig:
    """Load config from YAML file, then apply CLI overrides.

    Args:
        yaml_path: Path to YAML config file. If None, uses built-in defaults.
        cli_overrides: Dict of CLI argument overrides (None values are skipped).

    Returns:
        Merged NortiaConfig.
    """
    config_dict = {}

    if yaml_path is not None:
        with open(yaml_path) as f:
            config_dict = yaml.safe_load(f) or {}
    else:
        # Try default config location
        default_path = Path(__file__).parent.parent.parent / "config" / "default.yaml"
        if default_path.exists():
            with open(default_path) as f:
                config_dict = yaml.safe_load(f) or {}

    if cli_overrides:
        for key, value in cli_overrides.items():
            if value is not None:
                config_dict[key] = value

    # Extract variant_inputs separately (not a simple scalar)
    variant_inputs = config_dict.pop("variant_inputs", [])

    # Build config, filtering to valid fields
    valid_fields = {f.name for f in NortiaConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
    config = NortiaConfig(**filtered)

    if variant_inputs:
        config.variant_inputs = variant_inputs

    return config
