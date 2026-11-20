"""Command-line interface for bac-nortia."""

from __future__ import annotations

import argparse
import sys


class _Explicit(argparse.Action):
    """Track explicitly-provided arguments."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit", set())
        explicit.add(self.dest)
        namespace._explicit = explicit


class _ExplicitBool(argparse.Action):
    """BooleanOptionalAction that tracks explicit usage."""

    def __init__(self, option_strings, dest, default=None, **kwargs):
        _option_strings = []
        for s in option_strings:
            _option_strings.append(s)
            if s.startswith("--"):
                _option_strings.append(f"--no-{s[2:]}")
        kwargs["nargs"] = 0
        super().__init__(_option_strings, dest, default=default, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, not option_string.startswith("--no-"))
        explicit = getattr(namespace, "_explicit", set())
        explicit.add(self.dest)
        namespace._explicit = explicit


def parse_variant(value: str) -> tuple[str, str]:
    """Parse TYPE:PATH variant specification."""
    valid_types = {"rtab", "vcf", "panfeed", "burden"}
    if ":" not in value:
        raise argparse.ArgumentTypeError(
            f"Variant must be TYPE:PATH, got '{value}'. Valid types: {', '.join(sorted(valid_types))}"
        )
    vtype, path = value.split(":", 1)
    if vtype not in valid_types:
        raise argparse.ArgumentTypeError(
            f"Unknown variant type '{vtype}'. Valid types: {', '.join(sorted(valid_types))}"
        )
    return (vtype, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bac-nortia",
        description="ML for bacterial phenotype prediction from microbial genetic variants",
    )
    sub = parser.add_subparsers(dest="command")

    train = sub.add_parser("train", help="Train a model for phenotype prediction")

    # Required
    train.add_argument("--phenotype", required=True, help="Path to phenotype TSV file")
    train.add_argument(
        "--variant", type=parse_variant, action="append", dest="variants",
        required=True, help="Variant input as TYPE:PATH (repeatable). Types: rtab, vcf, panfeed, burden",
    )

    # Optional data
    train.add_argument("--phenotype-column", default=None, help="Phenotype column name (default: last column)")
    train.add_argument("--regions", default=None, help="Regions TSV for burden analysis")
    train.add_argument("--config", default=None, help="Path to YAML config file")
    train.add_argument("--save-variants", action="store_true", help="Save filtered variants file and load it on subsequent runs skipping the filtering")
    train.add_argument("--clusters", default=None, 
                       help="Path to clusters file for grouped splitting by lineage/ST. Format: TSV with Sample and Cluster columns. Ensures samples from same cluster don't overlap across splits. Independent of --stratify-split")
    train.add_argument("--stratify-split", default=True, action=_ExplicitBool,
                       help="Balance the phenotype classes across train/val/test (binary targets only). "
                            "Independent of --clusters: use both to get a split that is grouped by lineage "
                            "and balanced by class (default: enabled)")
    train.add_argument("--float-rtab", action="store_true", help="Accepts a variant file with float values")

    # Preprocessing overrides
    train.add_argument("--min-af", type=float, default=0.01, action=_Explicit)
    train.add_argument("--max-af", type=float, default=0.99, action=_Explicit)
    train.add_argument("--correlation-threshold", type=float, default=0.95, action=_Explicit)

    # Model overrides
    train.add_argument("--model", default="xgboost", choices=["xgboost", "catboost", "lightgbm", "tabpfn", "tabnet", "tabicl"], action=_Explicit)
    train.add_argument("--n-optuna-trials", type=int, default=50, action=_Explicit)
    train.add_argument("--cv-folds", type=int, default=5, action=_Explicit)
    train.add_argument("--random-seed", type=int, default=None, action=_Explicit, help="Random seed for reproducibility (default: None, no seed)")
    train.add_argument("--threshold-strategy", default="val_mcc", choices=["val_mcc", "fixed"], action=_Explicit,
                       help="Decision threshold for binary tasks: 'val_mcc' tunes it on the validation split, "
                            "'fixed' uses --decision-threshold")
    train.add_argument("--decision-threshold", type=float, default=0.5, action=_Explicit,
                       help="Cut-off used with --threshold-strategy fixed, and whenever tuning is not possible")

    # Model hyperparameters (MODEL:KEY=VALUE format, supports multiple values)
    train.add_argument("--model-params", action="append", dest="model_params",
                     help="Model hyperparameters as MODEL:KEY=VALUE (repeatable). "
                          "Example: xgboost:max_depth=6 or xgboost:n_estimators=[100,500] for range")

    # SHAP configuration
    train.add_argument("--shap-cluster-handling", default="expand",
                     choices=["representative", "expand"], action=_Explicit,
                     help="How to handle correlated features in SHAP analysis: "
                          "'representative' (only kept features) or 'expand' (include dropped cluster members)")
    train.add_argument("--shap-importance-threshold", type=float, default=None, action=_Explicit,
                     help="Minimum SHAP importance threshold for feature filtering (default: no threshold)")

    # Resources
    train.add_argument("--n-jobs", type=int, default=8, action=_Explicit, help="Number of parallel jobs (default: 8)")
    train.add_argument("--use-gpu", default=False, action=_ExplicitBool,
                       help="Use the GPU where supported: correlation filtering (CPU when no CUDA "
                            "device is found) and the models that support it")

    # Output
    train.add_argument("--output-dir", default="results", action=_Explicit)
    train.add_argument("--no-shap", action="store_true", default=False, help="Skip SHAP analysis")
    
    train.add_argument("--skip-test-split", action="store_true", default=False, 
                       help="Skip internal test split and use all provided data for training and validation")

    # Predict command
    predict = sub.add_parser("predict", help="Make predictions using a trained model")

    # Required
    predict.add_argument("--model-path", required=True, help="Path to trained model directory")
    predict.add_argument(
        "--variant", type=parse_variant, action="append", dest="variants",
        required=True, help="Variant input as TYPE:PATH (repeatable). Types: rtab, vcf, panfeed, burden",
    )
    predict.add_argument("--output", required=True, help="Path to save predictions TSV")

    # Optional
    predict.add_argument("--regions", default=None, help="Regions TSV for burden analysis")
    predict.add_argument("--allow-missing-variants", action="store_true", default=False,
                        help="Warn instead of crash when prediction dataset is missing training variants")

    return parser


def parse_args(argv: list[str] | None = None) -> dict:
    """Parse CLI args and return dict suitable for config override."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Map CLI args to config keys
    overrides = {}
    if args.command == "train":
        overrides["phenotype_path"] = args.phenotype
        overrides["phenotype_column"] = args.phenotype_column
        overrides["variant_inputs"] = args.variants or []
        overrides["regions_path"] = args.regions

        # Override only arguments explicitly provided on the command line
        explicit = getattr(args, "_explicit", set())
        for cli_name, config_name in [
            ("min_af", "min_af"),
            ("max_af", "max_af"),
            ("correlation_threshold", "correlation_threshold"),
            ("model", "model"),
            ("n_optuna_trials", "n_optuna_trials"),
            ("cv_folds", "cv_folds"),
            ("random_seed", "random_seed"),
            ("stratify_split", "stratify_split"),
            ("threshold_strategy", "threshold_strategy"),
            ("decision_threshold", "decision_threshold"),
            ("output_dir", "output_dir"),
            ("n_jobs", "n_jobs"),
            ("use_gpu", "use_gpu"),
            ("shap_cluster_handling", "shap_cluster_handling"),
            ("shap_importance_threshold", "shap_importance_threshold"),
        ]:
            if cli_name in explicit:
                overrides[config_name] = getattr(args, cli_name)
        
        # Handle clusters path
        if args.clusters is not None:
            overrides["clusters_path"] = args.clusters
        overrides["skip_shap"] = args.no_shap
        overrides["config_path"] = args.config
        overrides["save_variants"] = args.save_variants
        overrides["float_rtab"] = args.float_rtab
        
        overrides["skip_test_split"] = args.skip_test_split

        # Parse model hyperparameters if provided
        if args.model_params:
            model_hyperparams = {}
            for param_spec in args.model_params:
                # Format: MODEL:KEY=VALUE
                if ":" not in param_spec:
                    raise ValueError(f"Invalid --model-params format: {param_spec}. Expected MODEL:KEY=VALUE")
                model_name, key_value = param_spec.split(":", 1)
                if "=" not in key_value:
                    raise ValueError(f"Invalid --model-params format: {param_spec}. Expected MODEL:KEY=VALUE")
                key, value = key_value.split("=", 1)

                # Try to parse value
                try:
                    # Check for range notation [min,max]
                    if value.startswith("[") and value.endswith("]"):
                        nums = value[1:-1].split(",")
                        if len(nums) == 2:
                            parsed_value = [float(nums[0]), float(nums[1])]
                        else:
                            raise ValueError
                    else:
                        # Try int, then float, then keep as string
                        parsed_value = int(value) if value.isdigit() else float(value)
                except ValueError:
                    parsed_value = value

                if model_name not in model_hyperparams:
                    model_hyperparams[model_name] = {}
                model_hyperparams[model_name][key] = parsed_value

            overrides["model_hyperparams"] = model_hyperparams

    elif args.command == "predict":
        overrides["model_path"] = args.model_path
        overrides["variant_inputs"] = args.variants or []
        overrides["output_path"] = args.output
        overrides["regions_path"] = args.regions
        overrides["allow_missing_variants"] = args.allow_missing_variants

    return overrides
