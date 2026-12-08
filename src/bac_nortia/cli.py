"""Command-line interface for bac-nortia."""

from __future__ import annotations

import argparse
import sys


class _Explicit(argparse.Action):
    """Store the value and record the dest as explicitly given."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit", set())
        explicit.add(self.dest)
        namespace._explicit = explicit


class _ExplicitBool(argparse.Action):
    """--flag/--no-flag action that records explicit use."""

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


def _int_at_least(low: int):
    def parse(value: str) -> int:
        n = int(value)
        if n < low:
            raise argparse.ArgumentTypeError(f"must be at least {low}, got {n}")
        return n
    return parse


def _nsamples(value: str):
    if value == "auto":
        return value
    return _int_at_least(1)(value)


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

    train.add_argument("--phenotype", required=True, help="Path to phenotype TSV file")
    train.add_argument(
        "--variant", type=parse_variant, action="append", dest="variants",
        required=True, help="Variant input as TYPE:PATH (repeatable). Types: rtab, vcf, panfeed, burden",
    )

    train.add_argument("--phenotype-column", default=None, help="Phenotype column name (default: last column)")
    train.add_argument("--regions", default=None, help="Regions TSV for burden analysis")
    train.add_argument("--config", default=None, help="Path to YAML config file")
    train.add_argument("--save-variants", action="store_true",
                       help="Save the filtered matrix and correlation clusters to the output dir")
    train.add_argument("--load-variants", nargs="?", const="", default=None, metavar="DIR",
                       help="Load the matrix saved by --save-variants from DIR (default: --output-dir) "
                            "and skip filtering; fails if it is missing or the inputs changed")
    train.add_argument("--clusters", default=None, 
                       help="Path to clusters file for grouped splitting by lineage/ST. Format: TSV with Sample and Cluster columns. Ensures samples from same cluster don't overlap across splits. Independent of --stratify-split")
    train.add_argument("--stratify-split", default=True, action=_ExplicitBool,
                       help="Balance the phenotype classes across train/val/test (binary targets only). "
                            "Independent of --clusters: use both to get a split that is grouped by lineage "
                            "and balanced by class (default: enabled)")
    train.add_argument("--float-rtab", action="store_true", help="Accepts a variant file with float values")

    train.add_argument("--min-af", type=float, default=0.01, action=_Explicit)
    train.add_argument("--max-af", type=float, default=0.99, action=_Explicit)
    train.add_argument("--correlation-threshold", type=float, default=0.95, action=_Explicit)

    train.add_argument("--model", default="catboost", choices=["xgboost", "catboost", "lightgbm", "tabpfn", "tabnet", "tabicl"], action=_Explicit)
    train.add_argument("--n-optuna-trials", type=_int_at_least(1), default=50, action=_Explicit)
    train.add_argument("--cv-folds", type=_int_at_least(2), default=5, action=_Explicit)
    train.add_argument("--tuning-metric", default="mcc", choices=["mcc", "auc", "f1"], action=_Explicit,
                       help="Score of binary tuning trials: mcc (default), auc (from probabilities) or f1")
    train.add_argument("--random-seed", type=int, default=None, action=_Explicit, help="Random seed for reproducibility (default: None, no seed)")
    train.add_argument("--threshold-strategy", default="fixed", choices=["fixed", "val_mcc"], action=_Explicit,
                       help="Decision threshold for binary tasks: 'fixed' uses --decision-threshold (default), "
                            "'val_mcc' tunes it on the validation split")
    train.add_argument("--decision-threshold", type=float, default=0.5, action=_Explicit,
                       help="Cut-off used with --threshold-strategy fixed, and whenever tuning is not possible")

    train.add_argument("--model-params", action="append", dest="model_params",
                     help="Model hyperparameters as MODEL:KEY=VALUE (repeatable). "
                          "Example: xgboost:max_depth=6 or xgboost:n_estimators=[100,500] for range")

    train.add_argument("--shap-cluster-handling", default="expand",
                     choices=["representative", "expand"], action=_Explicit,
                     help="How to handle correlated features in SHAP analysis: "
                          "'representative' (only kept features) or 'expand' (include dropped cluster members, "
                       "default: expand)")
    train.add_argument("--shap-importance-threshold", type=float, default=None, action=_Explicit,
                     help="Minimum SHAP importance threshold for feature filtering (default: no threshold)")
    train.add_argument("--shap-nsamples", type=_nsamples, default="auto", action=_Explicit,
                       help="KernelExplainer (TabPFN, TabICL, TabNet) model evaluations per explained row; "
                            "'auto' = 2 x features + 2048 (default)")
    train.add_argument("--shap-max-samples", type=_int_at_least(1), default=100, action=_Explicit,
                       help="Rows explained by KernelExplainer (default: 100)")

    train.add_argument("--panfeed-kmers", default=None,
                       help="panfeed kmers_to_hashes.tsv, for readable SHAP labels (panfeed input only)")
    train.add_argument("--panaroo-csv", default=None,
                       help="panaroo gene_presence_absence.csv given to panfeed; gene names for the labels")
    train.add_argument("--gff-list", default=None,
                       help="File with one per-sample GFF (with ##FASTA) per line; names the variant behind each k-mer")
    train.add_argument("--reference-strain", nargs="+", default=None, dest="reference_strains",
                       help="Sample(s) giving the reference allele, in priority order (default: most common allele)")

    train.add_argument("--n-jobs", type=int, default=8, action=_Explicit, help="Number of parallel jobs (default: 8)")
    train.add_argument("--use-gpu", default=True, action=_ExplicitBool,
                       help="Use the GPU for correlation filtering and models (default: on; "
                            "CPU when no CUDA device). Turn off with --no-use-gpu")

    train.add_argument("--output-dir", default="results", action=_Explicit)
    train.add_argument("--no-shap", action="store_true", default=False, help="Skip SHAP analysis")

    predict = sub.add_parser("predict", help="Make predictions using a trained model")

    predict.add_argument("--model-path", required=True, help="Path to trained model directory")
    predict.add_argument(
        "--variant", type=parse_variant, action="append", dest="variants",
        required=True, help="Variant input as TYPE:PATH (repeatable). Types: rtab, vcf, panfeed, burden",
    )
    predict.add_argument("--output", required=True, help="Path to save predictions TSV")

    predict.add_argument("--regions", default=None, help="Regions TSV for burden analysis")
    predict.add_argument("--allow-missing-variants", action="store_true", default=False,
                        help="Warn instead of crash when prediction dataset is missing training variants")
    predict.add_argument("--n-jobs", type=int, default=8, help="Reader worker processes (default: 8)")

    return parser


def _number(value: str):
    """int if possible, else float (raises ValueError)."""
    try:
        return int(value)
    except ValueError:
        return float(value)


def parse_args(argv: list[str] | None = None) -> dict:
    """Parse CLI args and return dict suitable for config override."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    overrides = {}
    if args.command == "train":
        overrides["phenotype_path"] = args.phenotype
        overrides["phenotype_column"] = args.phenotype_column
        overrides["variant_inputs"] = args.variants or []
        overrides["regions_path"] = args.regions

        # only explicit args override the YAML config
        explicit = getattr(args, "_explicit", set())
        for cli_name, config_name in [
            ("min_af", "min_af"),
            ("max_af", "max_af"),
            ("correlation_threshold", "correlation_threshold"),
            ("model", "model"),
            ("n_optuna_trials", "n_optuna_trials"),
            ("cv_folds", "cv_folds"),
            ("tuning_metric", "tuning_metric"),
            ("random_seed", "random_seed"),
            ("stratify_split", "stratify_split"),
            ("threshold_strategy", "threshold_strategy"),
            ("decision_threshold", "decision_threshold"),
            ("output_dir", "output_dir"),
            ("n_jobs", "n_jobs"),
            ("use_gpu", "use_gpu"),
            ("shap_cluster_handling", "shap_cluster_handling"),
            ("shap_importance_threshold", "shap_importance_threshold"),
            ("shap_nsamples", "shap_nsamples"),
            ("shap_max_samples", "shap_max_samples"),
        ]:
            if cli_name in explicit:
                overrides[config_name] = getattr(args, cli_name)
        
        if args.clusters is not None:
            overrides["clusters_path"] = args.clusters
        overrides["skip_shap"] = args.no_shap
        overrides["config_path"] = args.config
        overrides["save_variants"] = args.save_variants
        overrides["load_variants"] = args.load_variants
        overrides["float_rtab"] = args.float_rtab
        for key in ("panfeed_kmers", "panaroo_csv", "gff_list", "reference_strains"):
            overrides[key] = getattr(args, key)

        if args.model_params:
            model_hyperparams = {}
            for param_spec in args.model_params:
                if ":" not in param_spec:
                    raise ValueError(f"Invalid --model-params format: {param_spec}. Expected MODEL:KEY=VALUE")
                model_name, key_value = param_spec.split(":", 1)
                if "=" not in key_value:
                    raise ValueError(f"Invalid --model-params format: {param_spec}. Expected MODEL:KEY=VALUE")
                key, value = key_value.split("=", 1)

                try:
                    # [min,max] means an Optuna range
                    if value.startswith("[") and value.endswith("]"):
                        nums = value[1:-1].split(",")
                        if len(nums) == 2:
                            parsed_value = [float(nums[0]), float(nums[1])]
                        else:
                            raise ValueError
                    else:
                        parsed_value = _number(value)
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
        overrides["n_jobs"] = args.n_jobs

    return overrides
