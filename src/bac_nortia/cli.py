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

    run = sub.add_parser("run", help="Run the prediction pipeline")

    # Required
    run.add_argument("--phenotype", required=True, help="Path to phenotype TSV file")
    run.add_argument(
        "--variant", type=parse_variant, action="append", dest="variants",
        required=True, help="Variant input as TYPE:PATH (repeatable). Types: rtab, vcf, panfeed, burden",
    )

    # Optional data
    run.add_argument("--phenotype-column", default=None, help="Phenotype column name (default: last column)")
    run.add_argument("--regions", default=None, help="Regions TSV for burden analysis")
    run.add_argument("--config", default=None, help="Path to YAML config file")

    # Preprocessing overrides
    run.add_argument("--min-af", type=float, default=0.01, action=_Explicit)
    run.add_argument("--max-af", type=float, default=0.99, action=_Explicit)
    run.add_argument("--correlation-threshold", type=float, default=0.95, action=_Explicit)

    # Model overrides
    run.add_argument("--model", default="xgboost", choices=["xgboost", "catboost", "lightgbm", "tabpfn", "tabnet"], action=_Explicit)
    run.add_argument("--n-optuna-trials", type=int, default=50, action=_Explicit)
    run.add_argument("--cv-folds", type=int, default=5, action=_Explicit)
    run.add_argument("--random-seed", type=int, default=42, action=_Explicit)

    # Resources
    run.add_argument("--n-jobs", type=int, default=8, action=_Explicit, help="Number of parallel jobs (default: 8)")
    run.add_argument("--use-gpu", default=True, action=_ExplicitBool, help="Use GPU acceleration where supported")

    # Output
    run.add_argument("--output-dir", default="results", action=_Explicit)
    run.add_argument("--no-shap", action="store_true", default=False, help="Skip SHAP analysis")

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
    if args.command == "run":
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
            ("output_dir", "output_dir"),
            ("n_jobs", "n_jobs"),
            ("use_gpu", "use_gpu"),
        ]:
            if cli_name in explicit:
                overrides[config_name] = getattr(args, cli_name)
        overrides["skip_shap"] = args.no_shap
        overrides["config_path"] = args.config

    return overrides
