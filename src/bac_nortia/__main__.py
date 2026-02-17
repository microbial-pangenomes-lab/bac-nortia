"""Entry point: python -m bac_nortia or bac-nortia CLI."""

from __future__ import annotations

import sys


def main():
    from bac_nortia.cli import parse_args
    from bac_nortia.config import load_config
    from bac_nortia.pipeline import NortiaPipeline

    cli = parse_args()

    config_path = cli.pop("config_path", None)
    skip_shap = cli.pop("skip_shap", False)
    regions_path = cli.pop("regions_path", None)

    config = load_config(yaml_path=config_path, cli_overrides=cli)

    pipeline = NortiaPipeline(config, regions_path=regions_path, skip_shap=skip_shap)
    pipeline.run()


if __name__ == "__main__":
    main()
