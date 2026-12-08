"""Entry point: python -m bac_nortia or bac-nortia CLI."""

from __future__ import annotations

import sys


def main():
    from bac_nortia.cli import parse_args
    from bac_nortia.config import load_config
    from bac_nortia.pipeline import NortiaPipeline
    from bac_nortia.prediction import PredictionPipeline

    cli = parse_args()

    if cli.get("model_path") is not None:
        from bac_nortia.prediction import PredictionPipeline

        model_path = cli.pop("model_path")
        variant_inputs = cli.pop("variant_inputs")
        output_path = cli.pop("output_path")
        regions_path = cli.pop("regions_path", None)
        allow_missing_variants = cli.pop("allow_missing_variants", False)

        pipeline = PredictionPipeline(
            model_path=model_path,
            regions_path=regions_path,
            allow_missing_variants=allow_missing_variants,
            n_jobs=cli.pop("n_jobs", 8),
        )
        pipeline.predict(
            variant_inputs=variant_inputs,
            output_path=output_path,
        )
    else:
        config_path = cli.pop("config_path", None)
        skip_shap = cli.pop("skip_shap", False)
        regions_path = cli.pop("regions_path", None)
        clusters_path = cli.pop("clusters_path", None)
        
        use_gpu_cli = cli.pop("use_gpu", None)
        save_variants_cli = cli.pop("save_variants", False)
        load_variants_cli = cli.pop("load_variants", None)
        float_rtab_cli = cli.pop("float_rtab", False)

        config = load_config(yaml_path=config_path, cli_overrides=cli)
        
        if use_gpu_cli is not None:
            config.use_gpu = use_gpu_cli
            
        pipeline = NortiaPipeline(
            config, 
            regions_path=regions_path, 
            clusters_path=clusters_path, 
            skip_shap=skip_shap, 
            save_variants=save_variants_cli,
            load_variants=load_variants_cli,
            float_rtab=float_rtab_cli,
        )
        pipeline.run()


if __name__ == "__main__":
    main()
