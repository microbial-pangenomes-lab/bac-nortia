"""Tests for the bac_nortia CLI: argument parsing and execution."""

from __future__ import annotations

import argparse
import json
import pytest
from pathlib import Path
from unittest.mock import patch
import bac_nortia.pipeline

from bac_nortia.cli import parse_args, build_parser, parse_variant


class TestCLIArgumentParsing:
    def test_train_command_parsing(self):
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--min-af", "0.01",
            "--max-af", "0.99"
        ]
        result = parse_args(args)
        assert result["phenotype_path"] == "phenotypes.tsv"
        assert result["variant_inputs"] == [("rtab", "features.Rtab")]
        assert result["min_af"] == 0.01
        assert result["max_af"] == 0.99

    def test_predict_command_parsing(self):
        args = [
            "predict",
            "--model-path", "trained_model",
            "--variant", "rtab:features.Rtab",
            "--output", "predictions.tsv",
        ]
        result = parse_args(args)
        assert result["model_path"] == "trained_model"
        assert result["variant_inputs"] == [("rtab", "features.Rtab")]
        assert result["output_path"] == "predictions.tsv"

    def test_save_variants_flag_parsing(self):
        args = [
            "train",
            "--phenotype", "data.tsv",
            "--variant", "rtab:features.Rtab",
            "--save-variants",
        ]
        result = parse_args(args)
        assert result.get("save_variants") is True

    def test_save_variants_default_is_false(self):
        args = [
            "train",
            "--phenotype", "data.tsv",
            "--variant", "rtab:features.Rtab",
        ]
        result = parse_args(args)
        assert result.get("save_variants") is False


class TestClustersOptions:
    def test_clusters_flag_parsing(self):
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
            "--clusters", "data/clusters.txt",
        ]
        result = parse_args(args)
        assert result.get("clusters_path") == "data/clusters.txt"

    def test_clusters_default_is_none(self):
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
        ]
        result = parse_args(args)
        assert result.get("clusters_path") is None


class TestVariantInputParsing:
    def test_variant_type_parsing_valid(self):
        valid_types = ["rtab", "vcf", "panfeed", "burden"]
        for vtype in valid_types:
            result = parse_variant(f"{vtype}:path/to/file")
            assert result == (vtype, "path/to/file")

    def test_multiple_phenotype_columns(self):
        """Several drug names passed to --phenotype-column."""
        best_drugs = ["CIP", "RIF", "VAN"]
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
            "--phenotype-column", " ".join(best_drugs),
        ]
        result = parse_args(args)
        # load_phenotypes expects the joined string
        assert result["phenotype_column"] == "CIP RIF VAN"


class TestCLIIntegration:
    def test_complex_train_command(self, data_dir):
        """A full command string as in a production run."""
        out_dir = "results/experiment_1"
        best_drugs = ["CIP", "RIF"]

        args = [
            "train",
            "--phenotype", str(data_dir / "data.tsv"),
            "--variant", f"rtab:{data_dir / 'gene_presence_absence.Rtab'}",
            "--output-dir", out_dir,
            "--model", "xgboost",
            "--phenotype-column", " ".join(best_drugs),
            "--use-gpu",
            "--n-jobs", "10",
            "--clusters", str(data_dir / "clusters.txt"),
            "--save-variants",
            "--min-af", "0.05"
        ]

        result = parse_args(args)

        assert result["output_dir"] == out_dir
        assert result["clusters_path"] == str(data_dir / "clusters.txt")
        assert result["save_variants"] is True
        assert result["n_jobs"] == 10
        assert result["use_gpu"] is True
        assert result["min_af"] == 0.05
        assert result["phenotype_column"] == "CIP RIF"


class TestCLIWithMockExecution:
    def test_train_execution_with_clusters(self, tmp_path, data_dir):
        args = [
            "train",
            "--phenotype", str(data_dir / "data.tsv"),
            "--variant", f"rtab:{data_dir / 'gene_presence_absence.Rtab'}",
            "--clusters", str(data_dir / "clusters.txt"),
            "--save-variants",
            "--output-dir", str(tmp_path / "output"),
            "--no-shap",
        ]

    def test_random_seed_optional(self):
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
        ]
        result = parse_args(args)
        assert result.get("random_seed") is None

    def test_random_seed_explicit(self, tmp_path, data_dir):
        args = [
            "train",
            "--phenotype", str(data_dir / "data.tsv"),
            "--variant", f"rtab:{data_dir / 'gene_presence_absence.Rtab'}",
            "--random-seed", "123",
            "--output-dir", str(tmp_path / "output"),
            "--no-shap",
        ]
        result = parse_args(args)
        assert result.get("random_seed") == 123

        with patch('bac_nortia.pipeline.NortiaPipeline') as mock_pipeline:
            from bac_nortia.__main__ import main
            with patch('sys.argv', ['bac-nortia'] + args):
                try:
                    main()
                except SystemExit:
                    pass

            mock_pipeline.assert_called_once()

            call_args_pos = mock_pipeline.call_args[0][0]
            call_args_kw = mock_pipeline.call_args[1]

            assert call_args_pos.random_seed == 123

    def test_save_variants_with_custom_output_directory(self, tmp_path, data_dir):
        custom_output_dir = tmp_path / "custom_output"
        args = [
            "train",
            "--phenotype", str(data_dir / "data.tsv"),
            "--variant", f"rtab:{data_dir / 'gene_presence_absence.Rtab'}",
            "--save-variants",
            "--output-dir", str(custom_output_dir),
            "--no-shap",
        ]

        with patch('bac_nortia.pipeline.NortiaPipeline') as mock_pipeline:
            from bac_nortia.__main__ import main
            with patch('sys.argv', ['bac-nortia'] + args):
                try:
                    main()
                except SystemExit:
                    pass

            call_args_kw = mock_pipeline.call_args[1]
            assert call_args_kw.get("save_variants") is True

            assert mock_pipeline.call_args[0][0].output_dir == str(custom_output_dir)


class TestUseGpuConfigPrecedence:
    """Bug #2: the config-file use_gpu survives when the CLI flag is absent."""

    def _run_and_get_config(self, args):
        with patch("bac_nortia.pipeline.NortiaPipeline") as mock_pipeline:
            from bac_nortia.__main__ import main
            with patch("sys.argv", ["bac-nortia"] + args):
                try:
                    main()
                except SystemExit:
                    pass
            return mock_pipeline.call_args[0][0]

    def _train_args(self, tmp_path, *extra):
        return [
            "train",
            "--phenotype", "pheno.tsv",
            "--variant", "rtab:features.Rtab",
            "--output-dir", str(tmp_path),
            "--no-shap",
            *extra,
        ]

    def test_config_use_gpu_preserved_when_flag_absent(self, tmp_path):
        # default.yaml sets use_gpu: true; without the flag it must stay True
        config = self._run_and_get_config(self._train_args(tmp_path))
        assert config.use_gpu is True

    def test_no_use_gpu_flag_disables(self, tmp_path):
        config = self._run_and_get_config(self._train_args(tmp_path, "--no-use-gpu"))
        assert config.use_gpu is False

    def test_use_gpu_flag_enables(self, tmp_path):
        config = self._run_and_get_config(self._train_args(tmp_path, "--use-gpu"))
        assert config.use_gpu is True


class TestNoUseGpuCorrelationFlag:
    """Correlation filtering follows --use-gpu; there is no separate flag."""

    _train_args = TestUseGpuConfigPrecedence._train_args

    def test_flag_removed(self, tmp_path, capsys):
        from bac_nortia.__main__ import main
        with patch("sys.argv", ["bac-nortia"] + self._train_args(tmp_path, "--use-gpu-correlation")):
            with pytest.raises(SystemExit):
                main()
        assert "unrecognized arguments" in capsys.readouterr().err


class TestTabICLModelChoice:
    _run_and_get_config = TestUseGpuConfigPrecedence._run_and_get_config
    _train_args = TestUseGpuConfigPrecedence._train_args

    def test_model_tabicl(self, tmp_path):
        config = self._run_and_get_config(self._train_args(tmp_path, "--model", "tabicl"))
        assert config.model == "tabicl"
        assert config.tabicl_max_features == 500
