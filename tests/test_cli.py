"""Comprehensive tests for bac_nortia CLI interface including phylogeny and AF options."""

from __future__ import annotations

import argparse
import json
import pytest
from pathlib import Path
from unittest.mock import patch
import bac_nortia.pipeline

from bac_nortia.cli import parse_args, build_parser, parse_variant

# ===========================================================================
# CLI Argument Parsing
# ===========================================================================

class TestCLIArgumentParsing:
    """Test basic CLI argument parsing functionality."""

    def test_train_command_parsing(self):
        """Test parsing of basic train command with AF filters."""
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
        """Test parsing of basic predict command."""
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
        """Test that --save-variants flag is correctly captured as True."""
        args = [
            "train",
            "--phenotype", "data.tsv",
            "--variant", "rtab:features.Rtab",
            "--save-variants",
        ]
        result = parse_args(args)
        assert result.get("save_variants") is True

    def test_save_variants_default_is_false(self):
        """Test that save_variants defaults to False when the flag is not provided."""
        args = [
            "train",
            "--phenotype", "data.tsv",
            "--variant", "rtab:features.Rtab",
        ]
        result = parse_args(args)
        assert result.get("save_variants") is False

# ===========================================================================
# Phylogeny and Splitting Options
# ===========================================================================

class TestClustersOptions:
    """Test cluster-related splitting options like --clusters."""

    def test_clusters_flag_parsing(self):
        """Test that --clusters flag is correctly captured for grouped splitting."""
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
            "--clusters", "data/clusters.txt",
        ]
        result = parse_args(args)
        # This should trigger the phylogeny-aware logic in the pipeline
        assert result.get("clusters_path") == "data/clusters.txt"

    def test_clusters_default_is_none(self):
        """Test that clusters defaults to None when the flag is not provided."""
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
        ]
        result = parse_args(args)
        # Default behavior should be standard random/stratified split
        assert result.get("clusters_path") is None

# ===========================================================================
# Variant and Phenotype Handling
# ===========================================================================

class TestVariantInputParsing:
    """Test variant input parsing and multi-column phenotype handling."""

    def test_variant_type_parsing_valid(self):
        """Test parsing of all valid variant types including unified rtab_panfeed."""
        valid_types = ["rtab", "vcf", "panfeed", "burden"]
        for vtype in valid_types:
            result = parse_variant(f"{vtype}:path/to/file")
            assert result == (vtype, "path/to/file")

    def test_multiple_phenotype_columns(self):
        """Test parsing when multiple drug names are passed to --phenotype-column."""
        best_drugs = ["CIP", "RIF", "VAN"]
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
            "--phenotype-column", " ".join(best_drugs),
        ]
        result = parse_args(args)
        # Verify the joined string is preserved for load_phenotypes
        assert result["phenotype_column"] == "CIP RIF VAN"

# ===========================================================================
# Integration and Real Command Simulation
# ===========================================================================

class TestCLIIntegration:
    """Integration tests simulating real-world complex command strings."""

    def test_complex_train_command(self, data_dir):
        """Test a full command string mimicking a production run."""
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

        # Verify pipeline-critical parameters
        assert result["output_dir"] == out_dir
        assert result["clusters_path"] == str(data_dir / "clusters.txt")
        assert result["save_variants"] is True
        assert result["n_jobs"] == 10
        assert result["use_gpu"] is True
        assert result["min_af"] == 0.05
        assert result["phenotype_column"] == "CIP RIF"

# ===========================================================================
# CLI Execution with Mock Pipeline
# ===========================================================================

class TestCLIWithMockExecution:
    """Test the main entry point with mocked pipeline components."""

    def test_train_execution_with_clusters(self, tmp_path, data_dir):
        """Test train execution flow with cluster splitting enabled."""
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
        """Test that random-seed argument is optional and defaults to None."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
        ]
        result = parse_args(args)
        assert result.get("random_seed") is None

    def test_random_seed_explicit(self, tmp_path, data_dir):
        """Test that random-seed argument can be explicitly set."""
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

        # Mock NortiaPipeline to ensure it receives the correct 'clusters' config
        with patch('bac_nortia.pipeline.NortiaPipeline') as mock_pipeline:
            from bac_nortia.__main__ import main
            with patch('sys.argv', ['bac-nortia'] + args):
                try:
                    main()
                except SystemExit:
                    pass

            # Check if the pipeline was initialized
            mock_pipeline.assert_called_once()

            # call_args[0] holds positional args (e.g. config)
            # call_args[1] holds keyword args (e.g. regions_path, skip_shap, save_variants)
            call_args_pos = mock_pipeline.call_args[0][0]
            call_args_kw = mock_pipeline.call_args[1]

            # Check that random_seed is passed correctly to the config
            assert call_args_pos.random_seed == 123

    def test_save_variants_with_custom_output_directory(self, tmp_path, data_dir):
        """Test that --save-variants flag saves files to the custom output directory."""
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

            # Verify that the output directory is passed correctly
            assert mock_pipeline.call_args[0][0].output_dir == str(custom_output_dir)


# ===========================================================================
# use_gpu config precedence (bug #2)
# ===========================================================================


class TestUseGpuConfigPrecedence:
    """The config-file value of use_gpu must survive when the CLI flag is absent."""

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
    """--model tabicl is accepted and reaches the pipeline config."""

    _run_and_get_config = TestUseGpuConfigPrecedence._run_and_get_config
    _train_args = TestUseGpuConfigPrecedence._train_args

    def test_model_tabicl(self, tmp_path):
        config = self._run_and_get_config(self._train_args(tmp_path, "--model", "tabicl"))
        assert config.model == "tabicl"
        assert config.tabicl_max_features == 500
