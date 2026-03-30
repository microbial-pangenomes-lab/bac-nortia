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

    def test_dump_flag_parsing(self):
        """Test that --dump flag is correctly captured as True."""
        args = [
            "train",
            "--phenotype", "data.tsv",
            "--variant", "rtab:features.Rtab",
            "--dump",
        ]
        result = parse_args(args)
        assert result.get("dump") is True

    def test_dump_default_is_false(self):
        """Test that dump defaults to False when the flag is not provided."""
        args = [
            "train",
            "--phenotype", "data.tsv",
            "--variant", "rtab:features.Rtab",
        ]
        result = parse_args(args)
        assert result.get("dump") is False

# ===========================================================================
# Phylogeny and Splitting Options
# ===========================================================================

class TestPhylogenyOptions:
    """Test phylogeny-related splitting options like --stdiv."""

    def test_stdiv_flag_parsing(self):
        """Test that --stdiv flag is correctly captured as True for grouped splitting."""
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
            "--stdiv",
        ]
        result = parse_args(args)
        # This boolean triggers the phylogeny-aware logic in the pipeline
        assert result.get("stdiv") is True

    def test_stdiv_default_is_false(self):
        """Test that stdiv defaults to False when the flag is not provided."""
        args = [
            "train",
            "--phenotype", "data/data.tsv",
            "--variant", "rtab:data/features.Rtab",
        ]
        result = parse_args(args)
        # Default behavior should be standard random/stratified split
        assert result.get("stdiv") in [False, None]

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
            "--stdiv",
            "--dump",
            "--min-af", "0.05"
        ]
        
        result = parse_args(args)
        
        # Verify pipeline-critical parameters
        assert result["output_dir"] == out_dir
        assert result["stdiv"] is True
        assert result["dump"] is True
        assert result["n_jobs"] == 10
        assert result["use_gpu"] is True
        assert result["min_af"] == 0.05
        assert result["phenotype_column"] == "CIP RIF"

# ===========================================================================
# CLI Execution with Mock Pipeline
# ===========================================================================

class TestCLIWithMockExecution:
    """Test the main entry point with mocked pipeline components."""

    def test_train_execution_with_stdiv(self, tmp_path, data_dir):
        """Test train execution flow with phylogeny splitting enabled."""
        args = [
            "train",
            "--phenotype", str(data_dir / "data.tsv"),
            "--variant", f"rtab:{data_dir / 'gene_presence_absence.Rtab'}",
            "--stdiv",
            "--dump",
            "--output-dir", str(tmp_path / "output"),
            "--no-shap",
        ]
        
        # Mock NortiaPipeline to ensure it receives the correct 'stdiv' and 'dump' config
        with patch('bac_nortia.pipeline.NortiaPipeline') as mock_pipeline:
            from bac_nortia.__main__ import main
            with patch('sys.argv', ['bac-nortia'] + args):
                try:
                    main()
                except SystemExit:
                    pass
            
            # Check if the pipeline was initialized
            mock_pipeline.assert_called_once()
            
            # call_args[0] sono gli argomenti posizionali (es. config)
            # call_args[1] sono gli argomenti keyword (es. regions_path, skip_shap, dump)
            call_args_pos = mock_pipeline.call_args[0][0]
            call_args_kw = mock_pipeline.call_args[1]
            
            assert getattr(call_args_pos, "stdiv", False) is True
            assert call_args_kw.get("dump") is True
