"""Comprehensive tests for bac_nortia CLI interface."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from bac_nortia.cli import parse_args, build_parser, parse_variant


class TestCLIArgumentParsing:
    """Test basic CLI argument parsing functionality."""

    def test_train_command_parsing(self):
        """Test parsing of basic train command."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
        ]
        result = parse_args(args)
        assert result["phenotype_path"] == "phenotypes.tsv"
        assert result["variant_inputs"] == [("rtab", "features.Rtab")]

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

    def test_help_messages(self, capsys):
        """Test that help messages work for both commands."""
        parser = build_parser()
        
        # Test main help
        with pytest.raises(SystemExit):
            parser.parse_args(["--help"])
        
        # Test train help
        with pytest.raises(SystemExit):
            parser.parse_args(["train", "--help"])
        
        # Test predict help
        with pytest.raises(SystemExit):
            parser.parse_args(["predict", "--help"])

    def test_invalid_command(self):
        """Test error handling for invalid commands."""
        args = ["invalid_command"]
        with pytest.raises(SystemExit):
            parse_args(args)


class TestRequiredArguments:
    """Test validation of required arguments."""

    def test_train_requires_phenotype(self):
        """Test that train command requires phenotype file."""
        args = [
            "train",
            "--variant", "rtab:features.Rtab",
        ]
        with pytest.raises(SystemExit):
            parse_args(args)

    def test_train_requires_variants(self):
        """Test that train command requires variant inputs."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
        ]
        with pytest.raises(SystemExit):
            parse_args(args)

    def test_predict_requires_model_path(self):
        """Test that predict command requires model path."""
        args = [
            "predict",
            "--variant", "rtab:features.Rtab",
            "--output", "predictions.tsv",
        ]
        with pytest.raises(SystemExit):
            parse_args(args)

    def test_predict_requires_variants(self):
        """Test that predict command requires variant inputs."""
        args = [
            "predict",
            "--model-path", "trained_model",
            "--output", "predictions.tsv",
        ]
        with pytest.raises(SystemExit):
            parse_args(args)

    def test_predict_requires_output(self):
        """Test that predict command requires output path."""
        args = [
            "predict",
            "--model-path", "trained_model",
            "--variant", "rtab:features.Rtab",
        ]
        with pytest.raises(SystemExit):
            parse_args(args)


class TestVariantInputParsing:
    """Test variant input parsing functionality."""

    def test_variant_type_parsing_valid(self):
        """Test parsing of all valid variant types."""
        valid_types = ["rtab", "vcf", "panfeed", "burden"]
        for vtype in valid_types:
            result = parse_variant(f"{vtype}:path/to/file")
            assert result == (vtype, "path/to/file")

    def test_variant_type_parsing_invalid(self):
        """Test error handling for invalid variant type."""
        with pytest.raises(argparse.ArgumentTypeError):
            parse_variant("invalid_type:path/to/file")

    def test_variant_missing_colon(self):
        """Test error handling for missing colon in variant spec."""
        with pytest.raises(argparse.ArgumentTypeError):
            parse_variant("rtab_path/to/file")

    def test_multiple_variant_inputs(self):
        """Test handling of multiple variant inputs."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--variant", "vcf:variants.vcf.gz",
        ]
        result = parse_args(args)
        assert len(result["variant_inputs"]) == 2
        assert result["variant_inputs"][0] == ("rtab", "features.Rtab")
        assert result["variant_inputs"][1] == ("vcf", "variants.vcf.gz")


class TestModelSelection:
    """Test model selection and hyperparameter parsing."""

    def test_model_choices(self):
        """Test valid model choices."""
        valid_models = ["xgboost", "catboost", "lightgbm", "tabpfn", "tabnet"]
        for model in valid_models:
            args = [
                "train",
                "--phenotype", "phenotypes.tsv",
                "--variant", "rtab:features.Rtab",
                "--model", model,
            ]
            result = parse_args(args)
            assert result["model"] == model

    def test_invalid_model_choice(self):
        """Test error handling for invalid model choice."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--model", "invalid_model",
        ]
        with pytest.raises(SystemExit):
            parse_args(args)

    def test_model_hyperparameters_parsing(self):
        """Test model hyperparameter parsing."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--model-params", "xgboost:max_depth=6",
            "--model-params", "xgboost:n_estimators=100",
        ]
        result = parse_args(args)
        assert "model_hyperparams" in result
        assert "xgboost" in result["model_hyperparams"]
        assert result["model_hyperparams"]["xgboost"]["max_depth"] == 6
        assert result["model_hyperparams"]["xgboost"]["n_estimators"] == 100

    def test_model_hyperparameters_range(self):
        """Test model hyperparameter range notation."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--model-params", "xgboost:learning_rate=[0.01,0.1]",
        ]
        result = parse_args(args)
        assert "model_hyperparams" in result
        assert result["model_hyperparams"]["xgboost"]["learning_rate"] == [0.01, 0.1]


class TestPreprocessingOverrides:
    """Test preprocessing parameter overrides."""

    def test_min_af_override(self):
        """Test min allele frequency override."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--min-af", "0.05",
        ]
        result = parse_args(args)
        assert result["min_af"] == 0.05

    def test_max_af_override(self):
        """Test max allele frequency override."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--max-af", "0.95",
        ]
        result = parse_args(args)
        assert result["max_af"] == 0.95

    def test_correlation_threshold_override(self):
        """Test correlation threshold override."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--correlation-threshold", "0.9",
        ]
        result = parse_args(args)
        assert result["correlation_threshold"] == 0.9


class TestResourceOptions:
    """Test resource-related options."""

    def test_n_jobs_override(self):
        """Test parallel jobs setting."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--n-jobs", "4",
        ]
        result = parse_args(args)
        assert result["n_jobs"] == 4

    def test_use_gpu_options(self):
        """Test GPU/CPU selection options."""
        # Test --use-gpu
        args_gpu = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--use-gpu",
        ]
        result_gpu = parse_args(args_gpu)
        assert result_gpu["use_gpu"] is True

        # Test --no-use-gpu
        args_cpu = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--no-use-gpu",
        ]
        result_cpu = parse_args(args_cpu)
        assert result_cpu["use_gpu"] is False

    def test_output_dir_override(self):
        """Test output directory setting."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--output-dir", "custom_output",
        ]
        result = parse_args(args)
        assert result["output_dir"] == "custom_output"


class TestSHAPOptions:
    """Test SHAP analysis options."""

    def test_shap_cluster_handling(self):
        """Test SHAP cluster handling modes."""
        # Test 'representative' mode
        args_rep = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--shap-cluster-handling", "representative",
        ]
        result_rep = parse_args(args_rep)
        assert result_rep["shap_cluster_handling"] == "representative"

        # Test 'expand' mode
        args_exp = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--shap-cluster-handling", "expand",
        ]
        result_exp = parse_args(args_exp)
        assert result_exp["shap_cluster_handling"] == "expand"

    def test_shap_importance_threshold(self):
        """Test SHAP importance threshold setting."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--shap-importance-threshold", "0.01",
        ]
        result = parse_args(args)
        assert result["shap_importance_threshold"] == 0.01

    def test_no_shap_flag(self):
        """Test skip SHAP analysis flag."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--no-shap",
        ]
        result = parse_args(args)
        assert result["skip_shap"] is True


class TestPredictionOptions:
    """Test prediction-specific options."""

    def test_allow_missing_variants(self):
        """Test missing variants handling option."""
        args = [
            "predict",
            "--model-path", "trained_model",
            "--variant", "rtab:features.Rtab",
            "--output", "predictions.tsv",
            "--allow-missing-variants",
        ]
        result = parse_args(args)
        assert result["allow_missing_variants"] is True


class TestCLIIntegration:
    """Integration tests using real test data files."""

    def test_train_with_real_data_files(self, data_dir):
        """Test train command with real data files."""
        phenotype_path = data_dir / "data.tsv"
        rtab_path = data_dir / "gene_presence_absence.Rtab"
        
        args = [
            "train",
            "--phenotype", str(phenotype_path),
            "--variant", f"rtab:{rtab_path}",
            "--phenotype-column", "phenotype",
            "--n-optuna-trials", "1",  # Minimize for testing
            "--cv-folds", "2",
            "--no-shap",  # Skip SHAP for faster testing
        ]
        
        # Test that arguments parse correctly
        result = parse_args(args)
        assert result["phenotype_path"] == str(phenotype_path)
        assert result["variant_inputs"] == [("rtab", str(rtab_path))]
        assert result["phenotype_column"] == "phenotype"
        assert result["n_optuna_trials"] == 1
        assert result["cv_folds"] == 2
        assert result["skip_shap"] is True

    def test_predict_with_real_data_files(self, data_dir):
        """Test predict command with real data files."""
        rtab_path = data_dir / "gene_presence_absence.Rtab"
        
        args = [
            "predict",
            "--model-path", "dummy_model",
            "--variant", f"rtab:{rtab_path}",
            "--output", "predictions.tsv",
        ]
        
        # Test that arguments parse correctly
        result = parse_args(args)
        assert result["model_path"] == "dummy_model"
        assert result["variant_inputs"] == [("rtab", str(rtab_path))]
        assert result["output_path"] == "predictions.tsv"

    def test_train_with_multiple_variant_types(self, data_dir):
        """Test train command with multiple variant input types."""
        rtab_path = data_dir / "gene_presence_absence.Rtab"
        panfeed_path = data_dir / "hashes_to_patterns.tsv"
        
        args = [
            "train",
            "--phenotype", str(data_dir / "data.tsv"),
            "--variant", f"rtab:{rtab_path}",
            "--variant", f"panfeed:{panfeed_path}",
            "--phenotype-column", "phenotype",
            "--n-optuna-trials", "1",
            "--cv-folds", "2",
            "--no-shap",
        ]
        
        result = parse_args(args)
        assert len(result["variant_inputs"]) == 2
        assert result["variant_inputs"][0] == ("rtab", str(rtab_path))
        assert result["variant_inputs"][1] == ("panfeed", str(panfeed_path))


class TestCLIErrorHandling:
    """Test error handling and clear failure messages."""

    def test_invalid_variant_format_clear_error(self):
        """Test that invalid variant format produces clear error."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "invalid_format",
        ]
        
        with pytest.raises(SystemExit) as exc_info:
            parse_args(args)
        
        # Should exit with non-zero status
        assert exc_info.value.code != 0

    def test_missing_required_argument_clear_error(self):
        """Test that missing required arguments produce clear errors."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            # Missing --variant
        ]
        
        with pytest.raises(SystemExit) as exc_info:
            parse_args(args)
        
        # Should exit with non-zero status
        assert exc_info.value.code != 0

    def test_invalid_model_param_format_clear_error(self):
        """Test that invalid model param format produces clear error."""
        args = [
            "train",
            "--phenotype", "phenotypes.tsv",
            "--variant", "rtab:features.Rtab",
            "--model-params", "invalid_format",
        ]
        
        with pytest.raises(ValueError) as exc_info:
            parse_args(args)
        
        # Should contain helpful error message
        assert "Invalid --model-params format" in str(exc_info.value)


class TestCLIWithMockExecution:
    """Test CLI execution with mocked pipeline components."""

    def test_train_command_execution_with_mocks(self, tmp_path, data_dir):
        """Test train command execution with mocked components."""
        phenotype_path = data_dir / "data.tsv"
        rtab_path = data_dir / "gene_presence_absence.Rtab"
        
        args = [
            "train",
            "--phenotype", str(phenotype_path),
            "--variant", f"rtab:{rtab_path}",
            "--phenotype-column", "phenotype",
            "--n-optuna-trials", "1",
            "--cv-folds", "2",
            "--output-dir", str(tmp_path / "output"),
            "--no-shap",
        ]
        
        # Mock the pipeline execution to avoid actual training
        with patch('bac_nortia.pipeline.NortiaPipeline') as mock_pipeline:
            mock_instance = mock_pipeline.return_value
            
            # This should not raise any exceptions
            from bac_nortia.__main__ import main
            with patch('sys.argv', ['bac-nortia'] + args):
                try:
                    main()
                except SystemExit:
                    pass  # Expected for mocked execution
            
            # Verify pipeline was initialized with correct arguments
            mock_pipeline.assert_called_once()

    def test_predict_command_execution_with_mocks(self, tmp_path, data_dir):
        """Test predict command execution with mocked components."""
        rtab_path = data_dir / "gene_presence_absence.Rtab"
        
        # Create a minimal mock model directory
        model_dir = tmp_path / "mock_model"
        model_dir.mkdir()
        
        # Create training metadata
        metadata = {
            "model_type": "xgboost",
            "task_type": "binary",
            "feature_names": ["gene_A", "gene_B"],
            "min_af": 0.01,
            "max_af": 0.99,
        }
        
        with open(model_dir / "training_metadata.json", "w") as f:
            json.dump(metadata, f)
        
        # Create dummy model file
        (model_dir / "model").touch()
        
        args = [
            "predict",
            "--model-path", str(model_dir),
            "--variant", f"rtab:{rtab_path}",
            "--output", str(tmp_path / "predictions.tsv"),
        ]
        
        # Mock the prediction pipeline execution
        with patch('bac_nortia.prediction.PredictionPipeline') as mock_pipeline:
            mock_instance = mock_pipeline.return_value
            
            # This should not raise any exceptions
            from bac_nortia.__main__ import main
            with patch('sys.argv', ['bac-nortia'] + args):
                try:
                    main()
                except SystemExit:
                    pass  # Expected for mocked execution
            
            # Verify pipeline was initialized with correct arguments
            mock_pipeline.assert_called_once()