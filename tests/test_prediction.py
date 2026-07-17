"""Simplified tests for bac_nortia.prediction: PredictionPipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bac_nortia.prediction import PredictionPipeline


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def mock_model_metadata():
    """Mock training metadata for a binary classification model."""
    return {
        "model_type": "xgboost",
        "task_type": "binary",
        "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"],
        "min_af": 0.01,
        "max_af": 0.99,
    }


@pytest.fixture
def mock_model_path(tmp_path, mock_model_metadata):
    """Create a mock model directory with required files."""
    model_path = tmp_path / "mock_model"
    model_path.mkdir()
    
    # Create training metadata
    metadata_path = model_path / "training_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(mock_model_metadata, f)
    
    # Create dummy model file
    model_file = model_path / "model"
    model_file.touch()
    
    # Create dummy correlation clusters file
    clusters_file = model_path / "correlation_clusters.tsv"
    clusters_file.write_text("cluster_id\tfeature_name\n1\tgene_A\n1\tgene_B\n")
    
    return model_path


# ===========================================================================
# Tests for PredictionPipeline Core Functionality
# ===========================================================================


class TestPredictionPipelineInit:
    """Test PredictionPipeline initialization."""

    def test_init_with_valid_args(self, mock_model_path):
        """Test successful initialization."""
        pp = PredictionPipeline(
            model_path=str(mock_model_path),
            regions_path="/some/regions.tsv",
            allow_missing_variants=True
        )
        assert pp.model_path == mock_model_path
        assert pp.regions_path == "/some/regions.tsv"
        assert pp.allow_missing_variants is True
        assert pp.training_metadata is None
        assert pp.model is None
        assert pp.correlation_clusters is None

    def test_init_without_regions_path(self, mock_model_path):
        """Test initialization without regions_path."""
        pp = PredictionPipeline(model_path=str(mock_model_path))
        assert pp.model_path == mock_model_path
        assert pp.regions_path is None
        assert pp.allow_missing_variants is False


class TestPredictionPipelineLoadModelAndMetadata:
    """Test loading model and metadata."""

    def test_load_model_and_metadata_success(self, mock_model_path):
        """Test successful loading of model and metadata."""
        pp = PredictionPipeline(model_path=mock_model_path)
        # We can test metadata loading specifically without model loading
        with patch("bac_nortia.prediction.get_model") as mock_get_model:
            # Mock the model class to avoid actual model loading
            mock_model_class = Mock()
            mock_get_model.return_value = mock_model_class
            
            pp.load_model_and_metadata()
            
            # Verify that metadata was loaded correctly
            assert pp.training_metadata is not None
            assert pp.model is not None  # Should be created by get_model
            
            # Verify that the correct model type was requested
            mock_get_model.assert_called_once_with("xgboost", task_type="binary")

    def test_load_model_and_metadata_missing_metadata(self, tmp_path):
        """Test loading fails when metadata is missing."""
        model_path = tmp_path / "mock_model_no_metadata"
        model_path.mkdir()
        # No training_metadata.json file
        pp = PredictionPipeline(model_path=model_path)
        with pytest.raises(FileNotFoundError, match="Training metadata not found"):
            pp.load_model_and_metadata()


class TestPredictionPipelineValidateFeatures:
    """Test feature validation logic."""

    def test_validate_features_missing_variants_allow_missing(self, mock_model_path):
        """Test validation with missing variants allowed."""
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=True)
        
        # Mock the metadata loading
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"]
        }
        
        # New features missing two
        new_features = ["gene_A", "gene_B"]  # Missing gene_C, gene_D
        
        with patch.object(logging.Logger, "warning") as mock_warning:
            pp._validate_features(new_features)
            # Should issue warning but not raise exception
            assert mock_warning.called

    def test_validate_features_missing_variants_disallow_missing(self, mock_model_path):
        """Test validation with missing variants disallowed."""
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=False)
        
        # Mock the metadata loading
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"]
        }
        
        # New features missing one
        new_features = ["gene_A", "gene_B", "gene_C"]  # Missing gene_D
        
        with pytest.raises(ValueError, match="variant.*missing"):
            pp._validate_features(new_features)

    def test_validate_features_extra_features(self, mock_model_path):
        """Test handling of extra features."""
        pp = PredictionPipeline(model_path=mock_model_path)
        
        # Mock the metadata loading
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"]
        }
        
        # New features with extra one
        new_features = ["gene_A", "gene_B", "gene_C", "gene_D", "gene_E"]  # Extra gene_E
        
        with patch.object(logging.Logger, "info") as mock_info:
            pp._validate_features(new_features)
            # Should log info about extra features
            assert mock_info.called


class TestPredictionPipelinePreprocessData:
    """Test data preprocessing logic."""

    def test_preprocess_data_with_missing_variants_allowed(self, mock_model_path):
        """Test preprocessing with missing variants allowed."""
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=True)
        
        # Mock the metadata loading
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"],
            "min_af": 0.01,
            "max_af": 0.99
        }
        
        # Create sparse matrix with 3 features (missing gene_D)
        X_sparse = csr_matrix(np.array([[1, 0, 1], [0, 1, 0]]))
        feature_names = ["gene_A", "gene_B", "gene_C"]
        sample_names = ["sample1", "sample2"]
        
        # Mock the filter_by_af function to just return the input
        with patch("bac_nortia.prediction.filter_by_af", return_value=(X_sparse, feature_names)):
            X_processed = pp._preprocess_data(X_sparse, feature_names, sample_names)
            
            assert isinstance(X_processed, np.ndarray)
            assert X_processed.shape == (2, 4)  # 2 samples, 4 training features
            # Last column should be all zeros (missing feature)
            assert np.all(X_processed[:, 3] == 0)

    def test_preprocess_data_with_missing_variants_disallowed(self, mock_model_path):
        """Test preprocessing with missing variants disallowed."""
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=False)
        
        # Mock the metadata loading
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"],
            "min_af": 0.01,
            "max_af": 0.99
        }
        
        # Create sparse matrix with 3 features (missing gene_D)
        X_sparse = csr_matrix(np.array([[1, 0, 1], [0, 1, 0]]))
        feature_names = ["gene_A", "gene_B", "gene_C"]
        sample_names = ["sample1", "sample2"]
        
        # Mock the filter_by_af function to just return the input
        with patch("bac_nortia.prediction.filter_by_af", return_value=(X_sparse, feature_names)):
            with pytest.raises(ValueError, match="Feature.*not found"):
                pp._preprocess_data(X_sparse, feature_names, sample_names)


class TestPredictionPipelineEdgeCases:
    """Test edge cases and error conditions."""

    def test_invalid_variant_type(self, mock_model_path):
        """Test handling of invalid variant type."""
        pp = PredictionPipeline(model_path=mock_model_path)
        
        # Mock the metadata loading
        pp.training_metadata = {
            "model_type": "xgboost",
            "task_type": "binary",
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"],
            "min_af": 0.01,
            "max_af": 0.99,
        }
        
        variant_inputs = [("invalid_type", "dummy_path")]

        with pytest.raises(KeyError):
            pp.load_and_validate_data(variant_inputs)


class TestPredictionFloatRtab:
    """Regression tests for float_rtab handling in prediction (bug #3)."""

    def _pp(self, mock_model_path, float_rtab):
        pp = PredictionPipeline(model_path=mock_model_path)
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C"],
            "min_af": 0.01,
            "max_af": 0.99,
            "float_rtab": float_rtab,
        }
        return pp

    def test_preprocess_skips_af_for_float_rtab(self, mock_model_path):
        """A float_rtab model must NOT re-run AF filtering at predict time."""
        pp = self._pp(mock_model_path, float_rtab=True)
        X = csr_matrix(np.array([[0.3, 0.0, 1.2], [0.0, 0.5, 0.0]], dtype=float))
        names = ["gene_A", "gene_B", "gene_C"]

        with patch("bac_nortia.prediction.filter_by_af") as mock_af:
            X_proc = pp._preprocess_data(X, names, ["s1", "s2"])

        mock_af.assert_not_called()
        assert X_proc.shape == (2, 3)

    def test_preprocess_applies_af_when_not_float_rtab(self, mock_model_path):
        """A regular (non-float) model still applies AF filtering."""
        pp = self._pp(mock_model_path, float_rtab=False)
        X = csr_matrix(np.array([[1, 0, 1], [0, 1, 0]], dtype=float))
        names = ["gene_A", "gene_B", "gene_C"]

        with patch("bac_nortia.prediction.filter_by_af", return_value=(X, names)) as mock_af:
            pp._preprocess_data(X, names, ["s1", "s2"])

        mock_af.assert_called_once()

    def test_float_rtab_defaults_false_for_legacy_metadata(self, mock_model_path):
        """Models saved before the fix (no float_rtab key) behave as non-float."""
        pp = PredictionPipeline(model_path=mock_model_path)
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C"],
            "min_af": 0.01,
            "max_af": 0.99,
        }
        X = csr_matrix(np.array([[1, 0, 1], [0, 1, 0]], dtype=float))
        names = ["gene_A", "gene_B", "gene_C"]

        with patch("bac_nortia.prediction.filter_by_af", return_value=(X, names)) as mock_af:
            pp._preprocess_data(X, names, ["s1", "s2"])

        mock_af.assert_called_once()

    def test_float_rtab_forwarded_to_loader(self, mock_model_path):
        """load_and_validate_data must pass float_rtab down to the rtab loader."""
        pp = self._pp(mock_model_path, float_rtab=True)
        pp.training_metadata["feature_names"] = ["a"]

        with patch("bac_nortia.prediction.load_rtab_panfeed") as mock_loader:
            mock_loader.return_value = (csr_matrix(np.array([[1.0]])), ["a"], ["s1"])
            pp.load_and_validate_data([("rtab", "x.Rtab")])

        _, kwargs = mock_loader.call_args
        assert kwargs.get("float_rtab") is True