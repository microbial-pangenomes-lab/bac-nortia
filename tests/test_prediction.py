"""Tests for bac_nortia.prediction.PredictionPipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bac_nortia.prediction import PredictionPipeline


@pytest.fixture
def mock_model_metadata():
    """Training metadata of a binary classification model."""
    return {
        "model_type": "xgboost",
        "task_type": "binary",
        "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"],
        "min_af": 0.01,
        "max_af": 0.99,
    }


@pytest.fixture
def mock_model_path(tmp_path, mock_model_metadata):
    model_path = tmp_path / "mock_model"
    model_path.mkdir()
    
    metadata_path = model_path / "training_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(mock_model_metadata, f)
    
    model_file = model_path / "model"
    model_file.touch()
    
    clusters_file = model_path / "correlation_clusters.tsv"
    clusters_file.write_text("cluster_id\tfeature_name\n1\tgene_A\n1\tgene_B\n")
    
    return model_path


class TestPredictionPipelineInit:
    def test_init_with_valid_args(self, mock_model_path):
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
        pp = PredictionPipeline(model_path=str(mock_model_path))
        assert pp.model_path == mock_model_path
        assert pp.regions_path is None
        assert pp.allow_missing_variants is False


class TestPredictionPipelineLoadModelAndMetadata:
    def test_load_model_and_metadata_success(self, mock_model_path):
        pp = PredictionPipeline(model_path=mock_model_path)
        with patch("bac_nortia.prediction.get_model") as mock_get_model:
            mock_model_class = Mock()
            mock_get_model.return_value = mock_model_class
            
            pp.load_model_and_metadata()
            
            assert pp.training_metadata is not None
            assert pp.model is not None
            
            mock_get_model.assert_called_once_with("xgboost", task_type="binary")

    def test_load_model_and_metadata_missing_metadata(self, tmp_path):
        model_path = tmp_path / "mock_model_no_metadata"
        model_path.mkdir()
        # No training_metadata.json file
        pp = PredictionPipeline(model_path=model_path)
        with pytest.raises(FileNotFoundError, match="Training metadata not found"):
            pp.load_model_and_metadata()


class TestPredictionPipelineValidateFeatures:
    def test_validate_features_missing_variants_allow_missing(self, mock_model_path):
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=True)
        
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"]
        }
        
        new_features = ["gene_A", "gene_B"]  # Missing gene_C, gene_D
        
        with patch.object(logging.Logger, "warning") as mock_warning:
            pp._validate_features(new_features)
            assert mock_warning.called

    def test_validate_features_missing_variants_disallow_missing(self, mock_model_path):
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=False)
        
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"]
        }
        
        new_features = ["gene_A", "gene_B", "gene_C"]  # Missing gene_D
        
        with pytest.raises(ValueError, match="variant.*missing"):
            pp._validate_features(new_features)

    def test_validate_features_extra_features(self, mock_model_path):
        pp = PredictionPipeline(model_path=mock_model_path)
        
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"]
        }
        
        new_features = ["gene_A", "gene_B", "gene_C", "gene_D", "gene_E"]  # Extra gene_E
        
        with patch.object(logging.Logger, "info") as mock_info:
            pp._validate_features(new_features)
            assert mock_info.called


class TestPredictionPipelinePreprocessData:
    def test_preprocess_data_with_missing_variants_allowed(self, mock_model_path):
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=True)
        
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"],
            "min_af": 0.01,
            "max_af": 0.99
        }
        
        # 3 features; gene_D is missing
        X_sparse = csr_matrix(np.array([[1, 0, 1], [0, 1, 0]]))
        feature_names = ["gene_A", "gene_B", "gene_C"]
        sample_names = ["sample1", "sample2"]
        
        X_processed = pp._preprocess_data(X_sparse, feature_names, sample_names)

        assert isinstance(X_processed, np.ndarray)
        assert X_processed.shape == (2, 4)  # 2 samples, 4 training features
        # the missing feature is zero-filled
        assert np.all(X_processed[:, 3] == 0)

    def test_preprocess_data_with_missing_variants_disallowed(self, mock_model_path):
        pp = PredictionPipeline(model_path=mock_model_path, allow_missing_variants=False)
        
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C", "gene_D"],
            "min_af": 0.01,
            "max_af": 0.99
        }
        
        # 3 features; gene_D is missing
        X_sparse = csr_matrix(np.array([[1, 0, 1], [0, 1, 0]]))
        feature_names = ["gene_A", "gene_B", "gene_C"]
        sample_names = ["sample1", "sample2"]
        
        with pytest.raises(ValueError, match="feature 'gene_D' not found"):
            pp._preprocess_data(X_sparse, feature_names, sample_names)


class TestPredictionPipelineEdgeCases:
    def test_invalid_variant_type(self, mock_model_path):
        pp = PredictionPipeline(model_path=mock_model_path)
        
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
    """float_rtab handling at predict time (bug #3)."""

    def _pp(self, mock_model_path, float_rtab):
        pp = PredictionPipeline(model_path=mock_model_path)
        pp.training_metadata = {
            "feature_names": ["gene_A", "gene_B", "gene_C"],
            "min_af": 0.01,
            "max_af": 0.99,
            "float_rtab": float_rtab,
        }
        return pp

    def test_float_rtab_forwarded_to_loader(self, mock_model_path):
        """load_and_validate_data must pass float_rtab down to the rtab loader."""
        pp = self._pp(mock_model_path, float_rtab=True)
        pp.training_metadata["feature_names"] = ["a"]

        with patch("bac_nortia.prediction.load_rtab_panfeed") as mock_loader:
            mock_loader.return_value = (csr_matrix(np.array([[1.0]])), ["a"], ["s1"])
            pp.load_and_validate_data([("rtab", "x.Rtab")])

        _, kwargs = mock_loader.call_args
        assert kwargs.get("float_rtab") is True


class TestPredictionNoAFFilter:
    """predict loads exactly the training features; the new cohort is never AF-filtered."""

    def _pp(self, tmp_path, features):
        pp = PredictionPipeline(model_path=tmp_path)
        pp.training_metadata = {"feature_names": features, "min_af": 0.2, "max_af": 0.8}
        return pp

    def _rtab(self, tmp_path, rows, samples):
        p = tmp_path / "cohort.tsv"
        lines = ["pattern\t" + "\t".join(samples)]
        lines += [name + "\t" + "\t".join(map(str, vals)) for name, vals in rows]
        p.write_text("\n".join(lines) + "\n")
        return p

    def test_constant_and_rare_features_kept(self, tmp_path):
        # f_all is in every sample, f_none in none, f_rare below min_af: all must keep their values
        rows = [("f_all", [1, 1, 1, 1, 1]), ("f_none", [0, 0, 0, 0, 0]),
                ("f_rare", [1, 0, 0, 0, 0]), ("f_extra", [0, 1, 0, 1, 0])]
        p = self._rtab(tmp_path, rows, ["s1", "s2", "s3", "s4", "s5"])
        pp = self._pp(tmp_path, ["f_rare", "f_all", "f_none"])
        X, samples = pp.load_and_validate_data([("panfeed", str(p))])
        assert samples == ["s1", "s2", "s3", "s4", "s5"]
        np.testing.assert_array_equal(X[:, 0], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(X[:, 1], [1, 1, 1, 1, 1])
        np.testing.assert_array_equal(X[:, 2], [0, 0, 0, 0, 0])

    def test_single_sample(self, tmp_path):
        p = self._rtab(tmp_path, [("a", [1]), ("b", [0]), ("c", [1])], ["only"])
        pp = self._pp(tmp_path, ["c", "a", "b"])
        X, samples = pp.load_and_validate_data([("rtab", str(p))])
        assert samples == ["only"]
        np.testing.assert_array_equal(X, [[1, 1, 0]])

    def test_loader_gets_training_features(self, tmp_path):
        pp = self._pp(tmp_path, ["a", "b"])
        with patch("bac_nortia.prediction.load_rtab_panfeed") as mock_loader:
            mock_loader.return_value = (csr_matrix(np.array([[1.0, 0.0]])), ["a", "b"], ["s1"])
            pp.load_and_validate_data([("rtab", "x.Rtab")])
        _, kwargs = mock_loader.call_args
        assert kwargs["keep_features"] == {"a", "b"}
        assert "min_af" not in kwargs
