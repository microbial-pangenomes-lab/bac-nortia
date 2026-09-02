"""Prediction pipeline: load trained model and predict on new data."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from scipy.sparse import hstack, issparse

from bac_nortia.io.rtab_panfeed import load_rtab_panfeed
from bac_nortia.io.vcf import load_vcf
from bac_nortia.io.burden import load_burden
from bac_nortia.io.utils import align_samples, subset_matrix_to_samples
from bac_nortia.preprocessing.filtering import filter_by_af
from bac_nortia.preprocessing.correlation import CorrelationFilter
from bac_nortia.models.registry import get_model
from bac_nortia.evaluation.reports import save_predictions

logger = logging.getLogger(__name__)

LOADERS = {
    "rtab": lambda path, min_af, max_af, float_rtab=False, **kw: load_rtab_panfeed(path, min_af=min_af, max_af=max_af, float_rtab=float_rtab),
    "vcf": lambda path, min_af, max_af, **kw: load_vcf(path, min_af=min_af, max_af=max_af),
    "panfeed": lambda path, min_af, max_af, float_rtab=False, **kw: load_rtab_panfeed(path, min_af=min_af, max_af=max_af, float_rtab=float_rtab),
    "burden": lambda path, min_af, max_af, regions_path=None, **kw: load_burden(
        path, 
        regions_path=regions_path, 
        min_af=min_af, 
        max_af=max_af
    ),
}


class PredictionPipeline:
    """Pipeline for making predictions with a trained model."""

    def __init__(
        self,
        model_path: str | Path,
        regions_path: str | None = None,
        allow_missing_variants: bool = False,
    ):
        """Initialize prediction pipeline.

        Args:
            model_path: Path to trained model directory.
            regions_path: Optional path to regions TSV for burden analysis.
            allow_missing_variants: If True, warn for missing variants and ignore them.
                                  If False, crash when variants are missing.
        """
        self.model_path = Path(model_path)
        self.regions_path = regions_path
        self.allow_missing_variants = allow_missing_variants
        self.training_metadata = None
        self.model = None
        self.correlation_clusters = None

    def load_model_and_metadata(self) -> None:
        """Load trained model and training metadata."""
        logger.info("Loading model from %s", self.model_path)

        # Load training metadata
        metadata_path = self.model_path / "training_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Training metadata not found at {metadata_path}. "
                "This is required for prediction. Please ensure the model was saved with metadata."
            )

        with open(metadata_path) as f:
            self.training_metadata = json.load(f)

        logger.info("Model type: %s", self.training_metadata["model_type"])
        logger.info("Task type: %s", self.training_metadata["task_type"])
        logger.info("Training features: %d", len(self.training_metadata["feature_names"]))

        # Load the trained model
        model_class = get_model(
            self.training_metadata["model_type"],
            task_type=self.training_metadata["task_type"],
        )
        self.model = model_class.load(self.model_path / "model")

        # Load correlation clusters if present
        clusters_path = self.model_path / "correlation_clusters.tsv"
        if clusters_path.exists():
            self.correlation_clusters = CorrelationFilter.load(clusters_path)
            logger.info("Loaded correlation clusters: %d representatives", len(self.correlation_clusters.clusters))

    def load_and_validate_data(
        self,
        variant_inputs: list[tuple[str, str]],
    ) -> tuple[np.ndarray, list[str]]:
        """Load and validate variant data.

        Args:
            variant_inputs: List of (type, path) tuples for variant files.

        Returns:
            (X, sample_names) where X is the preprocessed feature matrix.
        """
        # Load variant files
        matrices = []
        all_feature_names = []
        sample_lists = []

        min_af = self.training_metadata["min_af"]
        max_af = self.training_metadata["max_af"]
        float_rtab = self.training_metadata.get("float_rtab", False)

        for vtype, vpath in variant_inputs:
            logger.info("Loading variant: %s from %s", vtype, vpath)
            if vtype == "burden":
                if self.regions_path is None:
                    raise ValueError("Burden variant type requires regions_path")
                mat, feat_names, samp_names = load_burden(
                    vpath, self.regions_path, min_af=min_af, max_af=max_af
                )
            else:
                loader = LOADERS[vtype]
                mat, feat_names, samp_names = loader(
                    vpath, min_af=min_af, max_af=max_af, float_rtab=float_rtab
                )

            logger.info("  Loaded: %d samples x %d features", mat.shape[0], mat.shape[1])
            matrices.append((mat, feat_names, samp_names))
            sample_lists.append(samp_names)

        # Align samples across all variant files
        common_samples = align_samples(*sample_lists)
        logger.info("Common samples across all inputs: %d", len(common_samples))

        if len(common_samples) == 0:
            raise ValueError("No common samples found across variant files")

        aligned_matrices = []
        for mat, feat_names, samp_names in matrices:
            mat_aligned = subset_matrix_to_samples(mat, samp_names, common_samples)
            aligned_matrices.append((mat_aligned, feat_names))

        # Horizontal stack if multiple variant files
        if len(aligned_matrices) == 1:
            X_sparse = aligned_matrices[0][0]
            feature_names = aligned_matrices[0][1]
        else:
            X_sparse = hstack([m for m, _ in aligned_matrices], format="csr")
            feature_names = []
            for _, fn in aligned_matrices:
                feature_names.extend(fn)

        logger.info("Combined matrix: %d samples x %d features", X_sparse.shape[0], X_sparse.shape[1])

        # Validate feature names against training data
        self._validate_features(feature_names)

        # Apply same preprocessing as training
        X_processed = self._preprocess_data(X_sparse, feature_names, common_samples)

        return X_processed, common_samples

    def _validate_features(self, new_feature_names: list[str]) -> None:
        """Validate that new data contains all features from training.

        Args:
            new_feature_names: Feature names from the prediction dataset.

        Raises:
            ValueError: If required features are missing and allow_missing_variants=False.
        """
        training_feat_set = set(self.training_metadata["feature_names"])
        new_feat_set = set(new_feature_names)

        # Check for missing features
        missing_features = training_feat_set - new_feat_set

        if missing_features:
            n_missing = len(missing_features)
            msg = (
                f"{n_missing} variant(s) from training are missing in the prediction dataset:\n"
                + "\n".join(f"  - {f}" for f in sorted(missing_features)[:10])
            )
            if n_missing > 10:
                msg += f"\n  ... and {n_missing - 10} more"

            if self.allow_missing_variants:
                logger.warning(
                    "Missing variants will be ignored (allow_missing_variants=True):\n%s",
                    "\n".join(f"  - {f}" for f in sorted(missing_features)[:10])
                    + (f"\n  ... and {n_missing - 10} more" if n_missing > 10 else ""),
                )
            else:
                raise ValueError(
                    f"{msg}\n\n"
                    "To allow prediction with missing variants (treating them as absent), "
                    "use the --allow-missing-variants flag."
                )

        # Warn about extra features (will be ignored)
        extra_features = new_feat_set - training_feat_set
        if extra_features:
            logger.info(
                "%d variant(s) in the prediction dataset were not used during training "
                "and will be ignored.",
                len(extra_features),
            )

    def _preprocess_data(
        self,
        X_sparse,
        feature_names: list[str],
        sample_names: list[str],
    ) -> np.ndarray:
        """Preprocess data to match training preprocessing.

        Args:
            X_sparse: Sparse feature matrix.
            feature_names: Feature names matching columns of X_sparse.
            sample_names: Sample names.

        Returns:
            Preprocessed dense matrix ready for prediction.
        """
        # Apply AF filtering with training parameters
        min_af = self.training_metadata["min_af"]
        max_af = self.training_metadata["max_af"]
        float_rtab = self.training_metadata.get("float_rtab", False)

        if float_rtab:
            logger.info("Skipping AF filtering (float_rtab model)")
            X_filtered, feat_filtered = X_sparse, feature_names
        else:
            logger.info("Applying AF filtering (%.3f-%.3f)", min_af, max_af)
            X_filtered, feat_filtered = filter_by_af(X_sparse, feature_names, min_af, max_af)
            logger.info("After AF filtering: %d features", len(feat_filtered))

        # Build a map of feature name to column index after AF filtering
        feat_to_idx = {name: i for i, name in enumerate(feat_filtered)}

        # Get training features in the exact order they were used for training
        training_features = list(self.training_metadata["feature_names"])
        n_training_features = len(training_features)

        # Build the feature matrix with zero-filling for missing features
        n_samples = X_filtered.shape[0]
        X_dense = np.zeros((n_samples, n_training_features), dtype=np.float64)

        if self.allow_missing_variants:
            # Fill in available features, zero-fill missing ones
            missing_features = []
            for i, feat_name in enumerate(training_features):
                if feat_name in feat_to_idx:
                    if issparse(X_filtered):
                        X_dense[:, i] = np.asarray(X_filtered[:, feat_to_idx[feat_name]].todense()).ravel()
                    else:
                        X_dense[:, i] = X_filtered[:, feat_to_idx[feat_name]]
                else:
                    missing_features.append(feat_name)

            if missing_features:
                logger.info(
                    "Zero-filled %d missing variant(s) from training features",
                    len(missing_features),
                )
        else:
            # All features should be present - verify and fill
            for i, feat_name in enumerate(training_features):
                if feat_name not in feat_to_idx:
                    raise ValueError(
                        f"Feature '{feat_name}' from training not found in prediction data after AF filtering. "
                        "This should have been caught in validation."
                    )
                if issparse(X_filtered):
                    X_dense[:, i] = np.asarray(X_filtered[:, feat_to_idx[feat_name]].todense()).ravel()
                else:
                    X_dense[:, i] = X_filtered[:, feat_to_idx[feat_name]]

        logger.info("Final feature matrix for prediction: %d samples x %d features", X_dense.shape[0], X_dense.shape[1])

        return X_dense

    def predict(
        self,
        variant_inputs: list[tuple[str, str]],
        output_path: str | Path,
    ) -> None:
        """Run prediction pipeline.

        Args:
            variant_inputs: List of (type, path) tuples for variant files.
            output_path: Path to save predictions TSV.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Load model and metadata
        self.load_model_and_metadata()

        # Load and validate data
        X, sample_names = self.load_and_validate_data(variant_inputs)

        # Make predictions
        logger.info("Making predictions...")
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)

        # Models trained before threshold tuning have no stored cut-off and keep
        # whatever the wrapper's predict() does.
        threshold = self.training_metadata.get("decision_threshold")
        if (self.training_metadata["task_type"] == "binary"
                and y_proba is not None and threshold is not None):
            logger.info("Applying the training decision threshold: %.4f", float(threshold))
            y_pred = (np.asarray(y_proba) >= float(threshold)).astype(int)

        # Save predictions
        save_predictions(
            y_true=np.zeros_like(y_pred),  # No true labels for prediction
            y_pred=y_pred,
            y_proba=y_proba,
            sample_names=sample_names,
            path=output_path,
        )

        logger.info("Predictions saved to %s", output_path)

        # Print summary
        n_samples = len(sample_names)
        if self.training_metadata["task_type"] == "binary":
            n_pos = int(np.sum(y_pred == 1))
            n_neg = n_samples - n_pos
            logger.info(
                "Prediction summary: %d samples, %d predicted positive, %d predicted negative",
                n_samples,
                n_pos,
                n_neg,
            )
        else:
            mean_pred = float(np.mean(y_pred))
            std_pred = float(np.std(y_pred))
            logger.info(
                "Prediction summary: %d samples, mean prediction=%.4f, std=%.4f",
                n_samples,
                mean_pred,
                std_pred,
            )
