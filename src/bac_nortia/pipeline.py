"""Full pipeline orchestrator: ties data loading through evaluation."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, issparse

from bac_nortia.config import NortiaConfig
from bac_nortia.io.phenotype import load_phenotypes
from bac_nortia.io.rtab_panfeed import load_rtab_panfeed
from bac_nortia.io.filtered_matrix import read_filtered_matrix
from bac_nortia.io.vcf import load_vcf
from bac_nortia.io.burden import load_burden
from bac_nortia.io.utils import align_samples, subset_matrix_to_samples
from bac_nortia.preprocessing.correlation import CorrelationFilter, fit_correlation_filter
from bac_nortia.preprocessing.splitting import split_data, split_data_grouped, DataSplit
from bac_nortia.models.registry import get_model
from bac_nortia.models.tuning import tune_model
from bac_nortia.evaluation.metrics import compute_metrics
from bac_nortia.evaluation.threshold import select_threshold
from bac_nortia.evaluation.reports import save_predictions, save_confusion_matrix, save_metrics_summary
from bac_nortia.interpretation.shap_analysis import compute_shap_values, get_shap_importance, plot_shap_summary
from bac_nortia.interpretation.cluster_recovery import (
    recover_cluster_members,
    apply_importance_threshold,
    get_unique_important_features,
)

logger = logging.getLogger(__name__)

LOADERS = {
    "rtab": lambda path, min_af, max_af, float_rtab=False, n_jobs=1, **kw: load_rtab_panfeed(path, min_af=min_af, max_af=max_af, float_rtab=float_rtab, n_jobs=n_jobs),
    "vcf": lambda path, min_af, max_af, **kw: load_vcf(path, min_af=min_af, max_af=max_af),
    "panfeed": lambda path, min_af, max_af, float_rtab=False, n_jobs=1, **kw: load_rtab_panfeed(path, min_af=min_af, max_af=max_af, float_rtab=float_rtab, n_jobs=n_jobs),
    "burden": lambda path, min_af, max_af, regions_path=None, **kw: load_burden(
        path, 
        regions_path=regions_path, 
        min_af=min_af, 
        max_af=max_af
    ),
}


class NortiaPipeline:
    """Orchestrates the full bac-nortia pipeline."""

    def __init__(
        self,
        config: NortiaConfig,
        regions_path: str | None = None,
        clusters_path: str | None = None,
        skip_shap: bool = False,
        save_variants: bool = False,
        float_rtab: bool = False,
        skip_test_split: bool = False,
    ):
        self.config = config
        self.regions_path = regions_path
        self.clusters_path = clusters_path
        self.skip_shap = skip_shap
        self.save_variants = save_variants
        self.float_rtab = float_rtab
        self.skip_test_split = skip_test_split
        
    def run(self) -> None:
        config = self.config
        out_dir = Path(config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(out_dir / "pipeline.log"),
            ],
        )

        if self.float_rtab:
            logger.info("rtab variant file is not assumed to be binary (e.g. embeddings).")

        # --- Step 1: Load phenotype ---
        logger.info("Loading phenotype from %s", config.phenotype_path)
        phenotype = load_phenotypes(config.phenotype_path, column=config.phenotype_column)
        unique_vals = phenotype.unique()
        task_type = "binary" if set(unique_vals).issubset({0, 1, 0.0, 1.0}) else "continuous"
        logger.info("Task type: %s (%d samples, %d unique values)", task_type, len(phenotype), len(unique_vals))

        # --- Step 2: Load variant files ---
        dump_dir = out_dir if self.save_variants else Path("temp")
        filtered_matrix_path = dump_dir / "filtered_matrix.tsv.gz"
        loaded_from_cache = filtered_matrix_path.exists() and self.save_variants

        if loaded_from_cache:
            logger.info("Found existing filtered matrix at %s. Loading and skipping cleanup...", filtered_matrix_path)
            variants_matrix_filtered = read_filtered_matrix(filtered_matrix_path)

            X_dense = variants_matrix_filtered.values
            feature_names = variants_matrix_filtered.columns.tolist()
            common_samples = variants_matrix_filtered.index.tolist()

            corr_filter = CorrelationFilter(threshold=config.correlation_threshold)
            cluster_path = dump_dir / "correlation_clusters.tsv"
            if cluster_path.exists():
                corr_filter = CorrelationFilter.load(cluster_path)
        else:
            if self.float_rtab:
                for vtype, _ in config.variant_inputs:
                    if vtype != "rtab":
                        raise ValueError(f"--float-rtab is only supported for 'rtab' format. Received: {vtype}")

            matrices = []
            sample_lists = [list(phenotype.index)]

            for vtype, vpath in config.variant_inputs:
                logger.info("Loading variant: %s from %s", vtype, vpath)
                loader = LOADERS[vtype]

                kwargs = {
                    "min_af": config.min_af,
                    "max_af": config.max_af,
                    "float_rtab": self.float_rtab,
                    "n_jobs": config.n_jobs,
                }
                if vtype == "burden":
                    if self.regions_path is None:
                        raise ValueError("Burden variant type requires --regions path")
                    kwargs["regions_path"] = self.regions_path

                mat, feat_names, samp_names = loader(vpath, **kwargs)

                logger.info("  Loaded: %d samples x %d features", mat.shape[0], mat.shape[1])
                matrices.append((mat, feat_names, samp_names))
                sample_lists.append(samp_names)

            # --- Step 3: Align samples ---
            common_samples = align_samples(*sample_lists)
            logger.info("Common samples across all inputs: %d", len(common_samples))

            if len(common_samples) == 0:
                raise ValueError("No common samples found across phenotype and variant files")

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

        phenotype = phenotype.loc[common_samples]
        y = phenotype.values.astype(np.float64)

        # --- Step 4: Train/val/test split ---
        stratify = config.stratify_split and task_type == "binary"
        actual_test_size = 0.0 if self.skip_test_split else config.test_size
        if self.skip_test_split:
            logger.info("Skipping internal test split")

        split_placeholder = np.zeros((len(y), 1), dtype=np.float32)
        if self.clusters_path is not None:
            logger.info("Loading clusters from %s", self.clusters_path)
            clusters_df = pd.read_csv(self.clusters_path, sep="\t", header=None, names=["Sample", "Cluster"])
            cluster_map = dict(zip(clusters_df["Sample"], clusters_df["Cluster"]))
            logger.info("Applying Grouped Split: ensuring clusters do not overlap")
            groups = np.array([cluster_map.get(name, name) for name in list(phenotype.index)])
            idx_split = split_data_grouped(
                split_placeholder, y,
                groups=groups,
                test_size=actual_test_size,
                val_size=config.val_size,
                seed=config.random_seed,
                stratify=stratify,
            )
        else:
            idx_split = split_data(
                split_placeholder, y,
                test_size=actual_test_size,
                val_size=config.val_size,
                stratify=stratify,
                seed=config.random_seed,
            )
        train_idx, val_idx, test_idx = idx_split.train_idx, idx_split.val_idx, idx_split.test_idx

        # --- Step 5: Correlation filtering ---
        if not loaded_from_cache:
            logger.info("Correlation filtering (threshold: %.2f)", config.correlation_threshold)
            corr_filter = fit_correlation_filter(
                X_sparse[train_idx], feature_names,
                threshold=config.correlation_threshold,
                chunk_size=config.correlation_chunk_size,
                use_gpu=config.use_gpu,
            )
            X_dense = corr_filter.transform(X_sparse)
            feature_names = corr_filter.kept_names
            logger.info("After correlation filtering: %d features (%d clusters)",
                        len(feature_names), len(corr_filter.clusters))

            corr_filter.save(out_dir / "correlation_clusters.tsv")

            if self.save_variants:
                dump_dir.mkdir(parents=True, exist_ok=True)
                variants_matrix_filtered = pd.DataFrame(
                    X_dense,
                    index=common_samples,
                    columns=feature_names,
                )
                variants_matrix_filtered.to_csv(filtered_matrix_path, sep="\t", compression="gzip")
                corr_filter.save(dump_dir / "correlation_clusters.tsv")
                logger.info("Filtered matrix saved to %s", filtered_matrix_path)

        split = DataSplit(
            X_train=X_dense[train_idx],
            X_val=X_dense[val_idx],
            X_test=X_dense[test_idx],
            y_train=y[train_idx],
            y_val=y[val_idx],
            y_test=y[test_idx],
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )
        logger.info("Split: train=%d, val=%d, test=%d",
                    len(split.y_train), len(split.y_val), len(split.y_test))

        # --- Step 7: Optuna tuning + final training ---
        model_kwargs = {"n_jobs": config.n_jobs,
                        "use_gpu": getattr(config, "use_gpu", False)}
        if config.model == "tabpfn":
            model_kwargs["max_features"] = config.tabpfn_max_features
        elif config.model == "tabicl":
            model_kwargs["max_features"] = config.tabicl_max_features

        logger.info("Tuning %s with %d Optuna trials", config.model, config.n_optuna_trials)
        best_model, study = tune_model(
            model_name=config.model,
            X_train=split.X_train,
            y_train=split.y_train,
            task_type=task_type,
            n_trials=config.n_optuna_trials,
            cv_folds=config.cv_folds,
            seed=config.random_seed,
            hyperparams_config=config.model_hyperparams,
            **model_kwargs,
        )

        # Refit with early stopping on validation set
        logger.info("Refitting with validation set for early stopping")
        best_model.fit(split.X_train, split.y_train, split.X_val, split.y_val)

        # Save best params
        best_params = study.best_trial.params
        pd.DataFrame([best_params]).to_csv(out_dir / "best_params.tsv", sep="\t", index=False)

        # --- Step 8: Pick the decision threshold on the validation split ---
        threshold = float(config.decision_threshold)
        if task_type == "binary":
            threshold = select_threshold(
                split.y_val,
                best_model.predict_proba(split.X_val),
                strategy=config.threshold_strategy,
                fixed=config.decision_threshold,
            )

        # --- Step 9: Evaluate on all splits ---
        all_metrics = {}
        sample_names = list(phenotype.index)

        # Dynamically define splits to evaluate to avoid errors when test set is empty
        splits_to_evaluate = [
            ("train", split.X_train, split.y_train, split.train_idx),
            ("val", split.X_val, split.y_val, split.val_idx)
        ]
        
        # Only process the test split if it was not skipped and has samples
        if not self.skip_test_split and len(split.y_test) > 0:
            splits_to_evaluate.append(("test", split.X_test, split.y_test, split.test_idx))

        for split_name, X_split, y_split, idx in splits_to_evaluate:
            y_proba = best_model.predict_proba(X_split)
            if task_type == "binary" and y_proba is not None:
                y_pred = (np.asarray(y_proba) >= threshold).astype(int)
            else:
                y_pred = best_model.predict(X_split)

            metrics = compute_metrics(y_split, y_pred, y_proba, task_type)
            all_metrics[split_name] = metrics

            split_samples = [sample_names[i] for i in idx]
            save_predictions(y_split, y_pred, y_proba, split_samples,
                        out_dir / f"predictions_{split_name}.tsv")

            if task_type == "binary":
                save_confusion_matrix(y_split, y_pred,
                                    out_dir / f"confusion_matrix_{split_name}.png")

            logger.info("%s metrics: %s", split_name,
                    ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        if task_type == "binary":
            all_metrics["model"] = {"decision_threshold": threshold}

        save_metrics_summary(all_metrics, out_dir / "metrics.tsv")

        # --- Step 10: SHAP analysis ---
        if not self.skip_shap:
            logger.info("Computing SHAP values")
            try:
                # Use validation set for SHAP if test split is skipped or empty
                shap_data = split.X_test if not self.skip_test_split and len(split.y_test) > 0 else split.X_val
                
                shap_values, shap_names = compute_shap_values(
                    best_model, shap_data, feature_names,
                    max_samples=config.shap_max_samples,
                )

                importance = get_shap_importance(shap_values, shap_names)
                importance.to_csv(out_dir / "shap_importance.tsv", sep="\t", index=False)

                plot_shap_summary(
                    shap_values, shap_data, shap_names,
                    out_dir / "shap_summary.png",
                    top_n=config.shap_top_n,
                )

                # Cluster recovery with specified strategy
                logger.info("Recovering feature importance with cluster handling: %s", config.shap_cluster_handling)
                importance_with_clusters = recover_cluster_members(
                    importance, corr_filter, top_n=config.shap_top_n,
                    strategy=config.shap_cluster_handling,
                )

                # Apply importance threshold if configured
                importance_export = importance_with_clusters
                if config.shap_importance_threshold is not None:
                    logger.info("Filtering features by SHAP threshold: %.6f", config.shap_importance_threshold)
                    importance_export = apply_importance_threshold(
                        importance_with_clusters, config.shap_importance_threshold
                    )
                    logger.info("Features above threshold: %d", len(importance_export))

                # Save feature importance with clusters
                importance_export.to_csv(
                    out_dir / "feature_importance_with_clusters.tsv", sep="\t", index=False,
                )

                # Save complete important features list if configured
                if config.export_all_important_features and config.shap_cluster_handling == "expand":
                    importance_export.to_csv(
                        out_dir / "important_features.tsv", sep="\t", index=False,
                    )
                    logger.info("Exported %d important features (including dropped cluster members)",
                            len(importance_export))

                logger.info("SHAP analysis complete")
            except Exception as e:
                logger.warning("SHAP analysis failed: %s", e)

        # --- Step 11: Save model ---
        if config.save_model:
            # Save training metadata
            training_metadata = {
                "model_type": config.model,
                "task_type": task_type,
                "feature_names": feature_names,
                "min_af": config.min_af,
                "max_af": config.max_af,
                "correlation_threshold": config.correlation_threshold,
                "float_rtab": self.float_rtab,
                "decision_threshold": threshold,
                "threshold_strategy": config.threshold_strategy,
            }
            metadata_path = out_dir / "training_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(training_metadata, f, indent=2)
            logger.info("Training metadata saved to %s", metadata_path)

            # Save model
            best_model.save(out_dir / "model")
            logger.info("Model saved to %s", out_dir / "model")

        logger.info("Pipeline complete. Results in %s", out_dir)
