"""Training pipeline from data loading to evaluation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from bac_nortia import __version__
from bac_nortia.config import NortiaConfig
from bac_nortia.log import setup_logging
from bac_nortia.io.phenotype import drop_duplicate_samples, load_phenotypes
from bac_nortia.io.rtab_panfeed import load_rtab_panfeed
from bac_nortia.io.filtered_matrix import read_filtered_matrix, write_filtered_matrix
from bac_nortia.io.vcf import load_vcf
from bac_nortia.io.burden import load_burden
from bac_nortia.io.utils import align_samples, stack_columns, subset_matrix_to_samples
from bac_nortia.preprocessing.correlation import CorrelationFilter, fit_correlation_filter
from bac_nortia.preprocessing.splitting import split_data, split_data_grouped, DataSplit
from bac_nortia.models.registry import get_model
from bac_nortia.models.tuning import tune_model
from bac_nortia.evaluation.metrics import compute_metrics
from bac_nortia.evaluation.threshold import select_threshold
from bac_nortia.evaluation.reports import save_predictions, save_confusion_matrix, save_metrics_summary
from bac_nortia.interpretation.shap_analysis import (
    aggregate_shap, compute_shap_values, get_shap_importance, plot_shap_summary,
)
from bac_nortia.interpretation.feature_labels import (
    aggregation_groups, check_label_inputs, resolve_labels, wants_labels, warn_unlabelled,
)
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


def log_memory(step: str) -> None:
    """Log current (Linux only) and peak resident memory."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / (1 << 30) if sys.platform == "darwin" else peak / (1 << 20)  # bytes vs KiB
    rss = ""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = f"RSS {int(line.split()[1]) / (1 << 20):.1f} GB, "
                    break
    except OSError:
        pass
    logger.info("Memory after %s: %speak %.1f GB", step, rss, peak_gb)


# inputs a saved matrix was made from
FILTERED_MATRIX_NAME = "filtered_matrix.tsv.gz"
CLUSTERS_NAME = "correlation_clusters.tsv"
CACHE_SETTINGS_NAME = "filtered_matrix.settings.json"
CACHE_FORMAT = 1


def _file_id(path) -> dict:
    p = Path(path)
    try:
        st = p.stat()
    except FileNotFoundError:
        return {"path": str(p.resolve()), "missing": True}
    return {"path": str(p.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def samples_digest(names) -> str:
    """Digest of a set of sample names (order does not matter)."""
    h = hashlib.sha256()
    for name in sorted(str(n) for n in names):
        h.update(name.encode())
        h.update(b"\0")
    return h.hexdigest()


def _same_setting(current, saved) -> bool:
    if isinstance(current, dict) and current.get("missing"):
        # a deleted input can only be checked by path
        return isinstance(saved, dict) and all(
            saved.get(k) == v for k, v in current.items() if k != "missing")
    if isinstance(current, list):
        return (isinstance(saved, list) and len(current) == len(saved)
                and all(_same_setting(c, s) for c, s in zip(current, saved)))
    return current == saved


def read_cache_settings(path: Path, inputs: dict) -> dict:
    """Read saved settings; ValueError if missing, bad or changed."""
    resave = "run once with --save-variants (without --load-variants) to save them again"
    try:
        saved = json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(f"--load-variants: {path} not found; {resave}") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"--load-variants: cannot read {path} ({e}); {resave}") from None
    if not isinstance(saved, dict) or saved.get("format") != CACHE_FORMAT:
        raise ValueError(f"--load-variants: {path} has an unknown format; {resave}")

    current = json.loads(json.dumps(inputs))  # tuples -> lists, as saved
    old = saved.get("inputs") or {}
    changed = sorted(k for k in set(current) | set(old)
                     if not _same_setting(current.get(k), old.get(k)))
    if changed:
        raise ValueError(f"--load-variants: the variants in {path.parent} were saved with other "
                         f"inputs or settings (changed: {', '.join(changed)}); {resave}")
    gone = [v["path"] for v in [*current.get("variant_inputs", []), current.get("regions")]
            if isinstance(v, dict) and v.get("missing")]
    if gone:
        logger.warning("Input files no longer exist, so the saved variants are used "
                       "without checking their contents: %s", ", ".join(gone))
    return saved


def log_lineage_summary(split_grouped: bool, cv_scheme: str) -> None:
    """Log where --clusters kept lineages apart."""
    if not split_grouped:
        logger.warning("Lineages kept apart: none (random split and tuning CV)")
    elif "grouped" in cv_scheme:
        logger.info("Lineages kept apart: train/val/test split and tuning CV")
    else:
        logger.warning("Lineages kept apart: train/val/test split only (tuning CV: %s folds)", cv_scheme)


def check_final_model(model, X_train, task_type: str, threshold: float, all_constant: bool) -> bool:
    """Warn if the final model is constant; True if so."""
    proba = model.predict_proba(X_train) if task_type == "binary" else None
    values = np.asarray(proba if proba is not None else model.predict(X_train), dtype=float).ravel()
    if np.ptp(values) < 1e-6:
        logger.warning(
            "The final model predicts the same value (%.4g) for every training sample: metrics are "
            "at chance and all SHAP values are 0. Likely causes: too few samples, leaf-size settings "
            "too large for the data%s. Try --model-params (e.g. lightgbm:min_child_samples=5), "
            "more --n-optuna-trials or another --model", values[0],
            ", every tuning trial was constant" if all_constant else "")
        return True
    if task_type == "binary" and proba is not None and len(np.unique(values >= threshold)) == 1:
        logger.warning("The final model puts every training sample in one class at threshold %.2f",
                       threshold)
    return False


def write_cache_settings(path: Path, inputs: dict, samples, train_samples) -> None:
    path.write_text(json.dumps({
        "format": CACHE_FORMAT,
        "inputs": inputs,
        "samples": [str(s) for s in samples],
        "train_samples": samples_digest(train_samples),
    }, indent=1))


def save_selected_features(model, feature_names, clusters, path) -> None:
    """Write the model's selected features with scores and cluster members."""
    cols = model.explain_columns()
    scores = model.selection_scores
    rows = []
    for i, score in zip(cols, scores):
        name = feature_names[i]
        members = clusters.get(name, [])
        rows.append((name, float(score), len(members), ",".join(members)))
    df = pd.DataFrame(rows, columns=["feature", "mutual_information", "n_cluster_members", "cluster_members"])
    df = df.sort_values("mutual_information", ascending=False, kind="stable").reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    df.to_csv(path, sep="\t", index=False)
    logger.info("Selected features saved to %s", path)


def _unique_join(values) -> str:
    """Distinct non-empty values, in order, joined by '; '."""
    return "; ".join(dict.fromkeys(v for v in values if isinstance(v, str) and v))


class NortiaPipeline:
    """End-to-end training pipeline."""

    def __init__(
        self,
        config: NortiaConfig,
        regions_path: str | None = None,
        clusters_path: str | None = None,
        skip_shap: bool = False,
        save_variants: bool = False,
        float_rtab: bool = False,
        load_variants: str | None = None,
    ):
        self.config = config
        self.regions_path = regions_path
        self.clusters_path = clusters_path
        self.skip_shap = skip_shap
        self.save_variants = save_variants
        # load dir: "" = output dir, None = no loading
        self.load_variants = load_variants
        self.float_rtab = float_rtab

    def _cache_inputs(self) -> dict:
        config = self.config
        uses_regions = any(vtype == "burden" for vtype, _ in config.variant_inputs)
        return {
            "variant_inputs": [{"type": vtype, **_file_id(vpath)} for vtype, vpath in config.variant_inputs],
            "regions": _file_id(self.regions_path) if uses_regions and self.regions_path else None,
            "phenotype": {**_file_id(config.phenotype_path), "column": config.phenotype_column},
            "min_af": config.min_af,
            "max_af": config.max_af,
            "float_rtab": self.float_rtab,
            "correlation_threshold": config.correlation_threshold,
        }

    def _load_variants(self, phenotype: pd.Series):
        """Load, align and stack variant inputs; returns (X, feature_names, samples)."""
        config = self.config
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

        common_samples = align_samples(*sample_lists)
        logger.info("Common samples across all inputs: %d", len(common_samples))

        if len(common_samples) == 0:
            raise ValueError("No common samples found across phenotype and variant files")

        aligned_matrices = []
        while matrices:
            # pop to free each input once aligned
            mat, feat_names, samp_names = matrices.pop(0)
            mat_aligned = subset_matrix_to_samples(mat, samp_names, common_samples)
            del mat
            aligned_matrices.append((mat_aligned, feat_names))

        if len(aligned_matrices) == 1:
            X_sparse = aligned_matrices[0][0]
            feature_names = aligned_matrices[0][1]
        else:
            X_sparse = stack_columns([m for m, _ in aligned_matrices])
            feature_names = []
            for _, fn in aligned_matrices:
                feature_names.extend(fn)
        aligned_matrices = None

        logger.info("Combined matrix: %d samples x %d features", X_sparse.shape[0], X_sparse.shape[1])
        return X_sparse, feature_names, common_samples

    def _split(self, phenotype: pd.Series, stratify: bool, test_size: float):
        """Split phenotype samples; returns (groups or None, index split)."""
        config = self.config
        y = phenotype.values.astype(np.float64)
        split_placeholder = np.zeros((len(y), 1), dtype=np.float32)
        if self.clusters_path is None:
            return None, split_data(
                split_placeholder, y,
                test_size=test_size,
                val_size=config.val_size,
                stratify=stratify,
                seed=config.random_seed,
            )
        logger.info("Loading clusters from %s", self.clusters_path)
        clusters_df = pd.read_csv(self.clusters_path, sep="\t", header=None, names=["Sample", "Cluster"],
                                  dtype=str, keep_default_na=False)
        clusters_df = drop_duplicate_samples(clusters_df.set_index("Sample"),
                                             f"Clusters file {self.clusters_path}")
        cluster_map = dict(zip(clusters_df.index, clusters_df["Cluster"]))
        n_missing = sum(name not in cluster_map for name in phenotype.index)
        if n_missing:
            logger.warning("%d of %d samples not in clusters file, each is its own group",
                           n_missing, len(phenotype))
        logger.info("Applying Grouped Split: ensuring clusters do not overlap")
        # Prefix unmatched samples so they can't collide with a cluster label.
        groups = np.array([cluster_map.get(name, "sample:" + name) for name in phenotype.index])
        return groups, split_data_grouped(
            split_placeholder, y,
            groups=groups,
            test_size=test_size,
            val_size=config.val_size,
            seed=config.random_seed,
            stratify=stratify,
        )

    def _feature_labels(self, top, exported, feature_names, split, samples, out_dir):
        """(feature -> readable label, label table); full panfeed traceback for top,
        gene level for the rest."""
        config = self.config
        if not wants_labels(config):
            return {}, None
        logger.info("Labelling SHAP features")
        column = {name: j for j, name in enumerate(feature_names)}
        patterns = {}
        for name in top:
            j = column.get(name)
            if j is None:
                continue
            vector = np.zeros(len(samples), dtype=np.uint8)
            for X, idx in ((split.X_train, split.train_idx), (split.X_val, split.val_idx),
                           (split.X_test, split.test_idx)):
                if len(idx):
                    vector[idx] = np.asarray(X[:, j]).ravel() > 0
            patterns[name] = vector
        try:
            table = resolve_labels(top + exported, patterns, list(samples), config,
                                   seed=config.random_seed or 0)
        except Exception as e:
            logger.warning("Feature labelling failed, keeping feature ids: %s", e)
            return {}, None
        logger.info("Labelled %d features (%d resolved)", len(table),
                    int((table["label"] != table["feature"]).sum()))
        warn_unlabelled(table)
        return dict(zip(table["feature"], table["label"])), table

    def _aggregated_shap(self, labelled, shap_values, shap_data, shap_names, out_dir) -> dict:
        """SHAP summed per variant (else per gene) over the labelled features.

        Writes shap_importance_aggregated.tsv and shap_summary_aggregated.png;
        returns feature -> group for shap_importance.tsv.
        """
        try:
            groups = aggregation_groups(labelled)
            values, colour, names, agg = aggregate_shap(shap_values, shap_data, shap_names, groups)
            summary = agg[agg["colour"]].rename(columns={
                "group_rank": "rank", "group_mean_abs_shap": "mean_abs_shap_summed",
                "feature": "colour_feature", "wild_type_kmer": "colour_flipped"})
            summary = summary[["rank", "group", "n_features", "mean_abs_shap_summed",
                               "colour_feature", "colour_flipped"]].copy()
            summary.insert(2, "annotation", summary["group"].map(
                agg.merge(labelled[["feature", "annotation"]], on="feature", how="left")
                .groupby("group")["annotation"].agg(_unique_join)))
            summary["features"] = summary["group"].map(agg.groupby("group")["feature"].agg(",".join))
            summary.to_csv(out_dir / "shap_importance_aggregated.tsv", sep="\t", index=False)
            plot_shap_summary(values, colour, names, out_dir / "shap_summary_aggregated.png",
                              top_n=self.config.shap_top_n)
            logger.info("Aggregated SHAP: %d features in %d groups (%d with several features)",
                        len(agg), len(summary), int((summary["n_features"] > 1).sum()))
            return dict(zip(agg["feature"], agg["group"]))
        except Exception as e:
            logger.warning("Aggregated SHAP plot failed: %s", e)
            return {}

    def run(self) -> None:
        config = self.config
        # Check before any data is loaded.
        if config.n_optuna_trials < 1:
            raise ValueError(f"n_optuna_trials must be at least 1, got {config.n_optuna_trials}")
        if config.cv_folds < 2:
            raise ValueError(f"cv_folds must be at least 2, got {config.cv_folds}")
        if config.test_size < 0 or config.val_size < 0 or config.test_size + config.val_size >= 1:
            raise ValueError(f"test_size and val_size must be >= 0 and sum to less than 1, "
                             f"got {config.test_size} and {config.val_size}")
        check_label_inputs(config)
        out_dir = Path(config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        setup_logging(out_dir / "pipeline.log")

        if self.float_rtab:
            logger.info("rtab variant file is not assumed to be binary (e.g. embeddings).")

        logger.info("Loading phenotype from %s", config.phenotype_path)
        phenotype = load_phenotypes(config.phenotype_path, column=config.phenotype_column)
        unique_vals = phenotype.unique()
        task_type = "binary" if set(unique_vals).issubset({0, 1, 0.0, 1.0}) else "continuous"
        logger.info("Task type: %s (%d samples, %d unique values)", task_type, len(phenotype), len(unique_vals))

        filtered_matrix_path = out_dir / FILTERED_MATRIX_NAME
        settings_path = out_dir / CACHE_SETTINGS_NAME
        load_dir = None if self.load_variants is None else Path(self.load_variants or out_dir)
        loaded_from_cache = load_dir is not None
        cache_inputs = self._cache_inputs() if self.save_variants or loaded_from_cache else None
        stratify = config.stratify_split and task_type == "binary"
        variants_matrix_filtered = X_sparse = None

        if loaded_from_cache:
            load_matrix = load_dir / FILTERED_MATRIX_NAME
            load_clusters = load_dir / CLUSTERS_NAME
            for path in (load_matrix, load_clusters):
                if not path.exists():
                    raise FileNotFoundError(f"--load-variants: {path} not found; "
                                            "run once with --save-variants to create it")
            cached = read_cache_settings(load_dir / CACHE_SETTINGS_NAME, cache_inputs)
            common_samples = cached["samples"]
            groups, idx_split = self._split(phenotype.loc[common_samples], stratify, config.test_size)
            train_names = [common_samples[i] for i in idx_split.train_idx]
            if samples_digest(train_names) != cached["train_samples"]:
                # the filter was fitted on another training split
                logger.warning(
                    "The variants in %s were filtered on other training samples (%s); loading them "
                    "anyway, so filtering saw some of this run's validation/test samples", load_dir,
                    "random_seed is not set, so every run splits differently"
                    if config.random_seed is None else
                    "random_seed, test/val size, --clusters or --stratify-split changed")

            logger.info("Loading saved variants from %s (filtering skipped)", load_matrix)
            variants_matrix_filtered = read_filtered_matrix(load_matrix)
            if [str(s) for s in variants_matrix_filtered.index] != common_samples:
                raise ValueError(f"The samples of {load_matrix} differ from those in "
                                 f"{load_dir / CACHE_SETTINGS_NAME}; save the variants again")

            X_dense = variants_matrix_filtered.values
            feature_names = variants_matrix_filtered.columns.tolist()
            corr_filter = CorrelationFilter.load(load_clusters)

            if load_dir.resolve() != out_dir.resolve():
                # predict and SHAP need the clusters here
                corr_filter.save(out_dir / CLUSTERS_NAME)
                if self.save_variants:
                    settings_path.unlink(missing_ok=True)
                    shutil.copyfile(load_matrix, filtered_matrix_path)
                    shutil.copyfile(load_dir / CACHE_SETTINGS_NAME, settings_path)
                    logger.info("Saved variants copied to %s", out_dir)
        else:
            X_sparse, feature_names, common_samples = self._load_variants(phenotype)
            groups, idx_split = self._split(phenotype.loc[common_samples], stratify, config.test_size)

        phenotype = phenotype.loc[common_samples]
        y = phenotype.values.astype(np.float64)
        log_memory("loading")
        train_idx, val_idx, test_idx = idx_split.train_idx, idx_split.val_idx, idx_split.test_idx
        if config.model == "tabpfn":
            # fail before filtering and tuning, not at the final fit
            from bac_nortia.models.tabpfn import check_cpu_samples, select_device
            check_cpu_samples(len(train_idx), select_device(config.use_gpu), config.use_gpu)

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

            corr_filter.save(out_dir / CLUSTERS_NAME)

            if self.save_variants:
                # settings last: an interrupted copy is never loaded
                settings_path.unlink(missing_ok=True)
                write_filtered_matrix(X_dense, common_samples, feature_names,
                                      filtered_matrix_path, n_jobs=config.n_jobs)
                write_cache_settings(settings_path, cache_inputs, common_samples,
                                     [common_samples[i] for i in train_idx])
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
            grouped=idx_split.grouped,
        )
        logger.info("Split: train=%d, val=%d, test=%d",
                    len(split.y_train), len(split.y_val), len(split.y_test))
        # free full matrices before tuning; the split holds copies
        X_dense = X_sparse = variants_matrix_filtered = None
        log_memory("filtering and splitting")

        model_kwargs = {"n_jobs": config.n_jobs,
                        "use_gpu": getattr(config, "use_gpu", False),
                        "early_stopping_rounds": config.early_stopping_rounds}
        if config.model == "tabpfn":
            model_kwargs["max_features"] = config.tabpfn_max_features
        elif config.model == "tabicl":
            model_kwargs["max_features"] = config.tabicl_max_features
        if config.model in ("tabpfn", "tabicl"):
            model_kwargs["discrete_features"] = not self.float_rtab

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
            # lineage CV only after a lineage split
            groups=groups[split.train_idx] if split.grouped else None,
            stratify=stratify,
            metric=config.tuning_metric,
            **model_kwargs,
        )
        if groups is not None:
            log_lineage_summary(split.grouped, study.user_attrs.get("cv_scheme", ""))
        log_memory("tuning")

        has_val = len(split.y_val) > 0
        if has_val:
            logger.info("Fitting the best model with the validation split for early stopping")
            best_model.fit(split.X_train, split.y_train, split.X_val, split.y_val)
        else:
            logger.info("No validation split: fitting without early stopping")
            best_model.fit(split.X_train, split.y_train)
        log_memory("the final fit")
        check_final_model(best_model, split.X_train, task_type, config.decision_threshold,
                          study.user_attrs.get("all_constant", False))

        fixed = {k: v for k, v in ((config.model_hyperparams or {}).get(config.model) or {}).items()
                 if not isinstance(v, (list, tuple))}
        # chosen trial; study.best_trial may be constant
        best_params = {**fixed, **study.user_attrs.get("best_params", study.best_trial.params)}
        pd.DataFrame([best_params]).to_csv(out_dir / "best_params.tsv", sep="\t", index=False)

        if best_model.explain_columns() is not None:
            save_selected_features(best_model, feature_names, corr_filter.clusters,
                                   out_dir / "selected_features.tsv")

        threshold = float(config.decision_threshold)
        threshold_strategy = config.threshold_strategy
        if task_type == "binary" and threshold_strategy == "val_mcc" and not has_val:
            logger.warning("No validation split: using fixed threshold %.4f", threshold)
            threshold_strategy = "fixed"
        if task_type == "binary":
            threshold = select_threshold(
                split.y_val,
                best_model.predict_proba(split.X_val) if has_val else None,
                strategy=threshold_strategy,
                fixed=config.decision_threshold,
            )

        all_metrics = {}
        sample_names = list(phenotype.index)

        splits_to_evaluate = [("train", split.X_train, split.y_train, split.train_idx)]
        if has_val:
            splits_to_evaluate.append(("val", split.X_val, split.y_val, split.val_idx))
        if len(split.y_test) > 0:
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
        log_memory("evaluation")

        if not self.skip_shap:
            logger.info("Computing SHAP values")
            try:
                # test, else val, else train
                shap_data = (split.X_test if len(split.y_test) > 0
                             else split.X_val if has_val else split.X_train)

                shap_values, shap_names, shap_data = compute_shap_values(
                    best_model, shap_data, feature_names,
                    max_samples=config.shap_max_samples,
                    background=split.X_train,
                    n_background=config.shap_background_samples,
                    nsamples=config.shap_nsamples,
                    seed=config.random_seed,
                )

                importance = get_shap_importance(shap_values, shap_names)

                logger.info("Recovering feature importance with cluster handling: %s", config.shap_cluster_handling)
                importance_with_clusters = recover_cluster_members(
                    importance, corr_filter, top_n=config.shap_top_n,
                    strategy=config.shap_cluster_handling,
                )

                importance_export = importance_with_clusters
                if config.shap_importance_threshold is not None:
                    logger.info("Filtering features by SHAP threshold: %.6f", config.shap_importance_threshold)
                    importance_export = apply_importance_threshold(
                        importance_with_clusters, config.shap_importance_threshold
                    )
                    logger.info("Features above threshold: %d", len(importance_export))

                n_labelled = max(config.shap_top_n, config.label_top_n)
                labels, label_table = self._feature_labels(
                    importance["feature"].head(n_labelled).tolist(),
                    importance_export["feature"].tolist(),
                    feature_names, split, common_samples, out_dir,
                )
                if labels:
                    for df in (importance, importance_export):
                        df.insert(1, "label", df["feature"].map(labels).fillna(df["feature"]))
                group = {}
                if label_table is not None:
                    # one table per feature: SHAP, its aggregation group and the label details
                    labelled = label_table[label_table["feature"].isin(
                        set(importance["feature"].head(n_labelled)))]
                    group = self._aggregated_shap(labelled, shap_values, shap_data, shap_names, out_dir)
                    importance["group"] = importance["feature"].map(group)
                    importance = importance.merge(labelled.drop(columns="label"), on="feature", how="left")
                if not group:
                    # per-feature plot only when there is no aggregated one
                    plot_shap_summary(
                        shap_values, shap_data, [labels.get(n, n) for n in shap_names],
                        out_dir / "shap_summary.png",
                        top_n=config.shap_top_n,
                    )
                importance.to_csv(out_dir / "shap_importance.tsv", sep="\t", index=False)

                importance_export.to_csv(
                    out_dir / "feature_importance_with_clusters.tsv", sep="\t", index=False,
                )

                if config.export_all_important_features and config.shap_cluster_handling == "expand":
                    importance_export.to_csv(
                        out_dir / "important_features.tsv", sep="\t", index=False,
                    )
                    logger.info("Exported %d important features (including dropped cluster members)",
                            len(importance_export))

                logger.info("SHAP analysis complete")
            except Exception as e:
                logger.warning("SHAP analysis failed: %s", e)
            log_memory("SHAP")

        if config.save_model:
            training_metadata = {
                "model_type": config.model,
                "task_type": task_type,
                "feature_names": feature_names,
                "min_af": config.min_af,
                "max_af": config.max_af,
                "correlation_threshold": config.correlation_threshold,
                "float_rtab": self.float_rtab,
                "decision_threshold": threshold,
                "threshold_strategy": threshold_strategy,
                "early_stopping_rounds": config.early_stopping_rounds,
                "tuning_metric": config.tuning_metric if task_type == "binary" else "neg_mse",
                "random_seed": config.random_seed,
                "device": getattr(best_model, "device_used", None),
                "bac_nortia_version": __version__,
            }
            metadata_path = out_dir / "training_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(training_metadata, f, indent=2)
            logger.info("Training metadata saved to %s", metadata_path)

            best_model.save(out_dir / "model")
            logger.info("Model saved to %s", out_dir / "model")

        logger.info("Pipeline complete. Results in %s", out_dir)
