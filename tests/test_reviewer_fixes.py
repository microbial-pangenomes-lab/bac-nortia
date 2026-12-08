"""CLI flags, warnings and logs added after review."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest

from bac_nortia.cli import parse_args
from bac_nortia.config import NortiaConfig
from bac_nortia.interpretation.feature_labels import LABEL_COLUMNS, warn_unlabelled
from bac_nortia.interpretation.panfeed_trace import check_panaroo_samples
from bac_nortia.pipeline import NortiaPipeline, check_final_model

TRAIN = ["train", "--phenotype", "p.tsv", "--variant", "rtab:x.Rtab"]


class TestFlags:
    def test_defaults_leave_yaml_alone(self):
        result = parse_args(TRAIN)
        for key in ("tuning_metric", "shap_nsamples", "shap_max_samples"):
            assert key not in result
        assert result["load_variants"] is None

    def test_tuning_metric(self):
        assert parse_args(TRAIN + ["--tuning-metric", "auc"])["tuning_metric"] == "auc"
        with pytest.raises(SystemExit):
            parse_args(TRAIN + ["--tuning-metric", "accuracy"])

    def test_shap_settings(self):
        result = parse_args(TRAIN + ["--shap-nsamples", "200", "--shap-max-samples", "50"])
        assert (result["shap_nsamples"], result["shap_max_samples"]) == (200, 50)
        assert parse_args(TRAIN + ["--shap-nsamples", "auto"])["shap_nsamples"] == "auto"
        for bad in (["--shap-nsamples", "0"], ["--shap-nsamples", "many"], ["--shap-max-samples", "0"]):
            with pytest.raises(SystemExit):
                parse_args(TRAIN + bad)

    def test_load_variants(self):
        assert parse_args(TRAIN + ["--load-variants"])["load_variants"] == ""
        assert parse_args(TRAIN + ["--load-variants", "old"])["load_variants"] == "old"


class _Model:
    def __init__(self, proba):
        self.proba = np.asarray(proba, dtype=float)

    def predict_proba(self, X):
        return self.proba

    def predict(self, X):
        return (self.proba >= 0.5).astype(int)


def test_constant_final_model_warns(caplog):
    assert check_final_model(_Model([0.7] * 5), None, "binary", 0.5, True)
    assert "same value" in caplog.text and "every tuning trial" in caplog.text


def test_one_class_final_model_warns(caplog):
    assert not check_final_model(_Model([0.6, 0.7, 0.9]), None, "binary", 0.5, False)
    assert "one class" in caplog.text


def test_working_final_model_is_quiet(caplog):
    assert not check_final_model(_Model([0.1, 0.9]), None, "binary", 0.5, False)
    assert not caplog.records


def _labels(rows):
    return pd.DataFrame([{**dict.fromkeys(LABEL_COLUMNS, ""), **r} for r in rows], columns=LABEL_COLUMNS)


HASH = "AAAAAAAAAAAAAAAAAAAAAA=="


def test_unlabelled_features_warn_with_reasons(caplog):
    table = _labels([
        {"feature": HASH, "label": HASH, "type": "unmapped", "note": "hash not in kmers_to_hashes"},
        {"feature": "chr_10_A_T", "label": "chr_10_A_T"},
        {"feature": "x", "label": "gyrA presence", "type": "presence"},
        {"feature": "geneZ", "label": "geneZ"},  # an Rtab gene: not labellable
    ])
    warn_unlabelled(table)
    assert "Only 1 of 3 features" in caplog.text
    assert "1 hash not in kmers_to_hashes" in caplog.text and "1 no annotation found" in caplog.text


def test_mostly_labelled_is_quiet(caplog):
    warn_unlabelled(_labels([{"feature": "a", "label": "gyrA presence", "type": "presence"},
                             {"feature": HASH, "label": HASH, "type": "unmapped"}]))
    assert not caplog.records


def test_panaroo_sample_mismatch_warns(tmp_path, caplog):
    csv = tmp_path / "gpa.csv"
    csv.write_text("Gene,Non-unique Gene name,Annotation,S1,S2\ng1,,,a,b\n")
    check_panaroo_samples(csv, ["T1", "T2"], ["PAO1"])
    assert "None of the 2 training samples" in caplog.text
    assert "Reference strain(s) not in" in caplog.text
    caplog.clear()
    check_panaroo_samples(csv, ["S1", "T2"])
    assert "1 of 2 training samples" in caplog.text
    caplog.clear()
    check_panaroo_samples(csv, ["S1", "S2"], ["S1"])
    assert not caplog.records


def test_train_logs_version_and_metadata(data_dir, tmp_path):
    config = NortiaConfig(
        phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
        variant_inputs=[("rtab", str(data_dir / "gene_presence_absence.Rtab"))],
        model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=3, use_gpu=False, n_jobs=1,
        output_dir=str(tmp_path))
    NortiaPipeline(config, skip_shap=True).run()
    meta = json.loads((tmp_path / "training_metadata.json").read_text())
    assert meta["tuning_metric"] == "mcc" and meta["random_seed"] == 3
    assert meta["device"] == "cpu" and meta["bac_nortia_version"]


def test_predict_writes_a_log(data_dir, tmp_path):
    from bac_nortia.prediction import PredictionPipeline

    model_dir = tmp_path / "model"
    config = NortiaConfig(
        phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
        variant_inputs=[("rtab", str(data_dir / "gene_presence_absence.Rtab"))],
        model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=3, use_gpu=False, n_jobs=1,
        output_dir=str(model_dir))
    NortiaPipeline(config, skip_shap=True).run()

    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers = []  # basicConfig needs no handlers
    try:
        out = tmp_path / "pred" / "predictions.tsv"
        PredictionPipeline(model_dir, n_jobs=1).predict(
            [("rtab", str(data_dir / "gene_presence_absence.Rtab"))], out)
    finally:
        for h in root.handlers:
            h.close()
        root.handlers = saved
    log = (tmp_path / "pred" / "predict.log").read_text()
    assert "bac-nortia" in log and "Predictions saved to" in log
