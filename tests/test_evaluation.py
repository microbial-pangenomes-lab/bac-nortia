"""Tests for bac_nortia.evaluation.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from bac_nortia.evaluation.metrics import compute_metrics


# ===========================================================================
# Binary classification
# ===========================================================================


class TestBinaryMetrics:
    EXPECTED_KEYS = {"accuracy", "balanced_accuracy", "f1", "precision", "recall", "mcc"}

    def _y(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=50)
        y_pred = rng.integers(0, 2, size=50)
        y_proba = rng.random(50)
        return y_true, y_pred, y_proba

    def test_keys_without_proba(self):
        y_true, y_pred, _ = self._y()
        m = compute_metrics(y_true, y_pred, y_proba=None, task_type="binary")
        assert self.EXPECTED_KEYS.issubset(m.keys())

    def test_auc_present_with_proba(self):
        y_true, y_pred, y_proba = self._y()
        m = compute_metrics(y_true, y_pred, y_proba=y_proba, task_type="binary")
        assert "auc_roc" in m

    def test_auc_absent_without_proba(self):
        y_true, y_pred, _ = self._y()
        m = compute_metrics(y_true, y_pred, y_proba=None, task_type="binary")
        assert "auc_roc" not in m

    def test_values_in_valid_range(self):
        y_true, y_pred, y_proba = self._y()
        m = compute_metrics(y_true, y_pred, y_proba=y_proba, task_type="binary")
        for key in ["accuracy", "balanced_accuracy", "f1", "precision", "recall"]:
            assert 0.0 <= m[key] <= 1.0, f"{key} = {m[key]} out of [0,1]"
        assert -1.0 <= m["mcc"] <= 1.0

    def test_perfect_predictions(self):
        y_true = np.array([0, 1, 0, 1, 1, 0])
        m = compute_metrics(y_true, y_true, y_proba=None, task_type="binary")
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["mcc"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)

    def test_auc_with_perfect_proba(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.9])
        m = compute_metrics(y_true, y_pred, y_proba=y_proba, task_type="binary")
        assert m["auc_roc"] == pytest.approx(1.0)


# ===========================================================================
# Continuous regression
# ===========================================================================


class TestContinuousMetrics:
    EXPECTED_KEYS = {"r2", "rmse", "mae", "pearson_r", "pearson_p"}

    def test_keys(self):
        rng = np.random.default_rng(1)
        y_true = rng.standard_normal(50)
        y_pred = y_true + rng.standard_normal(50) * 0.1
        m = compute_metrics(y_true, y_pred, y_proba=None, task_type="continuous")
        assert self.EXPECTED_KEYS == set(m.keys())

    def test_perfect_predictions(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = compute_metrics(y_true, y_true, y_proba=None, task_type="continuous")
        assert m["r2"] == pytest.approx(1.0)
        assert m["rmse"] == pytest.approx(0.0, abs=1e-6)
        assert m["mae"] == pytest.approx(0.0, abs=1e-6)
        assert m["pearson_r"] == pytest.approx(1.0)

    def test_r2_negative_for_bad_predictions(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        m = compute_metrics(y_true, y_pred, y_proba=None, task_type="continuous")
        assert m["r2"] < 1.0

    def test_rmse_and_mae_nonnegative(self):
        rng = np.random.default_rng(2)
        y_true = rng.standard_normal(30)
        y_pred = rng.standard_normal(30)
        m = compute_metrics(y_true, y_pred, y_proba=None, task_type="continuous")
        assert m["rmse"] >= 0.0
        assert m["mae"] >= 0.0
