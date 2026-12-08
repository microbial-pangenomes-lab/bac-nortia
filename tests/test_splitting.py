"""Tuning CV folds and data splits follow --clusters / --stratify-split, with fallbacks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import bac_nortia.models.tuning as tuning_mod
import bac_nortia.pipeline as pipeline_mod
from bac_nortia.config import NortiaConfig
from bac_nortia.pipeline import NortiaPipeline
from bac_nortia.preprocessing.splitting import cv_splits, split_data, split_data_grouped


def _lineages(n_groups=20, per_group=6, seed=0):
    """Balanced binary target, lineages mixing both classes."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"L{i}" for i in range(n_groups)], per_group).astype(object)
    y = rng.integers(0, 2, groups.size).astype(float)
    y[::2] = 1
    y[1::2] = 0
    return y, groups


def _assert_partition(folds, n, never_scored=()):
    scored = np.concatenate([b for _, b in folds])
    assert sorted(scored.tolist()) == sorted(set(range(n)) - set(never_scored))
    for a, b in folds:
        assert not set(a) & set(b)


class TestCvSplits:
    def test_groups_never_cross_folds(self, caplog):
        y, groups = _lineages()
        with caplog.at_level("INFO"):
            folds = cv_splits(y, 5, groups=groups, seed=0)
        assert "5 stratified grouped folds" in caplog.text
        assert "Tuning CV: no " not in caplog.text
        _assert_partition(folds, y.size)
        for a, b in folds:
            assert not set(groups[a]) & set(groups[b])
            assert set(y[a]) == set(y[b]) == {0.0, 1.0}

    def test_unassigned_samples_are_only_fitted(self):
        y, groups = _lineages()
        groups[:7] = "-"
        folds = cv_splits(y, 4, groups=groups, seed=1)
        _assert_partition(folds, y.size, never_scored=range(7))
        for a, _ in folds:
            assert set(range(7)) <= set(a)

    def test_without_stratify_uses_group_kfold(self, caplog):
        y, groups = _lineages()
        with caplog.at_level("INFO"):
            folds = cv_splits(y, 5, groups=groups, stratify=False, seed=0)
        assert "5 grouped folds" in caplog.text
        for a, b in folds:
            assert not set(groups[a]) & set(groups[b])

    def test_too_few_lineages_fall_back_to_random(self, caplog):
        y, groups = _lineages(n_groups=3, per_group=20)
        with caplog.at_level("INFO"):
            folds = cv_splits(y, 5, groups=groups, seed=0)
        assert "no stratified grouped folds (3 lineages for 5 folds)" in caplog.text
        assert "no grouped folds (3 lineages for 5 folds)" in caplog.text
        assert "5 stratified random folds" in caplog.text
        _assert_partition(folds, y.size)

    def test_positives_in_one_lineage_fall_back(self, caplog):
        # every positive is in lineage L0: no grouped fold can score both classes
        y, groups = _lineages()
        y[:] = 0
        y[groups == "L0"] = 1
        with caplog.at_level("INFO"):
            folds = cv_splits(y, 3, groups=groups, seed=0)
        assert "no stratified grouped folds (a fold misses one of the classes)" in caplog.text
        assert "3 stratified random folds" in caplog.text
        for a, b in folds:
            assert set(y[a]) == set(y[b]) == {0.0, 1.0}

    def test_minority_smaller_than_folds_falls_back_to_kfold(self, caplog):
        y = np.zeros(40)
        y[:2] = 1
        with caplog.at_level("INFO"):
            folds = cv_splits(y, 5, seed=0)
        assert "no stratified random folds" in caplog.text
        assert "Tuning CV: random folds (a fold misses one of the classes)" in caplog.text
        _assert_partition(folds, y.size)

    def test_no_stratify_is_plain_kfold(self, caplog):
        y = np.r_[np.ones(10), np.zeros(30)]
        with caplog.at_level("INFO"):
            cv_splits(y, 5, stratify=False, seed=0)
        assert "5 random folds" in caplog.text

    def test_continuous_target_is_never_stratified(self, caplog):
        y = np.linspace(0, 1, 50)
        with caplog.at_level("INFO"):
            folds = cv_splits(y, 5, stratify=True, seed=0, binary=False)
        assert "5 random folds" in caplog.text
        _assert_partition(folds, y.size)

    def test_same_seed_same_folds(self):
        y, groups = _lineages()
        a = cv_splits(y, 5, groups=groups, seed=3)
        b = cv_splits(y, 5, groups=groups, seed=3)
        for (fa, sa), (fb, sb) in zip(a, b):
            np.testing.assert_array_equal(fa, fb)
            np.testing.assert_array_equal(sa, sb)

    def test_without_groups_matches_previous_stratified_kfold(self):
        """No --clusters, --stratify-split: the same folds as before (StratifiedKFold)."""
        from sklearn.model_selection import StratifiedKFold
        y, _ = _lineages()
        X = np.zeros((y.size, 3))
        old = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
        for (fa, sa), (fb, sb) in zip(cv_splits(y, 5, seed=42), old):
            np.testing.assert_array_equal(fa, fb)
            np.testing.assert_array_equal(sa, sb)


class TestSplitFallbacks:
    def test_single_lineage_falls_back_to_random(self, caplog):
        y = np.r_[np.ones(20), np.zeros(30)]
        groups = np.array(["ST1"] * 50, dtype=object)
        X = np.zeros((50, 1))
        with caplog.at_level("WARNING"):
            split = split_data_grouped(X, y, groups=groups, seed=0)
        assert "using a random split" in caplog.text
        assert not split.grouped
        np.testing.assert_array_equal(split.test_idx, split_data(X, y, seed=0).test_idx)
        assert len(split.test_idx) and len(split.val_idx)
        for idx in (split.train_idx, split.val_idx, split.test_idx):
            assert set(y[idx]) == {0.0, 1.0}

    def test_grouped_split_unchanged_when_possible(self, caplog):
        y, groups = _lineages()
        with caplog.at_level("WARNING"):
            split = split_data_grouped(np.zeros((y.size, 1)), y, groups=groups, seed=0)
        assert caplog.text == ""
        assert split.grouped
        parts = [set(groups[i]) for i in (split.train_idx, split.val_idx, split.test_idx)]
        assert not parts[0] & parts[1] and not parts[0] & parts[2] and not parts[1] & parts[2]

    def test_stratified_split_with_singleton_class(self, caplog):
        y = np.r_[1.0, np.zeros(49)]
        with caplog.at_level("WARNING"):
            split = split_data(np.zeros((50, 1)), y, seed=0)
        assert "Stratified split not possible" in caplog.text
        assert len(split.train_idx) + len(split.val_idx) + len(split.test_idx) == 50

    def test_all_samples_in_minus_split_at_random(self, caplog):
        """Same split as without --clusters."""
        y = np.r_[np.ones(10), np.zeros(10)]
        X = np.arange(20.0).reshape(20, 1)
        groups = np.array(["-"] * 20, dtype=object)
        with caplog.at_level("WARNING"):
            split = split_data_grouped(X, y, groups=groups, seed=0)
        assert "--clusters: all 20 samples are in cluster '-'; using a random split" in caplog.text
        assert "lineages in" not in caplog.text
        expected = split_data(X, y, seed=0)
        for name in ("train_idx", "val_idx", "test_idx"):
            np.testing.assert_array_equal(getattr(split, name), getattr(expected, name))
        assert len(split.test_idx) and len(split.val_idx)

    def test_all_samples_in_minus_without_holdout_trains_on_all(self, caplog):
        y = np.r_[np.ones(10), np.zeros(10)]
        groups = np.array(["-"] * 20, dtype=object)
        with caplog.at_level("WARNING"):
            split = split_data_grouped(np.zeros((20, 1)), y, groups=groups, test_size=0.0, val_size=0.0)
        assert caplog.text == ""
        assert sorted(split.train_idx.tolist()) == list(range(20))

    @pytest.mark.parametrize("n_free, what", [(1, "test"), (2, "validation")])
    def test_too_few_splittable_samples_split_at_random(self, n_free, what, caplog):
        groups = np.array(["-"] * 18 + [f"L{i}" for i in range(n_free)], dtype=object)
        y = np.r_[np.ones(9), np.zeros(9 + n_free)]
        X = np.arange(float(y.size)).reshape(-1, 1)
        with caplog.at_level("WARNING"):
            split = split_data_grouped(X, y, groups=groups, seed=0)
        assert "; 18 more in cluster '-'; using a random split" in caplog.text
        expected = split_data(X, y, seed=0)
        for name in ("train_idx", "val_idx", "test_idx"):
            np.testing.assert_array_equal(getattr(split, name), getattr(expected, name))

    def test_one_dominant_lineage_split_at_random(self, caplog):
        """One lineage with 85% of samples: random split."""
        groups = np.array(["big"] * 85 + [f"L{i}" for i in range(15)], dtype=object)
        y = np.tile([0.0, 1.0], 50)
        with caplog.at_level("WARNING"):
            split = split_data_grouped(np.zeros((100, 1)), y, groups=groups, seed=0)
        assert "lineages in" in caplog.text and "give no" in caplog.text
        assert "using a random split" in caplog.text
        assert len(split.test_idx) == 20 and len(split.val_idx) == 10

    def test_grouped_sizes_follow_the_asked_fractions(self, caplog):
        """Uneven lineages: holdouts near the asked sizes."""
        rng = np.random.default_rng(1)
        sizes = rng.integers(1, 25, 40)
        groups = np.repeat([f"L{i}" for i in range(40)], sizes).astype(object)
        y = rng.integers(0, 2, groups.size).astype(float)
        for seed in range(5):
            caplog.clear()
            with caplog.at_level("WARNING"):
                split = split_data_grouped(np.zeros((y.size, 1)), y, groups=groups, seed=seed)
            assert "random split" not in caplog.text
            assert 0.5 * 0.2 * y.size <= len(split.test_idx) <= 2 * 0.2 * y.size
            parts = [set(groups[i]) for i in (split.train_idx, split.val_idx, split.test_idx)]
            assert not parts[0] & parts[1] and not parts[0] & parts[2] and not parts[1] & parts[2]

    def test_too_few_splittable_samples_fine_without_holdout(self):
        groups = np.array(["-"] * 18 + ["L0"], dtype=object)
        y = np.r_[np.ones(9), np.zeros(10)]
        split = split_data_grouped(np.zeros((19, 1)), y, groups=groups, test_size=0.0, val_size=0.0)
        assert len(split.train_idx) == 19

    def test_split_data_unchanged_when_stratifiable(self):
        from sklearn.model_selection import train_test_split
        y, _ = _lineages()
        idx = np.arange(y.size)
        tv, te = train_test_split(idx, test_size=0.2, random_state=4, stratify=y)
        tr, va = train_test_split(tv, test_size=0.1 / 0.8, random_state=4, stratify=y[tv])
        split = split_data(np.zeros((y.size, 1)), y, seed=4)
        np.testing.assert_array_equal(split.test_idx, te)
        np.testing.assert_array_equal(split.train_idx, tr)
        np.testing.assert_array_equal(split.val_idx, va)


def _pipeline_config(data_dir: Path, tmp_path, **kw) -> NortiaConfig:
    return NortiaConfig(**{**dict(
        phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
        variant_inputs=[("rtab", str(data_dir / "gene_presence_absence.Rtab"))],
        model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=42,
        use_gpu=False, n_jobs=1, output_dir=str(tmp_path)), **kw})


class TestPipelineTuningFolds:
    def _run(self, data_dir, tmp_path, monkeypatch, clusters=True, clusters_file=None, **kw):
        seen = {}
        real_split = pipeline_mod.split_data_grouped

        def split_spy(X, y, groups, **k):
            out = real_split(X, y, groups=groups, **k)
            seen["groups_train"] = np.asarray(groups)[out.train_idx]
            return out

        real_cv = tuning_mod.cv_scheme_and_splits

        def cv_spy(y, n_splits, **k):
            seen["cv_kwargs"] = k
            scheme, seen["folds"] = real_cv(y, n_splits, **k)
            return scheme, seen["folds"]

        monkeypatch.setattr(pipeline_mod, "split_data_grouped", split_spy)
        monkeypatch.setattr(tuning_mod, "cv_scheme_and_splits", cv_spy)
        NortiaPipeline(_pipeline_config(data_dir, tmp_path, **kw),
                       clusters_path=str(clusters_file or data_dir / "clusters.txt") if clusters else None,
                       skip_shap=True).run()
        return seen

    def test_tuning_folds_keep_lineages_apart(self, data_dir, tmp_path, monkeypatch):
        """With --clusters, no lineage is in both the fitted and the scored part of a CV fold."""
        seen = self._run(data_dir, tmp_path, monkeypatch)
        g = seen["groups_train"]
        assert seen["folds"]
        for a, b in seen["folds"]:
            assert not set(g[a]) & set(g[b])

    def test_lineage_summary_split_and_cv(self, data_dir, tmp_path, monkeypatch, caplog):
        with caplog.at_level("INFO"):
            self._run(data_dir, tmp_path, monkeypatch)
        assert "Lineages kept apart: train/val/test split and tuning CV" in caplog.text

    def test_lineage_summary_split_only(self, data_dir, tmp_path, monkeypatch, caplog):
        """More folds than lineages: only the CV falls back."""
        with caplog.at_level("INFO"):
            seen = self._run(data_dir, tmp_path, monkeypatch, cv_folds=20)
        assert "Lineages kept apart: train/val/test split only (tuning CV: " in caplog.text
        assert seen["cv_kwargs"]["groups"] is not None

    def test_random_main_split_means_random_cv(self, data_dir, tmp_path, monkeypatch, caplog):
        """Random main split: random CV."""
        samples = [l.split("\t")[0] for l in (data_dir / "data.tsv").read_text().splitlines()[1:] if l]
        one = tmp_path / "one_lineage.tsv"
        one.write_text("".join(f"{s}\tST1\n" for s in samples))
        with caplog.at_level("INFO"):
            seen = self._run(data_dir, tmp_path / "out", monkeypatch, clusters_file=one)
        assert "using a random split" in caplog.text
        assert seen["cv_kwargs"]["groups"] is None
        assert "Lineages kept apart: none" in caplog.text

    def test_all_samples_in_minus_runs(self, data_dir, tmp_path, caplog):
        """All samples in '-': random split, no crash."""
        samples = [l.split("\t")[0] for l in (data_dir / "data.tsv").read_text().splitlines()[1:] if l]
        clusters = tmp_path / "all_minus.tsv"
        clusters.write_text("".join(f"{s}\t-\n" for s in samples))
        with caplog.at_level("WARNING"):
            NortiaPipeline(_pipeline_config(data_dir, tmp_path / "out"),
                           clusters_path=str(clusters), skip_shap=True).run()
        assert "using a random split" in caplog.text
        assert "Lineages kept apart: none" in caplog.text
        import pandas as pd
        metrics = pd.read_csv(tmp_path / "out" / "metrics.tsv", sep="\t")
        assert "test" in metrics.iloc[:, 0].tolist()

    def test_no_stratify_split_reaches_tuning(self, data_dir, tmp_path, monkeypatch):
        seen = self._run(data_dir, tmp_path, monkeypatch, clusters=False, stratify_split=False)
        assert seen["cv_kwargs"]["groups"] is None
        assert seen["cv_kwargs"]["stratify"] is False


class TestClustersFileDuplicates:
    def _split(self, data_dir, tmp_path, extra_lines):
        import pandas as pd
        samples = [f"S{i}" for i in range(20)]
        clusters = tmp_path / "clusters.tsv"
        clusters.write_text("".join(f"{s}\tL{i // 2}\n" for i, s in enumerate(samples)) + extra_lines)
        pipe = NortiaPipeline(_pipeline_config(data_dir, tmp_path), clusters_path=str(clusters))
        phenotype = pd.Series([i % 2 for i in range(20)], index=samples, dtype=float)
        return pipe._split(phenotype, True, 0.2)

    def test_identical_repeat_kept_once(self, data_dir, tmp_path, caplog):
        with caplog.at_level("WARNING"):
            groups, _ = self._split(data_dir, tmp_path, "S0\tL0\n")
        assert "more than once with the same values ('S0')" in caplog.text
        assert groups[0] == "L0"

    def test_conflicting_repeat_raises(self, data_dir, tmp_path):
        with pytest.raises(ValueError, match="different values: 'S0'"):
            self._split(data_dir, tmp_path, "S0\tL9\n")
