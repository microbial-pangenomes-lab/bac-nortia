"""Tests for bac_nortia.io sub-modules."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bac_nortia.io.utils import (
    align_samples,
    detect_delimiter,
    open_file,
    subset_matrix_to_samples,
)
from bac_nortia.io.phenotype import load_phenotypes
from bac_nortia.io.rtab import load_rtab
from bac_nortia.io.panfeed import load_panfeed


# ===========================================================================
# io/utils
# ===========================================================================


class TestDetectDelimiter:
    def test_tab(self):
        assert detect_delimiter("col1\tcol2\tcol3") == "\t"

    def test_space(self):
        assert detect_delimiter("col1 col2 col3") == " "

    def test_tab_wins_when_equal(self):
        # A single tab vs a single space – tabs win by >= rule
        assert detect_delimiter("a\tb c") == "\t"


class TestOpenFile:
    def test_plaintext(self, tmp_path):
        p = tmp_path / "data.txt"
        p.write_text("hello\nworld\n")
        with open_file(str(p)) as f:
            content = f.read()
        assert content == "hello\nworld\n"

    def test_gzip(self, tmp_path):
        p = tmp_path / "data.txt.gz"
        with gzip.open(str(p), "wt") as f:
            f.write("hello\nworld\n")
        with open_file(str(p)) as f:
            content = f.read()
        assert content == "hello\nworld\n"


class TestAlignSamples:
    def test_intersection_order_preserved(self):
        result = align_samples(["a", "b", "c", "d"], ["b", "d", "e"])
        assert result == ["b", "d"]

    def test_no_overlap(self):
        result = align_samples(["a", "b"], ["c", "d"])
        assert result == []

    def test_single_list(self):
        result = align_samples(["x", "y", "z"])
        assert result == ["x", "y", "z"]

    def test_empty_call(self):
        result = align_samples()
        assert result == []

    def test_three_lists(self):
        result = align_samples(["a", "b", "c"], ["a", "b"], ["b", "c"])
        assert result == ["b"]


class TestSubsetMatrixToSamples:
    def test_reorders_rows(self):
        data = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
        mat = csr_matrix(data)
        samples = ["s1", "s2", "s3"]
        target = ["s3", "s1"]
        result = subset_matrix_to_samples(mat, samples, target)
        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result.toarray(), data[[2, 0], :])

    def test_sparse_csr_output(self):
        mat = csr_matrix(np.eye(3, dtype=np.float32))
        result = subset_matrix_to_samples(mat, ["a", "b", "c"], ["c", "a"])
        assert isinstance(result, csr_matrix)


# ===========================================================================
# io/phenotype
# ===========================================================================


class TestLoadPhenotypes:
    def test_default_column_is_last(self, phenotype_tsv):
        s = load_phenotypes(str(phenotype_tsv))
        assert s.name == "pheno2"
        assert list(s.index) == ["sampleA", "sampleB", "sampleC", "sampleD"]

    def test_named_column(self, phenotype_tsv):
        s = load_phenotypes(str(phenotype_tsv), column="pheno1")
        assert s.name == "pheno1"
        np.testing.assert_array_almost_equal(s.values, [1.0, 2.0, 3.0, 4.0])

    def test_returns_series(self, phenotype_tsv):
        import pandas as pd
        s = load_phenotypes(str(phenotype_tsv))
        assert isinstance(s, pd.Series)

    def test_missing_column_raises(self, phenotype_tsv):
        with pytest.raises(ValueError, match="(?i)column"):
            load_phenotypes(str(phenotype_tsv), column="nonexistent")

    def test_duplicate_index_raises(self, tmp_path):
        p = tmp_path / "dup.tsv"
        p.write_text(
            "strain\tphenotype\n"
            "s1\t1\n"
            "s1\t0\n"
        )
        with pytest.raises(ValueError, match="(?i)duplic"):
            load_phenotypes(str(p))

    def test_drops_na(self, tmp_path):
        p = tmp_path / "na.tsv"
        p.write_text(
            "strain\tphenotype\n"
            "s1\t1\n"
            "s2\tNA\n"
            "s3\t0\n"
        )
        s = load_phenotypes(str(p))
        assert len(s) == 2
        assert "s2" not in s.index

    def test_non_numeric_raises(self, tmp_path):
        p = tmp_path / "str.tsv"
        p.write_text(
            "strain\tphenotype\n"
            "s1\tsensitive\n"
            "s2\tresistant\n"
        )
        # phenotype.py may raise ValueError or TypeError depending on numpy version
        with pytest.raises((ValueError, TypeError)):
            load_phenotypes(str(p))

    def test_real_data(self, data_dir):
        p = data_dir / "data.tsv"
        s = load_phenotypes(str(p), column="phenotype")
        assert len(s) == 50
        assert np.issubdtype(s.dtype, np.number)


# ===========================================================================
# io/rtab
# ===========================================================================


class TestLoadRtab:
    def test_synthetic_shape_and_type(self, rtab_plain):
        mat, features, samples = load_rtab(str(rtab_plain))
        assert isinstance(mat, csr_matrix)
        assert mat.shape == (4, 6)  # 4 samples × 6 genes
        assert len(features) == 6
        assert len(samples) == 4

    def test_synthetic_sample_names(self, rtab_plain):
        _, _, samples = load_rtab(str(rtab_plain))
        assert samples == ["sampleA", "sampleB", "sampleC", "sampleD"]

    def test_synthetic_feature_names(self, rtab_plain):
        _, features, _ = load_rtab(str(rtab_plain))
        assert features == ["geneA", "geneB", "geneC", "geneD", "geneE", "geneF"]

    def test_synthetic_binary_values(self, rtab_plain):
        mat, _, _ = load_rtab(str(rtab_plain))
        unique_vals = set(mat.toarray().ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_underscore_feature_names_preserved(self, rtab_underscores):
        _, features, _ = load_rtab(str(rtab_underscores))
        assert features == ["gene_A_B", "locus_000001", "group_1_feature"]

    def test_real_gene_presence_absence(self, data_dir):
        p = data_dir / "gene_presence_absence.Rtab"
        mat, features, samples = load_rtab(str(p))
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(features)
        assert mat.shape[0] > 0
        assert mat.shape[1] > 0

    def test_real_unitigs_gzip(self, data_dir):
        p = data_dir / "unitigs.unique_rows.Rtab.gz"
        mat, features, samples = load_rtab(str(p))
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] > 0
        assert mat.shape[1] > 0


# ===========================================================================
# io/vcf
# ===========================================================================


class TestLoadVcf:
    def test_shape(self, data_dir):
        p = data_dir / "common.vcf.gz"
        from bac_nortia.io.vcf import load_vcf
        mat, features, samples = load_vcf(str(p))
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(features)
        assert mat.shape[0] > 0
        assert mat.shape[1] > 0

    def test_binary_values(self, data_dir):
        p = data_dir / "common.vcf.gz"
        from bac_nortia.io.vcf import load_vcf
        mat, _, _ = load_vcf(str(p))
        unique_vals = set(mat.toarray().ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_feature_names_format(self, data_dir):
        p = data_dir / "common.vcf.gz"
        from bac_nortia.io.vcf import load_vcf
        _, features, _ = load_vcf(str(p))
        # Format: {chrom}_{pos}_{ref}_{alt}  (chrom may itself contain underscores)
        # Check: contains _<digits>_ somewhere, ends with _<allele>_<allele>
        pattern = re.compile(r".*_\d+_[A-Za-z]+_[A-Za-z]+$")
        assert all(pattern.match(f) for f in features[:10]), \
            f"Unexpected feature name format: {features[:3]}"

    def test_sample_names_are_strings(self, data_dir):
        p = data_dir / "common.vcf.gz"
        from bac_nortia.io.vcf import load_vcf
        _, _, samples = load_vcf(str(p))
        assert all(isinstance(s, str) for s in samples)


# ===========================================================================
# io/panfeed
# ===========================================================================


class TestLoadPanfeed:
    def test_shape(self, panfeed_tsv):
        mat, features, samples = load_panfeed(str(panfeed_tsv))
        assert mat.shape == (4, 3)  # 4 samples × 3 features

    def test_sample_names(self, panfeed_tsv):
        _, _, samples = load_panfeed(str(panfeed_tsv))
        assert samples == ["sampleA", "sampleB", "sampleC", "sampleD"]

    def test_feature_names(self, panfeed_tsv):
        _, features, _ = load_panfeed(str(panfeed_tsv))
        assert features == ["hash001", "hash002", "hash003"]

    def test_binary_values(self, panfeed_tsv):
        mat, _, _ = load_panfeed(str(panfeed_tsv))
        unique_vals = set(mat.toarray().ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_underscore_feature_names_preserved(self, panfeed_underscores):
        _, features, _ = load_panfeed(str(panfeed_underscores))
        assert features == ["kmer_variant_001", "hash_abc_def", "pattern_group_3"]

    def test_real_panfeed(self, data_dir):
        p = data_dir / "hashes_to_patterns.tsv"
        mat, features, samples = load_panfeed(str(p))
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] > 0
        assert mat.shape[1] > 0


# ===========================================================================
# io/burden
# ===========================================================================


class TestLoadBurden:
    def test_shape(self, data_dir):
        vcf_p = data_dir / "rare.vcf.gz"
        reg_p = data_dir / "regions.tsv"
        from bac_nortia.io.burden import load_burden
        mat, genes, samples = load_burden(str(vcf_p), str(reg_p))
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(genes)
        assert mat.shape[0] > 0
        assert mat.shape[1] > 0

    def test_binary_values(self, data_dir):
        vcf_p = data_dir / "rare.vcf.gz"
        reg_p = data_dir / "regions.tsv"
        from bac_nortia.io.burden import load_burden
        mat, _, _ = load_burden(str(vcf_p), str(reg_p))
        unique_vals = set(mat.toarray().ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_sample_names_are_strings(self, data_dir):
        vcf_p = data_dir / "rare.vcf.gz"
        reg_p = data_dir / "regions.tsv"
        from bac_nortia.io.burden import load_burden
        _, _, samples = load_burden(str(vcf_p), str(reg_p))
        assert all(isinstance(s, str) for s in samples)
