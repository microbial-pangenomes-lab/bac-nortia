"""Tests for the bac_nortia.io loaders."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse

from bac_nortia.io.utils import (
    align_samples,
    detect_delimiter,
    open_file,
    stack_columns,
    subset_matrix_to_samples,
)
from bac_nortia.io.phenotype import load_phenotypes
from bac_nortia.io.rtab_panfeed import load_rtab_panfeed 
from bac_nortia.io.vcf import load_vcf
from bac_nortia.io.burden import load_burden


def _arr(m):
    return m.toarray() if issparse(m) else np.asarray(m)


class TestLoadRtabPanfeed:
    def test_rtab_synthetic(self, rtab_plain):
        mat, features, samples = load_rtab_panfeed(str(rtab_plain), min_af=0.0, max_af=1.0)
        assert isinstance(mat, (csr_matrix, np.ndarray))
        assert mat.shape == (4, 6)
        assert len(features) == 6
        assert len(samples) == 4

    def test_panfeed_synthetic(self, panfeed_tsv):
        mat, features, samples = load_rtab_panfeed(str(panfeed_tsv), min_af=0.0, max_af=1.0)
        assert mat.shape == (4, 3)
        assert features == ["hash001", "hash002", "hash003"]

    def test_af_filtering(self, rtab_plain):
        mat, features, _ = load_rtab_panfeed(str(rtab_plain), min_af=0.5, max_af=1.0)
        assert mat.shape[1] == len(features)

    def test_binary_values(self, rtab_plain):
        mat, _, _ = load_rtab_panfeed(str(rtab_plain), min_af=0.0, max_af=1.0)
        unique_vals = set(_arr(mat).ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_real_data_gzip(self, data_dir):
        p = data_dir / "unitigs.unique_rows.Rtab.gz"
        mat, features, samples = load_rtab_panfeed(str(p), min_af=0.0, max_af=1.0)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(features)
    
    def test_rtab_float_embeddings(self, rtab_float):
        mat, features, samples = load_rtab_panfeed(str(rtab_float), float_rtab=True)
        
        assert isinstance(mat, (csr_matrix, np.ndarray))
        assert mat.shape == (4, 3)
        assert len(features) == 3
        assert len(samples) == 4
        
        assert _arr(mat)[0, 0] == pytest.approx(0.1)


class TestLoadVcf:
    def test_shape_and_af(self, data_dir):
        p = data_dir / "common.vcf.gz"
        mat, features, samples = load_vcf(str(p), min_af=0.01, max_af=0.95)
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(features)

    def test_feature_names_format(self, data_dir):
        p = data_dir / "common.vcf.gz"
        _, features, _ = load_vcf(str(p), min_af=0.0, max_af=1.0)
        # feature names are {chrom}_{pos}_{ref}_{alt}
        pattern = re.compile(r".*_\d+_[A-Za-z]+_[A-Za-z]+$")
        assert all(pattern.match(f) for f in features[:10])


class TestLoadBurden:
    def test_shape_with_af(self, data_dir):
        vcf_p = data_dir / "rare.vcf.gz"
        reg_p = data_dir / "regions.tsv"
        # variants are AF-filtered before aggregating into gene burden
        mat, genes, samples = load_burden(str(vcf_p), str(reg_p), min_af=0.0, max_af=0.05)
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(genes)

    def test_empty_result_on_strict_af(self, data_dir):
        vcf_p = data_dir / "rare.vcf.gz"
        reg_p = data_dir / "regions.tsv"
        with pytest.raises(ValueError, match="No variants|No genes"):
             load_burden(str(vcf_p), str(reg_p), min_af=0.9, max_af=1.0)


class TestMatrixHelpers:
    def test_subset_identity_returns_same_object(self):
        X = np.arange(12, dtype=np.int8).reshape(4, 3)
        assert subset_matrix_to_samples(X, list("abcd"), list("abcd")) is X
        S = csr_matrix(X)
        assert subset_matrix_to_samples(S, list("abcd"), list("abcd")) is S

    @pytest.mark.parametrize("to", [np.asarray, csr_matrix])
    def test_subset_reorders(self, to):
        X = np.arange(12, dtype=np.int8).reshape(4, 3)
        got = subset_matrix_to_samples(to(X), list("abcd"), list("dba"))
        np.testing.assert_array_equal(_arr(got), X[[3, 1, 0]])

    def test_stack_columns_sparse(self):
        a, b = csr_matrix(np.eye(3, dtype=np.int8)), csr_matrix(np.ones((3, 2), dtype=np.int8))
        out = stack_columns([a, b])
        assert issparse(out)
        np.testing.assert_array_equal(out.toarray(), np.hstack([a.toarray(), b.toarray()]))

    def test_stack_columns_mixed_is_dense(self):
        a, b = csr_matrix(np.eye(3, dtype=np.int8)), np.ones((3, 2), dtype=np.int8)
        out = stack_columns([a, b])
        assert isinstance(out, np.ndarray) and out.dtype == np.int8
        np.testing.assert_array_equal(out, np.hstack([np.eye(3, dtype=np.int8), b]))

    def test_stack_single_returns_input(self):
        a = np.ones((3, 2), dtype=np.int8)
        assert stack_columns([a]) is a


class TestDuplicateSamples:
    """Identical repeats are dropped, conflicting ones raise."""

    def _pheno(self, tmp_path, rows):
        p = tmp_path / "pheno.tsv"
        p.write_text("strain\tphenotype\n" + "".join(f"{s}\t{v}\n" for s, v in rows))
        return str(p)

    def test_phenotype_identical_repeat_kept_once(self, tmp_path, caplog):
        path = self._pheno(tmp_path, [("A", 1), ("B", 0), ("A", 1), ("C", 1)])
        with caplog.at_level("WARNING"):
            s = load_phenotypes(path)
        assert s.index.tolist() == ["A", "B", "C"]
        assert "1 sample(s) more than once with the same values ('A')" in caplog.text

    def test_phenotype_conflicting_repeat_raises(self, tmp_path):
        path = self._pheno(tmp_path, [("A", 1), ("B", 0), ("A", 0), ("B", 0)])
        with pytest.raises(ValueError, match=r"1 sample\(s\) more than once with different values: 'A'"):
            load_phenotypes(path)

    def test_phenotype_conflict_in_other_column_raises(self, tmp_path):
        p = tmp_path / "pheno.tsv"
        p.write_text("strain\tcov\tphenotype\nA\t1\t1\nA\t2\t1\n")
        with pytest.raises(ValueError, match="different values"):
            load_phenotypes(str(p))

    def test_vcf_duplicate_sample_names(self, tmp_path):
        p = tmp_path / "dup.vcf"
        p.write_text(
            "##fileformat=VCFv4.2\n##contig=<ID=c1,length=100>\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\tA\n"
            "c1\t5\t.\tA\tT\t.\tPASS\t.\tGT\t1\t0\t0\n")
        with pytest.raises(ValueError, match="Duplicate sample name in the VCF header .*'A'"):
            load_vcf(str(p))

    def test_valid_vcf_still_loads(self, tmp_path):
        p = tmp_path / "ok.vcf"
        p.write_text(
            "##fileformat=VCFv4.2\n##contig=<ID=c1,length=100>\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n"
            "c1\t5\t.\tA\tT\t.\tPASS\t.\tGT\t1\t0\n")
        mat, features, samples = load_vcf(str(p))
        assert samples == ["A", "B"] and mat.shape == (2, 1)
