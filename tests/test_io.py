"""Tests for bac_nortia.io sub-modules updated with AF filtering."""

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
from bac_nortia.io.rtab_panfeed import load_rtab_panfeed 
from bac_nortia.io.vcf import load_vcf
from bac_nortia.io.burden import load_burden

# ... (Le classi TestDetectDelimiter, TestOpenFile, TestAlignSamples rimangono invariate) ...

# ===========================================================================
# io/rtab_panfeed (Unified)
# ===========================================================================

class TestLoadRtabPanfeed:
    """Tests the unified loader for RTAB and Panfeed formats."""
    
    def test_rtab_synthetic(self, rtab_plain):
        # Testing with default AF filters (0.0 to 1.0)
        mat, features, samples = load_rtab_panfeed(str(rtab_plain), min_af=0.0, max_af=1.0)
        assert isinstance(mat, csr_matrix)
        assert mat.shape == (4, 6)
        assert len(features) == 6
        assert len(samples) == 4

    def test_panfeed_synthetic(self, panfeed_tsv):
        mat, features, samples = load_rtab_panfeed(str(panfeed_tsv), min_af=0.0, max_af=1.0)
        assert mat.shape == (4, 3)
        assert features == ["hash001", "hash002", "hash003"]

    def test_af_filtering(self, rtab_plain):
        # Example: filter for features present in at least 50% of samples (2/4)
        # Assuming rtab_plain has features with different frequencies
        mat, features, _ = load_rtab_panfeed(str(rtab_plain), min_af=0.5, max_af=1.0)
        # The number of features should be <= original
        assert mat.shape[1] == len(features)

    def test_binary_values(self, rtab_plain):
        mat, _, _ = load_rtab_panfeed(str(rtab_plain), min_af=0.0, max_af=1.0)
        unique_vals = set(mat.toarray().ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_real_data_gzip(self, data_dir):
        p = data_dir / "unitigs.unique_rows.Rtab.gz"
        mat, features, samples = load_rtab_panfeed(str(p), min_af=0.0, max_af=1.0)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(features)
    
    def test_rtab_float_embeddings(self, rtab_float):
        mat, features, samples = load_rtab_panfeed(str(rtab_float), float_rtab=True)
        
        assert isinstance(mat, csr_matrix)
        # Check dimensions (3 features, 4 samples in rtab_float fixture)
        assert mat.shape == (4, 3)
        assert len(features) == 3
        assert len(samples) == 4
        
        # Verify that the values are loaded as floats and not cast to int
        assert mat.toarray()[0, 0] == pytest.approx(0.1)

# ===========================================================================
# io/vcf
# ===========================================================================

class TestLoadVcf:
    def test_shape_and_af(self, data_dir):
        p = data_dir / "common.vcf.gz"
        # Now including AF parameters
        mat, features, samples = load_vcf(str(p), min_af=0.01, max_af=0.95)
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(features)

    def test_feature_names_format(self, data_dir):
        p = data_dir / "common.vcf.gz"
        _, features, _ = load_vcf(str(p), min_af=0.0, max_af=1.0)
        # Format: {chrom}_{pos}_{ref}_{alt}
        pattern = re.compile(r".*_\d+_[A-Za-z]+_[A-Za-z]+$")
        assert all(pattern.match(f) for f in features[:10])

# ===========================================================================
# io/burden
# ===========================================================================

class TestLoadBurden:
    def test_shape_with_af(self, data_dir):
        vcf_p = data_dir / "rare.vcf.gz"
        reg_p = data_dir / "regions.tsv"
        # load_burden now filters variants by AF before aggregating into gene burden
        mat, genes, samples = load_burden(str(vcf_p), str(reg_p), min_af=0.0, max_af=0.05)
        assert isinstance(mat, csr_matrix)
        assert mat.shape[0] == len(samples)
        assert mat.shape[1] == len(genes)

    def test_empty_result_on_strict_af(self, data_dir):
        vcf_p = data_dir / "rare.vcf.gz"
        reg_p = data_dir / "regions.tsv"
        # Expect ValueError if no variants/genes pass the AF filter
        with pytest.raises(ValueError, match="No variants|No genes"):
             load_burden(str(vcf_p), str(reg_p), min_af=0.9, max_af=1.0)
