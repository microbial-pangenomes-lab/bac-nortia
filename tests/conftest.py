"""Shared pytest fixtures for bac-nortia tests."""

from __future__ import annotations

import gzip
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

IN_GITHUB_ACTIONS = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
HAS_TABPFN_AUTH = bool(os.environ.get("TABPFN_TOKEN")) or (Path.home() / ".cache" / "tabpfn" / "auth_token").is_file()
HAS_TABPFN = not IN_GITHUB_ACTIONS and importlib.util.find_spec("tabpfn") is not None and HAS_TABPFN_AUTH
HAS_TABICL = not IN_GITHUB_ACTIONS and importlib.util.find_spec("tabicl") is not None


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return Path(__file__).parent / "data"


@pytest.fixture
def binary_small() -> tuple[np.ndarray, np.ndarray]:
    """50x20 synthetic binary dataset (seed 42, about 50% positives)."""
    rng = np.random.default_rng(42)
    X = rng.random((50, 20)).astype(np.float32)
    y = rng.integers(0, 2, size=50)
    return X, y


@pytest.fixture
def continuous_small() -> tuple[np.ndarray, np.ndarray]:
    """50×20 synthetic regression dataset (seed 42)."""
    rng = np.random.default_rng(42)
    X = rng.random((50, 20)).astype(np.float32)
    y = rng.standard_normal(50).astype(np.float32)
    return X, y


@pytest.fixture
def phenotype_tsv(tmp_path: Path) -> Path:
    """4 samples; columns strain, pheno1, pheno2."""
    p = tmp_path / "phenotypes.tsv"
    p.write_text(
        "strain\tpheno1\tpheno2\n"
        "sampleA\t1.0\t0\n"
        "sampleB\t2.0\t1\n"
        "sampleC\t3.0\t0\n"
        "sampleD\t4.0\t1\n"
    )
    return p

@pytest.fixture
def rtab_float(tmp_path: Path) -> Path:
    p = tmp_path / "embeddings.Rtab"
    p.write_text(
        "Feature\tsampleA\tsampleB\tsampleC\tsampleD\n"
        "emb1\t0.1\t-0.5\t1.2\t0.0\n"
        "emb2\t-1.0\t0.5\t0.0\t2.1\n"
        "emb3\t0.0\t0.0\t3.14\t-0.9\n"
    )
    return p

@pytest.fixture
def panfeed_tsv(tmp_path: Path) -> Path:
    """3 features x 4 samples."""
    p = tmp_path / "hashes_to_patterns.tsv"
    p.write_text(
        "hashed_pattern\tsampleA\tsampleB\tsampleC\tsampleD\n"
        "hash001\t1\t0\t1\t0\n"
        "hash002\t0\t1\t0\t1\n"
        "hash003\t1\t1\t0\t0\n"
    )
    return p


@pytest.fixture
def rtab_plain(tmp_path: Path) -> Path:
    """6 features x 4 samples."""
    p = tmp_path / "features.Rtab"
    p.write_text(
        "Gene\tsampleA\tsampleB\tsampleC\tsampleD\n"
        "geneA\t1\t0\t1\t0\n"
        "geneB\t0\t1\t0\t1\n"
        "geneC\t1\t1\t0\t0\n"
        "geneD\t0\t0\t1\t1\n"
        "geneE\t1\t0\t0\t1\n"
        "geneF\t0\t1\t1\t0\n"
    )
    return p


@pytest.fixture
def rtab_underscores(tmp_path: Path) -> Path:
    """Every feature name contains underscores."""
    p = tmp_path / "features_underscores.Rtab"
    p.write_text(
        "Gene\tsampleA\tsampleB\tsampleC\tsampleD\n"
        "gene_A_B\t1\t0\t1\t0\n"
        "locus_000001\t0\t1\t0\t1\n"
        "group_1_feature\t1\t1\t0\t0\n"
    )
    return p


@pytest.fixture
def panfeed_underscores(tmp_path: Path) -> Path:
    """Every feature name contains underscores."""
    p = tmp_path / "hashes_underscores.tsv"
    p.write_text(
        "hashed_pattern\tsampleA\tsampleB\tsampleC\tsampleD\n"
        "kmer_variant_001\t1\t0\t1\t0\n"
        "hash_abc_def\t0\t1\t0\t1\n"
        "pattern_group_3\t1\t1\t0\t0\n"
    )
    return p


@pytest.fixture
def rtab_with_missing_samples(tmp_path: Path) -> Path:
    """Rtab file with some samples missing from others."""
    p = tmp_path / "features_missing_samples.Rtab"
    p.write_text(
        "Gene\tsampleA\tsampleB\tsampleC\tsampleD\n"
        "geneA\t1\t0\t1\t0\n"
        "geneB\t0\t1\t0\t1\n"
        "geneC\t1\t1\t0\t0\n"
    )
    return p


@pytest.fixture
def simple_sparse_matrix():
    return csr_matrix(np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32))


@pytest.fixture
def has_tabpfn() -> bool:
    return HAS_TABPFN
