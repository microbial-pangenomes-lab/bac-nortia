"""Shared pytest fixtures for bac-nortia tests."""

from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

# ---------------------------------------------------------------------------
# TabPFN availability flag
# ---------------------------------------------------------------------------
HAS_TABPFN = importlib.util.find_spec("tabpfn") is not None
HAS_TABICL = importlib.util.find_spec("tabicl") is not None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Absolute path to the shared data directory."""
    return Path(__file__).parent / "data"


@pytest.fixture
def binary_small() -> tuple[np.ndarray, np.ndarray]:
    """50×20 synthetic binary classification dataset (seed 42, ~50% balance)."""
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
    """Small phenotype TSV (4 samples, columns: strain, pheno1, pheno2)."""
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
    """Small Rtab file with continuous float values."""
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
    """Small panfeed TSV (3 features × 4 samples), tab-delimited."""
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
    """Small plain Rtab file (6 features × 4 samples), tab-delimited."""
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
    """Rtab file where every feature name contains underscores."""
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
    """Panfeed TSV where every feature name contains underscores."""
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
    """Simple sparse matrix for testing."""
    return csr_matrix(np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32))


@pytest.fixture
def has_tabpfn() -> bool:
    """True if the tabpfn package is importable."""
    return HAS_TABPFN
