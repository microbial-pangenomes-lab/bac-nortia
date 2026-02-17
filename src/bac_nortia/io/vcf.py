"""Load VCF files into genotype sparse matrices using pysam."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from tqdm import tqdm

import pysam


def load_vcf(path: str) -> tuple[csr_matrix, list[str], list[str]]:
    """Load a VCF file into a sparse genotype matrix (dominant encoding).

    Any non-ref allele is encoded as 1 (dominant model).
    Variant names: {chrom}_{pos}_{ref}_{alt}

    Returns:
        Tuple of (matrix, feature_names, sample_names) where matrix is
        samples-as-rows.
    """
    vcf = pysam.VariantFile(path)
    sample_names = [str(s) for s in vcf.header.samples]
    n_samples = len(sample_names)

    feature_names = []
    data = []
    indices = []
    indptr = [0]

    for variant in tqdm(vcf, desc=f"Loading {path}", unit=" variants"):
        # Skip multi-allelic sites
        if variant.alts is None or len(variant.alts) > 1:
            continue

        # Skip filtered variants (keep PASS and unfiltered)
        filters = list(variant.filter.keys())
        if filters and "PASS" not in filters:
            continue

        alt = variant.alts[0]
        var_name = f"{variant.contig}_{variant.pos}_{variant.ref}_{alt}"
        feature_names.append(var_name)

        # Dominant encoding: any non-ref allele → 1
        for j, sample in enumerate(variant.samples.values()):
            gt = sample.get("GT", (None,))
            if gt is None:
                continue
            for allele in gt:
                if allele is not None and allele != 0:
                    indices.append(j)
                    data.append(1)
                    break

        indptr.append(len(indices))

    vcf.close()

    n_features = len(feature_names)
    if n_features == 0:
        raise ValueError(f"No variants passed filters in {path}")

    # Matrix is features-as-rows, samples-as-columns
    mat = csr_matrix(
        (np.array(data, dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
        shape=(n_features, n_samples),
    )

    # Transpose to samples-as-rows
    mat = mat.T.tocsr()

    return mat, feature_names, sample_names
