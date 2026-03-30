"""Load VCF files into genotype sparse matrices using pysam."""

from __future__ import annotations

import numpy as np
import array
from scipy.sparse import csr_matrix
from tqdm import tqdm

import pysam


def load_vcf(path: str, min_af: float = 0.0, max_af: float = 1.0) -> tuple[csr_matrix, list[str], list[str]]:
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
    
    # Use array.array for memory efficiency
    data_buffer = array.array("b") 
    indices_buffer = array.array("I")
    indptr = array.array("Q", [0])

    for variant in tqdm(vcf, desc=f"Loading {path}", unit=" variants"):
        # Skip multi-allelic sites
        if variant.alts is None or len(variant.alts) > 1:
            continue

        # Skip filtered variants (keep PASS and unfiltered)
        filters = list(variant.filter.keys())
        if filters and "PASS" not in filters:
            continue

        # Dominant encoding: any non-ref allele → 1
        # Track indices for the current variant to calculate AF before committing to buffers
        current_variant_indices = []
        for j, sample in enumerate(variant.samples.values()):
            gt = sample.get("GT", (None,))
            if gt is None:
                continue
            
            # Check for any non-reference allele (dominant model)
            if any(allele is not None and allele != 0 for allele in gt):
                current_variant_indices.append(j)

        # Calculate Allele Frequency based on dominant encoding
        row_sum = len(current_variant_indices)
        af = row_sum / n_samples

        # Filter by AF and remove invariant features (0 < row_sum < n_samples)
        if not (min_af <= af <= max_af and 0 < row_sum < n_samples):
            continue

        alt = variant.alts[0]
        var_name = f"{variant.contig}_{variant.pos}_{variant.ref}_{alt}"
        feature_names.append(var_name)

        # Append identified indices to the global buffers
        for idx in current_variant_indices:
            indices_buffer.append(idx)
            data_buffer.append(1)

        indptr.append(len(indices_buffer))

    vcf.close()

    n_features = len(feature_names)
    if n_features == 0:
        raise ValueError(f"No variants passed filters in {path}")

    # Matrix is features-as-rows, samples-as-columns
    # Cast buffers to numpy arrays for CSR construction
    mat = csr_matrix(
        (np.frombuffer(data_buffer, dtype=np.int8), 
         np.frombuffer(indices_buffer, dtype=np.uint32), 
         np.frombuffer(indptr, dtype=np.uint64)),
        shape=(n_features, n_samples),
    )

    # Transpose to samples-as-rows
    mat = mat.T.tocsr()

    return mat, feature_names, sample_names
