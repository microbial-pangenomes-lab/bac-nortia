"""Load VCF files into genotype sparse matrices using pysam."""

from __future__ import annotations

import numpy as np
import array
from scipy.sparse import csr_matrix
from tqdm import tqdm

from bac_nortia.io.utils import open_vcf


def load_vcf(path: str, min_af: float = 0.0, max_af: float = 1.0,
             keep_features: set[str] | None = None) -> tuple[csr_matrix, list[str], list[str]]:
    """Load a VCF into a samples-by-variants sparse matrix (dominant encoding, names `chrom_pos_ref_alt`).

    keep_features keeps only these variants and skips AF filtering.
    """
    vcf = open_vcf(path)
    sample_names = [str(s) for s in vcf.header.samples]
    n_samples = len(sample_names)

    feature_names = []

    # Compact typed buffers keep memory low while building the CSR arrays.
    data_buffer = array.array("b") 
    indices_buffer = array.array("I")
    indptr = array.array("Q", [0])

    for variant in tqdm(vcf, desc=f"Loading {path}", unit=" variants"):
        if variant.alts is None or len(variant.alts) > 1:
            continue

        # Keep PASS and unfiltered variants.
        filters = list(variant.filter.keys())
        if filters and "PASS" not in filters:
            continue

        # Collect carriers first so AF can be checked before committing to buffers.
        current_variant_indices = []
        for j, sample in enumerate(variant.samples.values()):
            gt = sample.get("GT", (None,))
            if gt is None:
                continue

            if any(allele is not None and allele != 0 for allele in gt):
                current_variant_indices.append(j)

        alt = variant.alts[0]
        var_name = f"{variant.contig}_{variant.pos}_{variant.ref}_{alt}"
        if keep_features is not None:
            if var_name not in keep_features:
                continue
        else:
            row_sum = len(current_variant_indices)
            if not (min_af <= row_sum / n_samples <= max_af and 0 < row_sum < n_samples):
                continue
        feature_names.append(var_name)

        for idx in current_variant_indices:
            indices_buffer.append(idx)
            data_buffer.append(1)

        indptr.append(len(indices_buffer))

    vcf.close()

    n_features = len(feature_names)
    if n_features == 0:
        raise ValueError(f"No variants passed filters in {path}")

    mat = csr_matrix(
        (np.frombuffer(data_buffer, dtype=np.int8), 
         np.frombuffer(indices_buffer, dtype=np.uint32), 
         np.frombuffer(indptr, dtype=np.uint64)),
        shape=(n_features, n_samples),
    )

    mat = mat.T.tocsr()

    return mat, feature_names, sample_names
