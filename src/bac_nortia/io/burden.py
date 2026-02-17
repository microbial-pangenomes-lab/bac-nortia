"""Load rare VCF + regions → gene burden matrix."""

from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from tqdm import tqdm

import pysam


def _parse_regions(regions_path: str) -> list[tuple[str, str, int, int]]:
    """Parse regions TSV: gene_name \\t chrom:start-end

    Returns list of (gene_name, chrom, start, end).
    """
    regions = []
    with open(regions_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            gene_name = parts[0]
            coord = parts[1]
            chrom, span = coord.split(":")
            start, end = span.split("-")
            regions.append((gene_name, chrom, int(start), int(end)))
    return regions


def load_burden(
    vcf_path: str,
    regions_path: str,
) -> tuple[csr_matrix, list[str], list[str]]:
    """Build a gene burden matrix from rare VCF and region definitions.

    For each gene region, any variant within that region in a sample → 1.

    Returns:
        Tuple of (matrix, gene_names, sample_names) where matrix is
        samples-as-rows.
    """
    regions = _parse_regions(regions_path)

    vcf = pysam.VariantFile(vcf_path)
    sample_names = [str(s) for s in vcf.header.samples]
    n_samples = len(sample_names)
    sample_to_idx = {s: i for i, s in enumerate(sample_names)}

    gene_names = []
    n_genes = len(regions)

    # Use LIL for efficient row-by-row construction
    mat = lil_matrix((n_genes, n_samples), dtype=np.float32)

    for g_idx, (gene_name, chrom, start, end) in enumerate(tqdm(regions, desc="Building burden matrix")):
        gene_names.append(gene_name)
        try:
            for variant in vcf.fetch(chrom, start, end):
                if variant.alts is None:
                    continue
                for j, sample in enumerate(variant.samples.values()):
                    gt = sample.get("GT", (None,))
                    if gt is None:
                        continue
                    for allele in gt:
                        if allele is not None and allele != 0:
                            mat[g_idx, j] = 1
                            break
        except ValueError:
            # Region not found in VCF (different contig naming, etc.)
            pass

    vcf.close()

    # Convert to CSR and transpose to samples-as-rows
    mat = mat.tocsr().T.tocsr()
    return mat, gene_names, sample_names
