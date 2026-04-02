"""Load rare VCF + regions → gene burden matrix."""

from __future__ import annotations

import numpy as np
import array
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
    min_af: float = 0.0,
    max_af: float = 1.0,
) -> tuple[csr_matrix, list[str], list[str]]:
    """Build a gene burden matrix from VCF and region definitions.

       For each gene region, variants are first filtered by Allele Frequency (AF) 
       and invariance. Any passing variant within that region in a sample → 1.

       Returns:
           Tuple of (matrix, gene_names, sample_names) where matrix is
           samples-as-rows.
    """
    
    regions = _parse_regions(regions_path)

    vcf = pysam.VariantFile(vcf_path)
    sample_names = [str(s) for s in vcf.header.samples]
    n_samples = len(sample_names)

    gene_names = []
    
    # Use memory-efficient buffers for sparse matrix construction (from rtab.py)
    data_buffer = array.array("b") 
    indices_buffer = array.array("I")
    indptr = array.array("Q", [0])

    for gene_name, chrom, start, end in tqdm(regions, desc="Building burden matrix"):
        # Track which samples have a variant in this gene region
        # Use a set to handle the 'burden' logic (any variant in region -> 1)
        samples_with_burden = set()
        
        try:
            for variant in vcf.fetch(chrom, start, end):
                if variant.alts is None:
                    continue
                
                # Identify samples carrying the variant (dominant encoding)
                variant_indices = []
                for j, sample in enumerate(variant.samples.values()):
                    gt = sample.get("GT", (None,))
                    if gt is None:
                        continue
                    if any(allele is not None and allele != 0 for allele in gt):
                        variant_indices.append(j)

                # Calculate Allele Frequency for the individual variant
                row_sum = len(variant_indices)
                af = row_sum / n_samples

                # Filter variant by AF and remove invariants
                if not (min_af <= af <= max_af and 0 < row_sum < n_samples):
                    continue

                # If variant passes filter, add these samples to the gene burden set
                samples_with_burden.update(variant_indices)
                
        except ValueError:
            # Region not found in VCF (different contig naming, etc.)
            pass

        # If the gene has any burden after filtering, record it
        if samples_with_burden:
            gene_names.append(gene_name)
            for s_idx in sorted(list(samples_with_burden)):
                indices_buffer.append(s_idx)
                data_buffer.append(1)
            indptr.append(len(indices_buffer))

    vcf.close()

    n_genes_filtered = len(gene_names)
    if n_genes_filtered == 0:
        raise ValueError(f"No genes passed filters in {vcf_path}")

    # Build CSR matrix using buffers (Feature-by-Sample)
    mat = csr_matrix(
        (np.frombuffer(data_buffer, dtype=np.int8), 
         np.frombuffer(indices_buffer, dtype=np.uint32), 
         np.frombuffer(indptr, dtype=np.uint64)),
        shape=(n_genes_filtered, n_samples),
    )

    # Transpose to samples-as-rows
    return mat.T.tocsr(), gene_names, sample_names
