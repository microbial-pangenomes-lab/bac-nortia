"""Load rare VCF + regions → gene burden matrix."""

from __future__ import annotations

import numpy as np
import array
from scipy.sparse import lil_matrix, csr_matrix
from tqdm import tqdm

from bac_nortia.io.utils import open_vcf


def _parse_regions(regions_path: str) -> list[tuple[str, str, int, int]]:
    """Parse a `gene_name<TAB>chrom:start-end` TSV into (gene, chrom, start, end) tuples."""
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
    keep_features: set[str] | None = None,
) -> tuple[csr_matrix, list[str], list[str]]:
    """Build a samples-by-genes burden matrix: 1 if a sample carries any AF-filtered, non-invariant variant in the gene.

    keep_features keeps only these genes and counts all their variants (no AF filter).
    """
    regions = _parse_regions(regions_path)
    if keep_features is not None:
        regions = [r for r in regions if r[0] in keep_features]

    vcf = open_vcf(vcf_path)
    sample_names = [str(s) for s in vcf.header.samples]
    n_samples = len(sample_names)

    gene_names = []
    
    # Compact typed buffers keep memory low while building the CSR arrays.
    data_buffer = array.array("b") 
    indices_buffer = array.array("I")
    indptr = array.array("Q", [0])

    for gene_name, chrom, start, end in tqdm(regions, desc="Building burden matrix"):
        samples_with_burden = set()
        
        try:
            for variant in vcf.fetch(chrom, start, end):
                if variant.alts is None:
                    continue
                
                # Dominant encoding: any non-ref allele counts.
                variant_indices = []
                for j, sample in enumerate(variant.samples.values()):
                    gt = sample.get("GT", (None,))
                    if gt is None:
                        continue
                    if any(allele is not None and allele != 0 for allele in gt):
                        variant_indices.append(j)

                row_sum = len(variant_indices)
                if keep_features is None and not (
                        min_af <= row_sum / n_samples <= max_af and 0 < row_sum < n_samples):
                    continue

                samples_with_burden.update(variant_indices)
                
        except ValueError:
            # Contig missing from the VCF (e.g. different naming); skip the region.
            pass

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

    mat = csr_matrix(
        (np.frombuffer(data_buffer, dtype=np.int8), 
         np.frombuffer(indices_buffer, dtype=np.uint32), 
         np.frombuffer(indptr, dtype=np.uint64)),
        shape=(n_genes_filtered, n_samples),
    )

    return mat.T.tocsr(), gene_names, sample_names
