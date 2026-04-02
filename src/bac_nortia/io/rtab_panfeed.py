"""Load Rtab-format files (tab or space delimited, gzip-aware) into sparse matrices."""

from __future__ import annotations
import logging
import numpy as np
import array
from scipy.sparse import csr_matrix
from tqdm import tqdm
from bac_nortia.io.utils import detect_delimiter, open_file

logger = logging.getLogger(__name__)

def load_rtab_panfeed(path: str, min_af: float, max_af: float) -> tuple[csr_matrix, list[str], list[str]]:
    """
    Load an Rtab or panfeed-format file into a sparse matrix with optimized memory usage.

    These files are typically feature-by-sample (e.g., gene presence/absence or k-mer counts). 
    This function filters features by Allele Frequency (AF) and returns a 
    sample-by-feature CSR matrix.
    """
    
    with open_file(path) as f:
        # Read header and identify samples
        header = f.readline().rstrip("\n")
        delimiter = detect_delimiter(header)
        parts = header.split(delimiter)
        sample_names = [str(s) for s in parts[1:]]
        n_samples = len(sample_names)

        # Initialize memory-efficient buffers
        feature_names = []
        data_buffer = array.array("b") 
        indices_buffer = array.array("I")
        indptr = array.array("Q", [0])
        filt_count = 0

        # Process file line by line
        for line in tqdm(f, desc=f"Filtering & Loading {path}"):
            parts = line.rstrip("\n").split(delimiter)
            if not parts or len(parts) < 2:
                continue
                
            # Efficiently calculate sum for AF filtering
            row_sum = sum(int(parts[j]) for j in range(1, len(parts)))
            af = row_sum / n_samples

            # Filter by AF and remove invariant features
            if min_af <= af <= max_af and 0 < row_sum < n_samples:
                feature_names.append(parts[0])
                
                # Store non-zero entries only
                for j in range(1, len(parts)):
                    val = int(parts[j])
                    if val != 0:
                        indices_buffer.append(j - 1) 
                        data_buffer.append(val)
                
                # Update pointer to the end of the current row entries
                indptr.append(len(indices_buffer))
            else:
                filt_count += 1

    logger.info(f"Total filtered features: {filt_count}")
        
    # Cast buffers to numpy arrays for CSR construction
    final_data = np.frombuffer(data_buffer, dtype=np.int8)
    final_indices = np.frombuffer(indices_buffer, dtype=np.uint32)
    final_indptr = np.frombuffer(indptr, dtype=np.uint64)
        
    # Construct Sparse Matrix (Feature-major)
    mat = csr_matrix(
        (final_data, final_indices, final_indptr),
        shape=(len(feature_names), n_samples),
    )
    
    # Transpose to Sample-major (Samples as rows)
    return mat.T.tocsr(), feature_names, sample_names
