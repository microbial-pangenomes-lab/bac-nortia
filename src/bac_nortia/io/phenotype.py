"""Load phenotype TSV files."""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_phenotypes(path: str, column: str | None = None) -> pd.Series:
    """Load phenotype vector from a TSV file.

    The file must have a first column with strain names (used as index)
    and one or more numeric phenotype columns.

    Args:
        path: Path to the phenotype TSV file.
        column: Name of the phenotype column. If None, uses the last column.

    Returns:
        pd.Series indexed by strain name with numeric phenotype values.
    """
    df = pd.read_csv(path, sep="\t", index_col=0)

    if df.shape[1] < 1:
        raise ValueError("Phenotype file must contain at least one phenotype column")

    df.index = df.index.astype(str)

    if df.index.duplicated().any():
        raise ValueError("Phenotype file contains duplicated sample names")

    if column is None:
        series = df.iloc[:, -1]
    else:
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found. Available: {list(df.columns)}")
        series = df[column]

    series = series.dropna()

    if not np.issubdtype(series.values.dtype, np.number):
        raise ValueError("Phenotype values must be numeric")

    series.index = series.index.astype(str)
    series.index.name = "strain"
    return series
