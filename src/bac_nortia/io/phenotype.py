"""Load phenotype TSV files."""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_phenotypes(path: str, column: str | None = None) -> pd.Series:
    """Load a numeric phenotype Series (indexed by strain) from a TSV; `column` defaults to the last column."""
    # Read sample IDs as text so "000001" stays "000001".
    id_col = pd.read_csv(path, sep="\t", nrows=0).columns[0]
    df = pd.read_csv(path, sep="\t", index_col=0, dtype={id_col: str})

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
