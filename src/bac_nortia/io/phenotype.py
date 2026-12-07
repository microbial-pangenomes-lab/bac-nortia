"""Load phenotype TSV files."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _examples(names, n: int = 5) -> str:
    names = list(names)
    shown = ", ".join(repr(s) for s in names[:n])
    return shown + (f" and {len(names) - n} more" if len(names) > n else "")


def drop_duplicate_samples(df: pd.DataFrame, what: str) -> pd.DataFrame:
    """One row per sample: identical repeats warn, conflicting ones raise."""
    repeated = df.index.duplicated(keep=False)
    if not repeated.any():
        return df
    rows = df[repeated]
    # conflict: repeated rows differ in any column
    distinct = rows.reset_index().drop_duplicates()
    counts = distinct.iloc[:, 0].value_counts()
    conflicting = counts.index[counts > 1]
    if len(conflicting):
        raise ValueError(f"{what} lists {len(conflicting)} sample(s) more than once with different "
                         f"values: {_examples(conflicting)}. Each sample must appear once.")
    names = rows.index.unique()
    logger.warning("%s lists %d sample(s) more than once with the same values (%s); keeping one row each",
                   what, len(names), _examples(names))
    return df[~df.index.duplicated(keep="first")]


def load_phenotypes(path: str, column: str | None = None) -> pd.Series:
    """Load a numeric phenotype Series (indexed by strain) from a TSV; `column` defaults to the last column."""
    # Read sample IDs as text so "000001" stays "000001".
    id_col = pd.read_csv(path, sep="\t", nrows=0).columns[0]
    df = pd.read_csv(path, sep="\t", index_col=0, dtype={id_col: str})

    if df.shape[1] < 1:
        raise ValueError("Phenotype file must contain at least one phenotype column")

    df.index = df.index.astype(str)

    df = drop_duplicate_samples(df, f"Phenotype file {path}")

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
