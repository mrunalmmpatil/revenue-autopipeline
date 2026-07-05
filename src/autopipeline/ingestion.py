"""Dataset loading: CSV/Parquet in, DataFrame out."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".csv", ".parquet", ".pq"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a tabular dataset from CSV or Parquet.

    Column names are stripped of surrounding whitespace; duplicate header
    names are deduplicated by pandas (``col``, ``col.1``, ...).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}"
        )
    df.columns = [str(c).strip() for c in df.columns]
    logger.info("Loaded %s: %d rows x %d columns", path.name, len(df), df.shape[1])
    return df
