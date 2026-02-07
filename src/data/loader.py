"""
Dataset loading utilities.

Supports CSV files, pandas DataFrames, and common sklearn toy datasets
for quick experimentation.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_csv(
    path: Union[str, Path],
    target_column: str = "target",
    drop_columns: Optional[list] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load a CSV file and split into features and target.

    Args:
        path: Path to the CSV file.
        target_column: Name of the target column.
        drop_columns: Columns to drop before splitting.

    Returns:
        Tuple of (X DataFrame, y Series).

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        KeyError: If target_column is not found in the CSV.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)

    if target_column not in df.columns:
        raise KeyError(
            f"Target column '{target_column}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    if drop_columns:
        df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    y = df[target_column]
    X = df.drop(columns=[target_column])

    logger.info(
        "Loaded %d samples with %d features. Target: '%s'",
        len(X),
        X.shape[1],
        target_column,
    )
    return X, y


def load_dataset(
    name: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load a built-in sklearn dataset by name for quick experimentation.

    Args:
        name: Dataset name. One of "iris", "breast_cancer", "diabetes",
              "wine", "california_housing".

    Returns:
        Tuple of (X DataFrame, y Series).

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    from sklearn import datasets

    loaders = {
        "iris": datasets.load_iris,
        "breast_cancer": datasets.load_breast_cancer,
        "diabetes": datasets.load_diabetes,
        "wine": datasets.load_wine,
        "california_housing": datasets.fetch_california_housing,
    }

    if name not in loaders:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose from: {list(loaders.keys())}"
        )

    logger.info("Loading built-in dataset: %s", name)
    data = loaders[name]()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    logger.info("Loaded %d samples with %d features", len(X), X.shape[1])
    return X, y
