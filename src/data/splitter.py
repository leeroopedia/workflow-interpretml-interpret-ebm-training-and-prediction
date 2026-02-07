"""
Train/test splitting utilities.

Provides stratified splitting for classification and random splitting
for regression tasks.
"""

import logging
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def train_test_split_data(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: Optional[bool] = None,
) -> Tuple:
    """Split data into training and test sets.

    Automatically stratifies for classification tasks (when target has
    fewer than 50 unique values) unless explicitly overridden.

    Args:
        X: Feature matrix.
        y: Target values.
        test_size: Fraction of data to use for testing.
        random_state: Random seed for reproducibility.
        stratify: Whether to stratify. None means auto-detect based on
                  target cardinality.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    y_array = np.asarray(y)
    n_unique = len(np.unique(y_array[~np.isnan(y_array)] if y_array.dtype.kind == "f" else y_array))

    if stratify is None:
        stratify_values = y if n_unique <= 50 else None
        task_hint = "classification" if n_unique <= 50 else "regression"
    else:
        stratify_values = y if stratify else None
        task_hint = "classification" if stratify else "regression"

    logger.info(
        "Splitting data: %d samples, test_size=%.2f, task=%s, stratified=%s",
        len(X),
        test_size,
        task_hint,
        stratify_values is not None,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_values
    )

    logger.info("Train: %d samples, Test: %d samples", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test
