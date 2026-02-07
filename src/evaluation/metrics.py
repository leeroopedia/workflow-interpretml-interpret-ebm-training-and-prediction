"""
Model evaluation metrics.

Computes standard metrics for classification and regression tasks
to assess EBM model quality.
"""

import logging
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)

logger = logging.getLogger(__name__)

EBMModel = Union[ExplainableBoostingClassifier, ExplainableBoostingRegressor]


def evaluate_model(
    model: EBMModel,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    dataset_name: str = "test",
) -> Dict[str, Any]:
    """Evaluate a fitted EBM model on a dataset.

    Automatically selects appropriate metrics based on whether the model
    is a classifier or regressor.

    Args:
        model: Fitted EBM model.
        X: Feature matrix.
        y: True target values.
        dataset_name: Label for logging (e.g., "train", "test").

    Returns:
        Dictionary of metric name -> value.
    """
    y_pred = model.predict(X)
    y_true = np.asarray(y)

    if isinstance(model, ExplainableBoostingClassifier):
        metrics = _evaluate_classifier(model, X, y_true, y_pred)
    else:
        metrics = _evaluate_regressor(y_true, y_pred)

    logger.info("Evaluation on %s set:", dataset_name)
    for name, value in metrics.items():
        if isinstance(value, float):
            logger.info("  %s: %.4f", name, value)
        else:
            logger.info("  %s: %s", name, value)

    return metrics


def _evaluate_classifier(
    model: ExplainableBoostingClassifier,
    X: Union[pd.DataFrame, np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute classification metrics.

    Args:
        model: Fitted classifier.
        X: Feature matrix.
        y_true: True labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary of classification metrics.
    """
    metrics: Dict[str, Any] = {}

    metrics["accuracy"] = accuracy_score(y_true, y_pred)

    n_classes = len(model.classes_)
    average = "binary" if n_classes == 2 else "weighted"

    metrics["precision"] = precision_score(y_true, y_pred, average=average, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, average=average, zero_division=0)
    metrics["f1"] = f1_score(y_true, y_pred, average=average, zero_division=0)

    try:
        y_proba = model.predict_proba(X)
        if n_classes == 2:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
            metrics["log_loss"] = log_loss(y_true, y_proba)
        else:
            metrics["roc_auc"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="weighted"
            )
            metrics["log_loss"] = log_loss(y_true, y_proba)
    except (ValueError, IndexError) as e:
        logger.warning("Could not compute AUC/log_loss: %s", e)

    return metrics


def _evaluate_regressor(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute regression metrics.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary of regression metrics.
    """
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mse": mean_squared_error(y_true, y_pred),
    }
