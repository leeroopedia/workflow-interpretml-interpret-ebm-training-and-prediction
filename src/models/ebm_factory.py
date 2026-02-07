"""
EBM model factory.

Creates ExplainableBoostingClassifier or ExplainableBoostingRegressor
instances from configuration dictionaries or YAML files.
"""

import logging
from typing import Any, Dict, Optional, Union

import numpy as np
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)

logger = logging.getLogger(__name__)

# Default parameters aligned with InterpretML defaults
CLASSIFIER_DEFAULTS = {
    "max_bins": 1024,
    "max_interaction_bins": 64,
    "interactions": 10,
    "outer_bags": 14,
    "validation_size": 0.15,
    "learning_rate": 0.015,
    "max_rounds": 50000,
    "early_stopping_rounds": 100,
    "early_stopping_tolerance": 1e-5,
    "max_leaves": 2,
    "greedy_ratio": 10.0,
    "smoothing_rounds": 75,
    "interaction_smoothing_rounds": 75,
    "min_samples_leaf": 4,
    "min_hessian": 1e-4,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "max_delta_step": 0.0,
    "random_state": 42,
    "n_jobs": -2,
}

REGRESSOR_DEFAULTS = {
    **CLASSIFIER_DEFAULTS,
    "learning_rate": 0.04,
    "smoothing_rounds": 500,
    "interaction_smoothing_rounds": 100,
    "min_hessian": 0.0,
}


def _extract_ebm_params(config: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a nested config dict into EBM constructor parameters.

    Handles both flat dicts and nested config with 'model', 'training',
    'regularization', and 'binning' sections.

    Args:
        config: Configuration dictionary (flat or nested).

    Returns:
        Flat dictionary of EBM-compatible parameters.
    """
    params = {}

    # Handle nested config sections
    if "model" in config:
        model_cfg = config["model"]
        for key in ["max_bins", "max_interaction_bins", "interactions",
                     "outer_bags", "validation_size"]:
            if key in model_cfg and model_cfg[key] is not None:
                params[key] = model_cfg[key]

    if "training" in config:
        train_cfg = config["training"]
        for key in ["learning_rate", "max_rounds", "early_stopping_rounds",
                     "early_stopping_tolerance", "max_leaves", "greedy_ratio",
                     "smoothing_rounds", "interaction_smoothing_rounds"]:
            if key in train_cfg and train_cfg[key] is not None:
                params[key] = train_cfg[key]

    if "regularization" in config:
        reg_cfg = config["regularization"]
        for key in ["min_samples_leaf", "min_hessian", "reg_alpha",
                     "reg_lambda", "max_delta_step"]:
            if key in reg_cfg and reg_cfg[key] is not None:
                params[key] = reg_cfg[key]

    if "binning" in config:
        bin_cfg = config["binning"]
        if "strategy" in bin_cfg and bin_cfg["strategy"] is not None:
            params["binning"] = bin_cfg["strategy"]

    if "data" in config:
        data_cfg = config["data"]
        if "random_state" in data_cfg and data_cfg["random_state"] is not None:
            params["random_state"] = data_cfg["random_state"]

    # Handle flat keys (override nested)
    for key in CLASSIFIER_DEFAULTS:
        if key in config and config[key] is not None:
            params[key] = config[key]

    return params


def create_ebm_classifier(
    config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> ExplainableBoostingClassifier:
    """Create an ExplainableBoostingClassifier with the given configuration.

    Args:
        config: Configuration dictionary. Can be nested (with 'model',
                'training', 'regularization' sections) or flat.
        **kwargs: Additional parameters that override config values.

    Returns:
        Configured ExplainableBoostingClassifier instance.
    """
    params = dict(CLASSIFIER_DEFAULTS)
    if config:
        params.update(_extract_ebm_params(config))
    params.update({k: v for k, v in kwargs.items() if v is not None})

    logger.info(
        "Creating EBM Classifier: lr=%.4f, max_rounds=%d, outer_bags=%d, "
        "interactions=%s, max_leaves=%d",
        params["learning_rate"],
        params["max_rounds"],
        params["outer_bags"],
        params["interactions"],
        params["max_leaves"],
    )

    return ExplainableBoostingClassifier(**params)


def create_ebm_regressor(
    config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> ExplainableBoostingRegressor:
    """Create an ExplainableBoostingRegressor with the given configuration.

    Args:
        config: Configuration dictionary. Can be nested or flat.
        **kwargs: Additional parameters that override config values.

    Returns:
        Configured ExplainableBoostingRegressor instance.
    """
    params = dict(REGRESSOR_DEFAULTS)
    if config:
        params.update(_extract_ebm_params(config))
    params.update({k: v for k, v in kwargs.items() if v is not None})

    logger.info(
        "Creating EBM Regressor: lr=%.4f, max_rounds=%d, outer_bags=%d, "
        "interactions=%s, max_leaves=%d",
        params["learning_rate"],
        params["max_rounds"],
        params["outer_bags"],
        params["interactions"],
        params["max_leaves"],
    )

    return ExplainableBoostingRegressor(**params)


def create_ebm(
    task: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    y: Optional[np.ndarray] = None,
    **kwargs: Any,
) -> Union[ExplainableBoostingClassifier, ExplainableBoostingRegressor]:
    """Create an EBM model, auto-detecting the task type if not specified.

    Task detection logic:
    1. If ``task`` is explicitly set, use it.
    2. If the config contains a ``model.task`` field, use it.
    3. If ``y`` is provided, auto-detect from target values:
       - Integer/boolean with <= 50 unique values -> classification
       - Otherwise -> regression

    Args:
        task: "classification" or "regression". None for auto-detect.
        config: Configuration dictionary.
        y: Target values for auto-detection.
        **kwargs: Additional parameters passed to the model constructor.

    Returns:
        ExplainableBoostingClassifier or ExplainableBoostingRegressor.

    Raises:
        ValueError: If task cannot be determined.
    """
    if task is None and config and "model" in config:
        task = config["model"].get("task")

    if task is None and y is not None:
        y_array = np.asarray(y)
        if y_array.dtype.kind in ("b", "O", "S", "U"):
            task = "classification"
        elif y_array.dtype.kind in ("i", "u"):
            n_unique = len(np.unique(y_array))
            task = "classification" if n_unique <= 50 else "regression"
        else:
            n_unique = len(np.unique(y_array[~np.isnan(y_array)]))
            task = "classification" if n_unique <= 20 else "regression"

    if task is None:
        raise ValueError(
            "Cannot determine task type. Provide task='classification' or "
            "task='regression', set it in config, or pass y for auto-detection."
        )

    logger.info("Task type: %s", task)

    if task == "classification":
        return create_ebm_classifier(config=config, **kwargs)
    elif task == "regression":
        return create_ebm_regressor(config=config, **kwargs)
    else:
        raise ValueError(f"Unknown task type: '{task}'. Use 'classification' or 'regression'.")
