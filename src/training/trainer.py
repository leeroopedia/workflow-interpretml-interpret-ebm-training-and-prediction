"""
EBM training pipeline.

Orchestrates the six steps of EBM training:
1. Data preparation and validation
2. Feature binning and discretization
3. Interaction detection
4. Bagged gradient boosting
5. Model aggregation and postprocessing
6. Prediction

Steps 1-5 are handled internally by InterpretML's fit() method.
This module provides a clean interface with logging, timing, and
artifact management.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)

logger = logging.getLogger(__name__)

EBMModel = Union[ExplainableBoostingClassifier, ExplainableBoostingRegressor]


class EBMTrainer:
    """Manages the end-to-end EBM training workflow.

    This class wraps InterpretML's EBM training pipeline with structured
    logging, model persistence, and inspection utilities. The six
    internal steps (data prep, binning, interaction detection, boosting,
    aggregation, and prediction readiness) are all executed within the
    ``fit()`` call.

    Attributes:
        model: The EBM model instance.
        is_fitted: Whether the model has been trained.
        train_duration_seconds: Wall-clock training time.
    """

    def __init__(self, model: EBMModel) -> None:
        """Initialize the trainer with an EBM model.

        Args:
            model: An ExplainableBoostingClassifier or
                   ExplainableBoostingRegressor instance.
        """
        self.model = model
        self.is_fitted = False
        self.train_duration_seconds: Optional[float] = None

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        sample_weight: Optional[np.ndarray] = None,
        init_score: Optional[np.ndarray] = None,
    ) -> EBMModel:
        """Train the EBM model.

        Internally executes all six workflow steps:
        - Data Preparation and Validation
        - Feature Binning and Discretization
        - Interaction Detection
        - Bagged Gradient Boosting
        - Model Aggregation and Postprocessing
        - Prediction readiness

        Args:
            X: Training features. Accepts DataFrame, numpy array, or
               any array-like structure.
            y: Target values.
            sample_weight: Optional per-sample weights.
            init_score: Optional initialization scores for transfer
                        learning or stacking.

        Returns:
            The fitted EBM model.
        """
        n_samples = len(X)
        n_features = X.shape[1] if hasattr(X, "shape") else len(X[0]) if len(X) > 0 else 0

        logger.info("=" * 60)
        logger.info("Starting EBM Training")
        logger.info("=" * 60)
        logger.info("Samples: %d, Features: %d", n_samples, n_features)
        logger.info(
            "Model type: %s",
            "Classifier" if isinstance(self.model, ExplainableBoostingClassifier)
            else "Regressor",
        )

        start_time = time.time()

        logger.info("Step 1/6: Data Preparation and Validation")
        logger.info("Step 2/6: Feature Binning and Discretization")
        logger.info("Step 3/6: Interaction Detection")
        logger.info("Step 4/6: Bagged Gradient Boosting")
        logger.info("Step 5/6: Model Aggregation and Postprocessing")

        fit_kwargs: Dict[str, Any] = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if init_score is not None:
            fit_kwargs["init_score"] = init_score

        self.model.fit(X, y, **fit_kwargs)

        self.train_duration_seconds = time.time() - start_time
        self.is_fitted = True

        logger.info("Step 6/6: Model ready for Prediction")
        logger.info("Training completed in %.2f seconds", self.train_duration_seconds)
        self._log_model_summary()

        return self.model

    def _log_model_summary(self) -> None:
        """Log a summary of the fitted model."""
        model = self.model
        n_terms = len(model.term_features_)
        n_mains = sum(1 for t in model.term_features_ if len(t) == 1)
        n_interactions = n_terms - n_mains

        logger.info("-" * 40)
        logger.info("Model Summary:")
        logger.info("  Features: %d", model.n_features_in_)
        logger.info("  Main effect terms: %d", n_mains)
        logger.info("  Interaction terms: %d", n_interactions)
        logger.info("  Total terms: %d", n_terms)

        if isinstance(model, ExplainableBoostingClassifier):
            logger.info("  Classes: %s", list(model.classes_))

        logger.info("  Link function: %s", model.link_)
        logger.info("-" * 40)

    def save_model(self, path: Union[str, Path]) -> Path:
        """Save the fitted model to disk using joblib.

        Args:
            path: Output file path (typically .joblib extension).

        Returns:
            The path where the model was saved.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self.is_fitted:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model, path)
        logger.info("Model saved to %s", path)
        return path

    @staticmethod
    def load_model(path: Union[str, Path]) -> EBMModel:
        """Load a previously saved EBM model.

        Args:
            path: Path to the saved model file.

        Returns:
            The loaded EBM model.
        """
        path = Path(path)
        model = joblib.load(path)
        logger.info("Model loaded from %s", path)
        return model

    def get_feature_importances(self) -> pd.DataFrame:
        """Get feature importances as a sorted DataFrame.

        Returns:
            DataFrame with columns ['term', 'importance'] sorted by
            importance descending.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self.is_fitted:
            raise RuntimeError("Model has not been fitted yet.")

        importances = self.model.term_importances()
        term_names = self.model.term_names_

        df = pd.DataFrame({
            "term": term_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        return df
