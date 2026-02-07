"""
EBM prediction and per-term explanation utilities.

Wraps InterpretML's prediction pipeline (Step 6 of the workflow):
- Discretize features using learned bins
- Look up term scores for each bin
- Sum contributions across terms plus intercept
- Apply inverse link function for final predictions
"""

import logging
from typing import Optional, Union

import numpy as np
import pandas as pd
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)

logger = logging.getLogger(__name__)

EBMModel = Union[ExplainableBoostingClassifier, ExplainableBoostingRegressor]


class EBMPredictor:
    """Generate predictions and per-term explanations from a fitted EBM.

    The EBM prediction process:
    1. Bin input features using the learned bin definitions.
    2. Look up each term's contribution from its score tensor.
    3. Sum all term contributions with the intercept.
    4. Apply the inverse link function (e.g., logistic for classification).

    Attributes:
        model: The fitted EBM model.
    """

    def __init__(self, model: EBMModel) -> None:
        """Initialize with a fitted EBM model.

        Args:
            model: A fitted ExplainableBoostingClassifier or
                   ExplainableBoostingRegressor.
        """
        self.model = model

    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        init_score: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Generate predictions.

        For classifiers, returns predicted class labels.
        For regressors, returns predicted values.

        Args:
            X: Feature matrix for prediction.
            init_score: Optional initialization scores.

        Returns:
            Array of predictions.
        """
        if init_score is not None:
            preds = self.model.predict(X, init_score=init_score)
        else:
            preds = self.model.predict(X)

        logger.info("Generated predictions for %d samples", len(preds))
        return preds

    def predict_proba(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        init_score: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Generate class probability predictions (classification only).

        Args:
            X: Feature matrix for prediction.
            init_score: Optional initialization scores.

        Returns:
            Array of shape (n_samples, n_classes) with probabilities.

        Raises:
            AttributeError: If the model is a regressor.
        """
        if not isinstance(self.model, ExplainableBoostingClassifier):
            raise AttributeError(
                "predict_proba is only available for classification models."
            )

        if init_score is not None:
            proba = self.model.predict_proba(X, init_score=init_score)
        else:
            proba = self.model.predict_proba(X)

        logger.info("Generated probability predictions for %d samples", len(proba))
        return proba

    def explain_local(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
    ):
        """Generate local (per-sample) explanations.

        Each prediction is decomposed into additive contributions from
        the intercept and each term (feature or interaction).

        Args:
            X: Feature matrix for samples to explain.
            y: Optional true target values for display.

        Returns:
            InterpretML EBMExplanation object with per-sample breakdowns.
        """
        explanation = self.model.explain_local(X, y)
        logger.info("Generated local explanations for %d samples", len(X))
        return explanation

    def explain_global(self):
        """Generate global model explanation.

        Shows the learned shape function for each term, revealing how
        each feature contributes to predictions across its range.

        Returns:
            InterpretML EBMExplanation object with global feature shapes.
        """
        explanation = self.model.explain_global()
        logger.info("Generated global explanation with %d terms", len(self.model.term_names_))
        return explanation

    def get_term_contributions(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> pd.DataFrame:
        """Get per-term score contributions for each sample.

        This exposes the raw additive decomposition:
        prediction = intercept + sum(term_contributions)

        Args:
            X: Feature matrix.

        Returns:
            DataFrame with one column per term, showing each term's
            contribution to each sample's prediction.
        """
        local_expl = self.model.explain_local(X)
        n_samples = len(X)
        term_names = self.model.term_names_

        contributions = {}
        for i, name in enumerate(term_names):
            scores = []
            for sample_idx in range(n_samples):
                data = local_expl.data(sample_idx)
                if "scores" in data:
                    scores.append(data["scores"][i])
                else:
                    scores.append(0.0)
            contributions[name] = scores

        df = pd.DataFrame(contributions)
        logger.info(
            "Extracted term contributions: %d samples x %d terms",
            n_samples,
            len(term_names),
        )
        return df

    def save_predictions(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        path: str,
        include_probabilities: bool = True,
    ) -> None:
        """Save predictions to a CSV file.

        Args:
            X: Feature matrix.
            path: Output CSV path.
            include_probabilities: Whether to include class probabilities
                                   for classification models.
        """
        results = pd.DataFrame()
        results["prediction"] = self.predict(X)

        if include_probabilities and isinstance(self.model, ExplainableBoostingClassifier):
            proba = self.predict_proba(X)
            for i, cls in enumerate(self.model.classes_):
                results[f"prob_{cls}"] = proba[:, i]

        results.to_csv(path, index=False)
        logger.info("Predictions saved to %s", path)
