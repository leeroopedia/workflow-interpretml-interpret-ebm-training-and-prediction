"""
Visualization utilities for EBM model inspection.

Wraps InterpretML's explain_global/explain_local and the interpret
show() function for rendering interactive plots.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from interpret import show
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)

logger = logging.getLogger(__name__)

EBMModel = Union[ExplainableBoostingClassifier, ExplainableBoostingRegressor]


def show_global_explanation(
    model: EBMModel,
    name: Optional[str] = None,
) -> None:
    """Display global model explanation in a notebook or browser.

    Shows the learned shape function for each feature/interaction term,
    revealing how each input affects predictions across its range.

    Args:
        model: Fitted EBM model.
        name: Optional display name for the explanation.
    """
    explanation = model.explain_global(name=name)
    show(explanation)
    logger.info("Displaying global explanation")


def show_local_explanation(
    model: EBMModel,
    X: Union[pd.DataFrame, np.ndarray],
    y: Optional[Union[pd.Series, np.ndarray]] = None,
    name: Optional[str] = None,
) -> None:
    """Display local (per-sample) explanation in a notebook or browser.

    Decomposes each prediction into additive contributions from the
    intercept and each term.

    Args:
        model: Fitted EBM model.
        X: Feature matrix for samples to explain.
        y: Optional true target values.
        name: Optional display name.
    """
    explanation = model.explain_local(X, y, name=name)
    show(explanation)
    logger.info("Displaying local explanation for %d samples", len(X))


def save_global_explanation_html(
    model: EBMModel,
    output_dir: Union[str, Path],
    name: Optional[str] = None,
) -> Path:
    """Save global explanation plots as an HTML file.

    Args:
        model: Fitted EBM model.
        output_dir: Directory to save the HTML file.
        name: Optional display name.

    Returns:
        Path to the saved HTML file.
    """
    from interpret import preserve

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    explanation = model.explain_global(name=name)
    output_path = output_dir / "global_explanation.html"
    preserve(explanation, file_name=str(output_path))

    logger.info("Global explanation saved to %s", output_path)
    return output_path
