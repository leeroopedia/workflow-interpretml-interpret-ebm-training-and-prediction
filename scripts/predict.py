#!/usr/bin/env python3
"""
Generate predictions from a trained EBM model.

Loads a saved model and produces predictions for new data.
Optionally includes class probabilities and per-term contributions.

Usage:
    # Basic prediction
    python scripts/predict.py --model outputs/models/ebm_model.joblib \\
                              --data-path data/new_data.csv

    # Include probabilities and term contributions
    python scripts/predict.py --model outputs/models/ebm_model.joblib \\
                              --data-path data/new_data.csv \\
                              --include-probabilities \\
                              --include-contributions

    # Show all options
    python scripts/predict.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.predictor import EBMPredictor
from src.training.trainer import EBMTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the saved model (.joblib file).",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to a CSV file with features for prediction.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/predictions/predictions.csv",
        help="Output CSV path for predictions.",
    )
    parser.add_argument(
        "--include-probabilities",
        action="store_true",
        help="Include class probability columns (classification only).",
    )
    parser.add_argument(
        "--include-contributions",
        action="store_true",
        help="Include per-term contribution columns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load model
    model = EBMTrainer.load_model(args.model)
    predictor = EBMPredictor(model)

    # Load data
    data_path = Path(args.data_path)
    if not data_path.exists():
        logger.error("Data file not found: %s", data_path)
        sys.exit(1)

    X = pd.read_csv(data_path)
    logger.info("Loaded %d samples from %s", len(X), data_path)

    # Remove target column if present (for convenience)
    if "target" in X.columns:
        X = X.drop(columns=["target"])

    # Generate predictions
    predictions = predictor.predict(X)
    results = pd.DataFrame({"prediction": predictions})

    # Optional: class probabilities
    if args.include_probabilities:
        try:
            proba = predictor.predict_proba(X)
            for i, cls in enumerate(model.classes_):
                results[f"prob_{cls}"] = proba[:, i]
        except AttributeError:
            logger.warning("Probabilities not available for regression models.")

    # Optional: per-term contributions
    if args.include_contributions:
        contributions = predictor.get_term_contributions(X)
        results = pd.concat([results, contributions], axis=1)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info("Predictions saved to %s (%d rows)", output_path, len(results))


if __name__ == "__main__":
    main()
