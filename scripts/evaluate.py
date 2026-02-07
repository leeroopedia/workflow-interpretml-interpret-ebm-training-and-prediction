#!/usr/bin/env python3
"""
Evaluate a trained EBM model on a dataset.

Computes classification or regression metrics and displays feature
importances for model inspection.

Usage:
    python scripts/evaluate.py --model outputs/models/ebm_model.joblib \\
                               --data-path data/test_data.csv \\
                               --target target_col

    python scripts/evaluate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_csv
from src.evaluation.metrics import evaluate_model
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
        help="Path to a CSV file with features and target.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="target",
        help="Name of the target column (default: 'target').",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path for metrics. Prints to stdout if omitted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = EBMTrainer.load_model(args.model)
    X, y = load_csv(args.data_path, target_column=args.target)

    metrics = evaluate_model(model, X, y, dataset_name="evaluation")

    # Feature importances
    importances = model.term_importances()
    term_names = model.term_names_
    sorted_idx = importances.argsort()[::-1]

    logger.info("\nFeature Importances (top 15):")
    for i in sorted_idx[:15]:
        logger.info("  %-30s  %.4f", term_names[i], importances[i])

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info("Metrics saved to %s", output_path)
    else:
        print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
