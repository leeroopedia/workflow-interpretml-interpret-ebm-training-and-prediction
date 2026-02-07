#!/usr/bin/env python3
"""
Train an Explainable Boosting Machine (EBM) on tabular data.

This script executes the full EBM training workflow:
1. Load data from CSV or a built-in dataset
2. Split into train/test sets
3. Configure and train an EBM model
4. Evaluate on the test set
5. Save the model and results

Usage:
    # Train on a CSV file
    python scripts/train.py --data-path data/my_dataset.csv --target target_col

    # Train on a built-in dataset
    python scripts/train.py --dataset breast_cancer

    # Train with custom config
    python scripts/train.py --dataset diabetes --config config/regression.yaml

    # Show all options
    python scripts/train.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_csv, load_dataset
from src.data.splitter import train_test_split_data
from src.evaluation.metrics import evaluate_model
from src.models.ebm_factory import create_ebm
from src.training.trainer import EBMTrainer
from src.utils.config import load_config, merge_configs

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

    # Data source (mutually exclusive)
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument(
        "--data-path",
        type=str,
        help="Path to a CSV file with features and target column.",
    )
    data_group.add_argument(
        "--dataset",
        type=str,
        choices=["iris", "breast_cancer", "diabetes", "wine", "california_housing"],
        help="Use a built-in sklearn dataset for quick experimentation.",
    )

    # Data options
    parser.add_argument(
        "--target",
        type=str,
        default="target",
        help="Name of the target column in the CSV (default: 'target').",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data for the test set (default: 0.2).",
    )

    # Model options
    parser.add_argument(
        "--task",
        type=str,
        choices=["classification", "regression"],
        default=None,
        help="Task type. Auto-detected if not specified.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml).",
    )

    # Key hyperparameters (override config)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--outer-bags", type=int, default=None)
    parser.add_argument("--max-leaves", type=int, default=None)
    parser.add_argument("--interactions", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=None)

    # Output options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for saving model and results (default: outputs/).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving the model to disk.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(config_path)
        logger.info("Using config: %s", config_path)
    else:
        config = {}
        logger.info("No config file found at %s, using defaults", config_path)

    # Load data
    if args.data_path:
        X, y = load_csv(args.data_path, target_column=args.target)
    else:
        X, y = load_dataset(args.dataset)

    # Split data
    test_size = args.test_size or config.get("data", {}).get("test_size", 0.2)
    random_state = args.random_state or config.get("data", {}).get("random_state", 42)

    X_train, X_test, y_train, y_test = train_test_split_data(
        X, y, test_size=test_size, random_state=random_state,
    )

    # Build CLI overrides
    overrides = {}
    if args.learning_rate is not None:
        overrides["learning_rate"] = args.learning_rate
    if args.max_rounds is not None:
        overrides["max_rounds"] = args.max_rounds
    if args.outer_bags is not None:
        overrides["outer_bags"] = args.outer_bags
    if args.max_leaves is not None:
        overrides["max_leaves"] = args.max_leaves
    if args.interactions is not None:
        overrides["interactions"] = args.interactions
    if args.random_state is not None:
        overrides["random_state"] = args.random_state

    # Create model
    model = create_ebm(task=args.task, config=config, y=y_train, **overrides)

    # Train
    trainer = EBMTrainer(model)
    trainer.fit(X_train, y_train)

    # Evaluate
    logger.info("=" * 60)
    logger.info("Evaluation Results")
    logger.info("=" * 60)
    train_metrics = evaluate_model(model, X_train, y_train, dataset_name="train")
    test_metrics = evaluate_model(model, X_test, y_test, dataset_name="test")

    # Feature importances
    importances = trainer.get_feature_importances()
    logger.info("\nTop 10 Feature Importances:")
    for _, row in importances.head(10).iterrows():
        logger.info("  %-30s  %.4f", row["term"], row["importance"])

    # Save outputs
    if not args.no_save:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model_path = output_dir / "models" / "ebm_model.joblib"
        trainer.save_model(model_path)

        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(
                {"train": train_metrics, "test": test_metrics},
                f,
                indent=2,
                default=str,
            )
        logger.info("Metrics saved to %s", metrics_path)

        importances_path = output_dir / "feature_importances.csv"
        importances.to_csv(importances_path, index=False)
        logger.info("Feature importances saved to %s", importances_path)

    logger.info("=" * 60)
    logger.info("Training workflow completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
