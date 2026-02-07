#!/usr/bin/env python3
"""
Generate and display EBM model explanations.

Produces global (feature shape functions) and local (per-sample
contribution breakdowns) explanations from a trained EBM model.

Usage:
    # Interactive global explanation (opens in browser)
    python scripts/explain.py --model outputs/models/ebm_model.joblib global

    # Save global explanation as HTML
    python scripts/explain.py --model outputs/models/ebm_model.joblib global \\
                              --save-html outputs/plots/

    # Local explanation for specific samples
    python scripts/explain.py --model outputs/models/ebm_model.joblib local \\
                              --data-path data/samples.csv

    python scripts/explain.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

    subparsers = parser.add_subparsers(dest="command", help="Explanation type")

    # Global explanation
    global_parser = subparsers.add_parser("global", help="Global feature explanations")
    global_parser.add_argument(
        "--save-html",
        type=str,
        default=None,
        help="Directory to save HTML explanation file.",
    )

    # Local explanation
    local_parser = subparsers.add_parser("local", help="Local per-sample explanations")
    local_parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="CSV file with samples to explain.",
    )
    local_parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column name (optional, for display).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.command:
        print("Please specify 'global' or 'local'. Use --help for details.")
        sys.exit(1)

    model = EBMTrainer.load_model(args.model)

    if args.command == "global":
        if args.save_html:
            from src.utils.visualization import save_global_explanation_html
            path = save_global_explanation_html(model, args.save_html)
            logger.info("Saved to %s", path)
        else:
            from src.utils.visualization import show_global_explanation
            show_global_explanation(model)

    elif args.command == "local":
        import pandas as pd
        from src.utils.visualization import show_local_explanation

        X = pd.read_csv(args.data_path)
        y = None
        if args.target and args.target in X.columns:
            y = X[args.target]
            X = X.drop(columns=[args.target])

        show_local_explanation(model, X, y)


if __name__ == "__main__":
    main()
