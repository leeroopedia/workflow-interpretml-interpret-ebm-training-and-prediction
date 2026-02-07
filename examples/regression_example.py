#!/usr/bin/env python3
"""
Regression example: Train an EBM on the diabetes dataset.

Demonstrates EBM regression with custom hyperparameters and
model inspection.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset
from src.data.splitter import train_test_split_data
from src.evaluation.metrics import evaluate_model
from src.models.ebm_factory import create_ebm_regressor
from src.training.trainer import EBMTrainer


def main():
    # Load the diabetes dataset (regression target: disease progression)
    X, y = load_dataset("diabetes")
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=0.2)

    # Create a regressor with tuned parameters
    model = create_ebm_regressor(
        interactions=5,
        outer_bags=4,
        learning_rate=0.04,
        max_rounds=5000,
        smoothing_rounds=200,
    )

    # Train
    trainer = EBMTrainer(model)
    trainer.fit(X_train, y_train)

    # Evaluate
    train_metrics = evaluate_model(model, X_train, y_train, dataset_name="train")
    test_metrics = evaluate_model(model, X_test, y_test, dataset_name="test")

    print(f"\nTrain R²: {train_metrics['r2']:.4f}  |  Test R²: {test_metrics['r2']:.4f}")
    print(f"Train RMSE: {train_metrics['rmse']:.2f}  |  Test RMSE: {test_metrics['rmse']:.2f}")

    # Show feature importances
    importances = trainer.get_feature_importances()
    print("\nAll Feature Importances:")
    for _, row in importances.iterrows():
        bar = "█" * int(row["importance"] / importances["importance"].max() * 30)
        print(f"  {row['term']:20s}  {row['importance']:8.4f}  {bar}")


if __name__ == "__main__":
    main()
