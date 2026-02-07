#!/usr/bin/env python3
"""
Quick start example: Train an EBM on the breast cancer dataset.

This example demonstrates the complete workflow in ~20 lines of code:
1. Load data
2. Train an EBM classifier
3. Evaluate performance
4. Inspect feature importances
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset
from src.data.splitter import train_test_split_data
from src.evaluation.metrics import evaluate_model
from src.evaluation.predictor import EBMPredictor
from src.models.ebm_factory import create_ebm_classifier
from src.training.trainer import EBMTrainer


def main():
    # 1. Load data
    X, y = load_dataset("breast_cancer")
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=0.2)

    # 2. Create and train the model
    model = create_ebm_classifier(interactions=5, outer_bags=4)
    trainer = EBMTrainer(model)
    trainer.fit(X_train, y_train)

    # 3. Evaluate
    metrics = evaluate_model(model, X_test, y_test)
    print(f"\nTest Accuracy: {metrics['accuracy']:.4f}")
    print(f"Test AUC:      {metrics.get('roc_auc', 'N/A')}")

    # 4. Feature importances
    importances = trainer.get_feature_importances()
    print("\nTop 5 Most Important Features:")
    for _, row in importances.head(5).iterrows():
        print(f"  {row['term']:30s}  {row['importance']:.4f}")

    # 5. Make predictions on new data
    predictor = EBMPredictor(model)
    probabilities = predictor.predict_proba(X_test[:3])
    predictions = predictor.predict(X_test[:3])
    print(f"\nSample predictions: {predictions}")
    print(f"Sample probabilities:\n{probabilities}")


if __name__ == "__main__":
    main()
