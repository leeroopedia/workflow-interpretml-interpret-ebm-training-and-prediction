"""
Integration tests for the EBM training and prediction workflow.

Tests the full pipeline using small built-in datasets to verify that
all six workflow steps execute correctly.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes

from src.data.loader import load_dataset
from src.data.splitter import train_test_split_data
from src.evaluation.metrics import evaluate_model
from src.evaluation.predictor import EBMPredictor
from src.models.ebm_factory import create_ebm, create_ebm_classifier, create_ebm_regressor
from src.training.trainer import EBMTrainer
from src.utils.config import load_config, merge_configs


class TestDataLoader:
    """Test data loading utilities."""

    def test_load_builtin_dataset(self):
        X, y = load_dataset("breast_cancer")
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)
        assert X.shape[1] == 30

    def test_load_csv(self, tmp_path):
        # Create a small CSV file
        df = pd.DataFrame({
            "a": [1, 2, 3, 4, 5],
            "b": [5, 4, 3, 2, 1],
            "target": [0, 0, 1, 1, 1],
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        from src.data.loader import load_csv
        X, y = load_csv(csv_path, target_column="target")
        assert len(X) == 5
        assert "target" not in X.columns
        assert len(y) == 5


class TestSplitter:
    """Test train/test splitting."""

    def test_split_classification(self):
        X, y = load_dataset("breast_cancer")
        X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=0.2)
        assert len(X_train) + len(X_test) == len(X)
        assert len(X_test) == pytest.approx(len(X) * 0.2, abs=5)


class TestModelFactory:
    """Test EBM model creation."""

    def test_create_classifier(self):
        model = create_ebm_classifier()
        from interpret.glassbox import ExplainableBoostingClassifier
        assert isinstance(model, ExplainableBoostingClassifier)

    def test_create_regressor(self):
        model = create_ebm_regressor()
        from interpret.glassbox import ExplainableBoostingRegressor
        assert isinstance(model, ExplainableBoostingRegressor)

    def test_auto_detect_classification(self):
        y = np.array([0, 1, 0, 1, 0])
        model = create_ebm(y=y)
        from interpret.glassbox import ExplainableBoostingClassifier
        assert isinstance(model, ExplainableBoostingClassifier)

    def test_auto_detect_regression(self):
        y = np.random.randn(100)
        model = create_ebm(y=y)
        from interpret.glassbox import ExplainableBoostingRegressor
        assert isinstance(model, ExplainableBoostingRegressor)


class TestClassificationWorkflow:
    """End-to-end test for classification."""

    @pytest.fixture(scope="class")
    def trained_model(self):
        X, y = load_dataset("breast_cancer")
        X_train, X_test, y_train, y_test = train_test_split_data(
            X, y, test_size=0.2, random_state=42,
        )
        model = create_ebm_classifier(
            interactions=3,
            outer_bags=2,
            max_rounds=50,
            random_state=42,
        )
        trainer = EBMTrainer(model)
        trainer.fit(X_train, y_train)
        return trainer, model, X_train, X_test, y_train, y_test

    def test_model_is_fitted(self, trained_model):
        trainer, model, *_ = trained_model
        assert trainer.is_fitted

    def test_has_term_scores(self, trained_model):
        _, model, *_ = trained_model
        assert hasattr(model, "term_scores_")
        assert len(model.term_scores_) > 0

    def test_predictions(self, trained_model):
        _, model, _, X_test, _, y_test = trained_model
        predictor = EBMPredictor(model)
        preds = predictor.predict(X_test)
        assert len(preds) == len(X_test)

    def test_probabilities(self, trained_model):
        _, model, _, X_test, _, _ = trained_model
        predictor = EBMPredictor(model)
        proba = predictor.predict_proba(X_test)
        assert proba.shape == (len(X_test), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_evaluate(self, trained_model):
        _, model, _, X_test, _, y_test = trained_model
        metrics = evaluate_model(model, X_test, y_test)
        assert "accuracy" in metrics
        assert metrics["accuracy"] > 0.8

    def test_feature_importances(self, trained_model):
        trainer, *_ = trained_model
        importances = trainer.get_feature_importances()
        assert "term" in importances.columns
        assert "importance" in importances.columns
        assert len(importances) > 0

    def test_save_and_load(self, trained_model, tmp_path):
        trainer, model, _, X_test, _, _ = trained_model
        model_path = tmp_path / "test_model.joblib"
        trainer.save_model(model_path)
        assert model_path.exists()

        loaded = EBMTrainer.load_model(model_path)
        preds_original = model.predict(X_test)
        preds_loaded = loaded.predict(X_test)
        assert np.array_equal(preds_original, preds_loaded)


class TestRegressionWorkflow:
    """End-to-end test for regression."""

    @pytest.fixture(scope="class")
    def trained_model(self):
        X, y = load_dataset("diabetes")
        X_train, X_test, y_train, y_test = train_test_split_data(
            X, y, test_size=0.2, random_state=42,
        )
        model = create_ebm_regressor(
            interactions=3,
            outer_bags=2,
            max_rounds=50,
            random_state=42,
        )
        trainer = EBMTrainer(model)
        trainer.fit(X_train, y_train)
        return trainer, model, X_train, X_test, y_train, y_test

    def test_model_is_fitted(self, trained_model):
        trainer, *_ = trained_model
        assert trainer.is_fitted

    def test_predictions(self, trained_model):
        _, model, _, X_test, _, _ = trained_model
        preds = model.predict(X_test)
        assert len(preds) == len(X_test)
        assert preds.dtype == np.float64

    def test_evaluate(self, trained_model):
        _, model, _, X_test, _, y_test = trained_model
        metrics = evaluate_model(model, X_test, y_test)
        assert "r2" in metrics
        assert "rmse" in metrics
        assert "mae" in metrics


class TestConfig:
    """Test configuration loading."""

    def test_merge_configs(self):
        base = {"a": 1, "b": {"c": 2, "d": 3}}
        override = {"b": {"c": 99}, "e": 5}
        merged = merge_configs(base, override)
        assert merged["a"] == 1
        assert merged["b"]["c"] == 99
        assert merged["b"]["d"] == 3
        assert merged["e"] == 5
