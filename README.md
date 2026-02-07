# EBM Training and Prediction

> Train interpretable Explainable Boosting Machines on tabular data and generate predictions with exact per-feature contribution scores using InterpretML.

## Overview

### What is this?

This workflow trains an [Explainable Boosting Machine](https://interpret.ml/) (EBM) — a modern glass-box machine learning model — on tabular data. EBMs deliver accuracy competitive with gradient boosting (XGBoost, LightGBM) while producing exact, auditable explanations for every prediction. Each prediction decomposes into a sum of per-feature contributions, making it straightforward to understand *why* the model made a particular decision.

### Why use this?

Traditional ML models force a trade-off between accuracy and interpretability. EBMs eliminate this trade-off by learning individual feature "shape functions" that show exactly how each feature influences predictions. This means:

- **No post-hoc approximation** — explanations are exact, not SHAP/LIME estimates
- **Regulatory compliance** — models can be audited term-by-term by domain experts
- **Feature debugging** — visualize learned relationships to catch data leakage or spurious correlations
- **Editable models** — domain experts can manually adjust shape functions if needed

### When to use this?

Use this workflow when you have structured/tabular data and need a model that is both accurate and interpretable. It is especially suited for:

**Example use cases:**
- Healthcare risk scoring where regulators require model transparency
- Credit scoring and lending decisions subject to fair lending laws
- Insurance pricing where actuaries need to review and approve model logic
- Scientific research where understanding feature effects is the primary goal
- Any domain where you need to explain individual predictions to stakeholders

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-interpretml-interpret-ebm-training-and-prediction.git
cd workflow-interpretml-interpret-ebm-training-and-prediction
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train on a built-in dataset (breast cancer classification)
python scripts/train.py --dataset breast_cancer

# Train on a built-in regression dataset
python scripts/train.py --dataset diabetes --config config/regression.yaml

# Train on your own CSV data
python scripts/train.py --data-path data/my_dataset.csv --target my_target_column

# Generate predictions from a saved model
python scripts/predict.py --model outputs/models/ebm_model.joblib \
                          --data-path data/new_samples.csv
```

---

## Project Structure

```
workflow-interpretml-interpret-ebm-training-and-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default hyperparameters (classification)
│   └── regression.yaml           # Regression-optimized settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # CSV and built-in dataset loading
│   │   └── splitter.py           # Train/test splitting with stratification
│   ├── models/
│   │   ├── __init__.py
│   │   └── ebm_factory.py        # EBM model creation and configuration
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Training orchestration and model I/O
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── predictor.py          # Prediction and per-term explanations
│   │   └── metrics.py            # Classification and regression metrics
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading and merging
│       └── visualization.py      # InterpretML explanation rendering
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── predict.py                # Batch prediction script
│   ├── evaluate.py               # Model evaluation script
│   └── explain.py                # Global/local explanation viewer
├── examples/
│   ├── quick_start.py            # Minimal classification example
│   └── regression_example.py     # Regression with custom hyperparameters
└── tests/
    ├── __init__.py
    └── test_workflow.py           # Integration tests
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: data handling, model construction, training orchestration, and evaluation/prediction. Configuration is separated from code so hyperparameters can be tuned without editing Python files. Entry-point scripts in `scripts/` provide CLI access to each stage of the workflow.

---

## Configuration

Configuration is managed through YAML files in `config/`. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default (Classifier) | Default (Regressor) |
|-----------|-------------|---------------------|---------------------|
| `learning_rate` | Boosting step size | `0.015` | `0.04` |
| `max_rounds` | Maximum boosting iterations | `50000` | `50000` |
| `outer_bags` | Number of bootstrap bags for variance estimation | `14` | `14` |
| `interactions` | Number of pairwise interaction terms to include | `10` | `10` |
| `max_leaves` | Maximum leaves per tree (2 = stumps) | `2` | `2` |
| `max_bins` | Maximum bins for main effects | `1024` | `1024` |
| `early_stopping_rounds` | Patience for early stopping | `100` | `100` |
| `smoothing_rounds` | Initial regularization rounds | `75` | `500` |
| `min_samples_leaf` | Minimum samples per tree leaf | `4` | `4` |
| `validation_size` | Fraction held out for early stopping | `0.15` | `0.15` |

---

## Detailed Usage

### Step-by-Step Guide

The EBM training workflow consists of six internal steps, all executed within a single `fit()` call:

1. **Data Preparation and Validation** — Cleans input arrays, auto-detects feature types (continuous, categorical), handles missing values natively
2. **Feature Binning and Discretization** — Converts continuous features into quantile-based bins; maps categorical values to indices
3. **Interaction Detection** — Automatically identifies significant pairwise feature interactions using FAST algorithm
4. **Bagged Gradient Boosting** — Trains an ensemble of boosted models across outer bags, cycling through one feature at a time (round-robin)
5. **Model Aggregation and Postprocessing** — Averages term scores across bags; computes standard deviations for confidence intervals
6. **Prediction** — Looks up bin scores for new data, sums contributions, applies inverse link function

### Training with CLI

```bash
# Full control over hyperparameters
python scripts/train.py --dataset breast_cancer \
    --learning-rate 0.01 \
    --max-rounds 10000 \
    --outer-bags 8 \
    --interactions 15 \
    --max-leaves 3 \
    --output-dir my_experiment/

# Use a custom config file
python scripts/train.py --data-path data/my_data.csv \
    --target outcome \
    --config config/regression.yaml
```

### Predictions

```bash
# Basic predictions
python scripts/predict.py --model outputs/models/ebm_model.joblib \
                          --data-path data/new_data.csv

# With probabilities and per-term contributions
python scripts/predict.py --model outputs/models/ebm_model.joblib \
                          --data-path data/new_data.csv \
                          --include-probabilities \
                          --include-contributions \
                          --output results.csv
```

### Explanations

```bash
# Global explanation (feature shape functions)
python scripts/explain.py --model outputs/models/ebm_model.joblib global

# Save as HTML
python scripts/explain.py --model outputs/models/ebm_model.joblib global \
                          --save-html outputs/plots/

# Local explanation (per-sample contributions)
python scripts/explain.py --model outputs/models/ebm_model.joblib local \
                          --data-path data/samples.csv
```

### Programmatic Usage

```python
from src.data.loader import load_dataset
from src.data.splitter import train_test_split_data
from src.models.ebm_factory import create_ebm_classifier
from src.training.trainer import EBMTrainer
from src.evaluation.predictor import EBMPredictor

# Load and split data
X, y = load_dataset("breast_cancer")
X_train, X_test, y_train, y_test = train_test_split_data(X, y)

# Train
model = create_ebm_classifier(interactions=10)
trainer = EBMTrainer(model)
trainer.fit(X_train, y_train)

# Predict
predictor = EBMPredictor(model)
predictions = predictor.predict(X_test)
probabilities = predictor.predict_proba(X_test)

# Explain
global_explanation = predictor.explain_global()
local_explanation = predictor.explain_local(X_test[:5])
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures.

---

## Workflow Steps Reference

| Step | What Happens | Key InterpretML API |
|------|-------------|---------------------|
| 1. Data Preparation | Clean arrays, detect feature types, handle missing values | `clean_dimensions`, `preclean_X` |
| 2. Feature Binning | Quantile-based discretization of continuous features | `construct_bins`, `EBMPreprocessor.fit` |
| 3. Interaction Detection | FAST algorithm ranks candidate feature pairs | `rank_interactions`, `measure_interactions` |
| 4. Bagged Boosting | Round-robin gradient boosting across outer bags | `boost` |
| 5. Model Aggregation | Average term scores, compute standard deviations | `process_terms`, `order_terms` |
| 6. Prediction | Bin lookup + sum + inverse link function | `ebm_predict_scores`, `inv_link` |

---

## References

- [InterpretML GitHub Repository](https://github.com/interpretml/interpret)
- [InterpretML Documentation](https://interpret.ml/docs)
- [InterpretML: A Unified Framework for Machine Learning Interpretability](https://arxiv.org/pdf/1909.09223.pdf)
- [Accurate Intelligible Models with Pairwise Interactions (GA2M Paper)](https://www.cs.cornell.edu/~yinlou/papers/lou-kdd13.pdf)

---

## License

MIT
