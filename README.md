# Postpartum Depression Risk Prediction

A machine learning project for predicting postpartum depression
(PPD) risk using a reduced set of maternal, social and
pregnancy-related features.

The project combines ensemble learning, explainable AI and
an interactive Streamlit interface for academic research.

## Dataset

| Description | Value |
|---|---:|
| Original records | 1,566 |
| Cross-source duplicates removed | 96 |
| Final records | 1,470 |
| Development records | 1,176 |
| Holdout records | 294 |
| Candidate features | 39 |
| Selected features | 15 |

Risk categories are derived from EPDS scores using the
project's operational thresholds: Low (0–8), Medium (9–12)
and High (13–30).

## Methodology

Data preprocessing, duplicate verification, group-aware
splitting, feature selection, model comparison, ensemble
learning, retrospective holdout evaluation and explainable AI.

Model comparison used group-aware development cross-validation.

## Final Model

**15-feature Stacking Ensemble**

- Base models: XGBoost, Extra Trees and Random Forest
- Meta-learner: Logistic Regression
- Output: Low, Medium and High risk scores

![Model Architecture](assets/project_overview/01_final_model_architecture.png)

## Feature–Performance Trade-off

The selected model uses 15 instead of 39 features,
reducing input requirements by
**61.54%** while retaining
**97.48%** of the benchmark
development CV Macro F1.

Selection also considered high-risk classification errors.

![Feature Performance Trade-off](assets/project_overview/02_feature_performance_tradeoff.png)

## Model Performance

Retrospective holdout evaluation on 294 records:

| Metric | Result |
|---|---:|
| Accuracy | 72.79% |
| Balanced Accuracy | 70.86% |
| Macro F1 | 71.08% |
| Macro ROC-AUC | 84.36% |
| High-Risk Recall | 85.48% |

### Class-wise Performance

| Risk class | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Low | 73.08% | 63.33% | 67.86% | 86.78% |
| Medium | 64.56% | 63.75% | 64.15% | 79.18% |
| High | 77.37% | 85.48% | 81.23% | 87.11% |

### Confusion Matrix

![Confusion Matrix](assets/final_evaluation/01_confusion_matrix.png)

[ROC curves](assets/final_evaluation/05_multiclass_roc_curves.png)
· [Detailed metrics](results/final_evaluation/10_holdout_metric_summary.csv)
· [Confidence intervals](results/final_evaluation/32_group_bootstrap_confidence_intervals.csv)

## Explainable AI

Global SHAP and permutation importance identify influential
features. Received support is a leading contributor in both
analyses. These associations do not establish causation.

![Global SHAP Importance](assets/explainability/05_global_shap_importance.png)

[Permutation importance](assets/explainability/04_ensemble_permutation_importance.png)

## Interactive Website

The Streamlit interface accepts 15 inputs and displays:

- Predicted risk category
- Class probability scores
- Individual feature contributions

Local explanations use a synthetic reference background,
distinct from the research SHAP analysis.

## Installation

Verified local environment: Windows and Python 3.14.6.

Install dependencies:

    python -m pip install -r requirements.txt

With the complete, trusted and authorized model bundle:

    python launch_website_xai.py

The trained model, input schema and model metadata are
not included in this repository. Predictions cannot run
from this package alone.

## Limitations

The holdout was previously accessed during project development
and is not an independent external validation dataset.
Clinical validity, generalizability and fairness certification
have not been established.

This project is for academic research, not medical diagnosis
or clinical decision-making.

Raw datasets and trained model artifacts are excluded.
No redistribution license is granted by this README.

## Academic Information

- Course: EEE 436
- Group: 11
