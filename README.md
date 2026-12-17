# Postpartum Depression Risk Prediction

EEE 436 | East West University | Group 11

A 15-feature stacking ensemble (XGBoost, Extra Trees, Random Forest; logistic regression meta-learner) for three project-defined postpartum depression risk categories. After deduplication: 1,470 records, 1,176 development and 294 retrospective holdout. Academic demonstration only, not clinical diagnosis.

## A. Run the website (no training needed)

Download or clone this repository and open Anaconda Prompt in its root. Use Python **3.14.6**, preferably in a dedicated environment. Install the exact dependencies once:

```cmd
python --version
python -m pip install -r requirements.txt
python launch_website_xai.py --check
python launch_website_xai.py
```

Alternatively, run `Launch_XAI_Website.bat` from the compatible activated Windows environment. Open http://127.0.0.1:8501, complete all 15 fields, and select Predict Risk to see class scores and the local explanation. Stop the server with Ctrl+C in its terminal. The trained model, schema and metadata are included; load only the trusted supplied joblib bundle.

## B. Reproduce the model and website

Stop any running website first. From the repository root with Python 3.14.6:

```cmd
python -m pip install notebook==7.5.7 ipykernel==6.31.0
python -m notebook
```

Open `PPD_Prediction.ipynb`, select the matching kernel, and Restart Kernel and Run All. Section 0 checks 16 exact package versions and automatically installs missing or mismatched packages into the active kernel environment. If installation occurs, restart the kernel and Run All again. Internet access and compatible package wheels are required. Alternatively, install all pins first with `python -m pip install -r requirements-training.txt`.

The notebook reads both CSVs in `Data/`, trains the approved stacking configuration, evaluates it, computes explainability, exports model and website files, and starts localhost. It overwrites generated artifacts; use a separate copy to preserve the supplied bundle. Full SHAP may take time. Set `AUTO_LAUNCH=False` to skip launching. Historical exhaustive model selection is documented rather than repeated; feature ranking can optionally be recomputed.

## Results

| Retrospective holdout metric | Score |
|---|---:|
| Accuracy | 72.79% |
| Macro F1 | 71.08% |
| Macro ROC-AUC | 84.36% |
| High-risk recall | 85.48% |

### Final Model Architecture

![Final Model Architecture](assets/project_overview/01_final_model_architecture.png)

### Development Dataset Analysis

![Development Dataset Analysis](assets/reproduction/01_development_eda.png)

### Feature–Performance Trade-off

![Feature–Performance Trade-off](assets/project_overview/02_feature_performance_tradeoff.png)

### Confusion Matrix

![Confusion Matrix](assets/reproduction/03_confusion_matrix.png)

### Multiclass ROC Curves

![Multiclass ROC Curves](assets/reproduction/04_roc_curves.png)

### Permutation Feature Importance

![Permutation Feature Importance](assets/reproduction/05_permutation_importance.png)

### Global SHAP Importance

![Global SHAP Importance](assets/reproduction/06_global_shap.png)

### Classwise SHAP Analysis

![Classwise SHAP Analysis](assets/reproduction/07_classwise_shap.png)

Received Support ranks first in both global importance methods. Importance is not causation.

See [aggregate results](results/reproduction/).

## Data and limitations

Both datasets are distributed under CC BY 4.0; see [dataset citations and license](Data/README.md). The model is an academic artifact; the holdout was previously accessed, external validation and fairness certification are not established, and scores are not clinically validated individual risk probabilities. The prior clean notebook and standalone website were tested on the authors' Windows environment; the new dependency-check cell passed its installed-version check. Fresh installation, full rerun after the setup addition, and cloud/Linux deployment are not verified. No public hosted clinical service is provided.
