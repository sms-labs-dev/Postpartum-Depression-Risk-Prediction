# Postpartum Depression Risk Prediction in Bangladesh

**East West University | EEE 436 — Introduction to Machine Learning | Group 11**

An explainable machine learning system for classifying postpartum depression risk into three project-defined categories: **Low, Medium and High Risk**. The project combines two Bangladeshi datasets, a reduced-input stacking ensemble and a local Streamlit website that explains individual model predictions.

The objective is to reduce questionnaire burden while retaining useful predictive performance. This is an academic research demonstration, not a clinical diagnostic tool.

## 1. Dataset and methodology

| Item | Value |
|---|---:|
| Original records from two datasets | 1,566 |
| Duplicate records removed | 96 |
| Records after harmonization and deduplication | 1,470 |
| Development records | 1,176 |
| Retrospective holdout records | 294 |
| Candidate input features | 39 |
| Selected input features | 15 |

Both original datasets and their dictionaries are included in [`Data/`](Data/). The project defines EPDS score bands of 0–8 (Low), 9–12 (Medium) and 13–30 (High). These are operational research labels, not clinical diagnoses.

The workflow includes data cleaning, harmonization, duplicate removal, group-aware splitting, development-only feature selection, out-of-fold stacking, retrospective evaluation and explainability. Profile groups prevent identical grouping keys from crossing the split; they are not verified participant identities.

### Development dataset analysis

![Development dataset analysis](assets/reproduction/01_development_eda.png)

## 2. Final model architecture

The selected model uses **XGBoost, Extra Trees and Random Forest** as base learners. Their nine out-of-fold class scores train a logistic regression meta-learner, which produces three class scores.

![Final model architecture](assets/project_overview/01_final_model_architecture.png)

### Feature–performance trade-off

The selected configuration reduces inputs from 39 to 15 (**61.54% fewer features**). Historical development cross-validation macro F1 decreased from 73.77% to 71.91% (1.86 percentage points), within the project's approved trade-off limits. The compact notebook reproduces the approved model; it does not repeat the entire historical model search.

![Feature–performance trade-off](assets/reproduction/02_historical_tradeoff.png)

## 3. Model performance

Results on the 294-record retrospective holdout:

| Metric | Score |
|---|---:|
| Accuracy | 72.79% |
| Balanced accuracy | 70.86% |
| Macro precision | 71.67% |
| Macro recall | 70.86% |
| Macro F1-score | 71.08% |
| Macro ROC-AUC | 84.36% |
| High-risk recall | 85.48% |

The model correctly classified 106 of 124 high-risk records. Eighteen high-risk records were missed, including nine classified as low risk. This is an important limitation for any risk-screening application.

### Confusion matrix

![Confusion matrix](assets/reproduction/03_confusion_matrix.png)

## 4. Explainable AI

Global permutation SHAP and permutation importance identify **Received Support**, **Need for Support** and **Relationship with the in-laws** as the three highest-ranked features in both analyses. These findings describe model reliance, not causal effects.

![Global SHAP importance](assets/reproduction/06_global_shap.png)

The website also provides a local explanation for each prediction using an approximate Shapley method with a synthetic reference background. The explanation shows how each input contributes to the predicted class score. It is distinct from the development-data SHAP analysis above.

See [saved research results](results/reproduction/) for the underlying aggregate tables.

---

## 5. Getting started (Windows)

Choose one of the two methods below after completing this common setup.

| Method | Choose this if you want to… |
|---|---|
| [Method 1 — Run the website](#6-method-1--run-the-website-without-training) | Test predictions immediately using the included trained model. No notebook or training needed. |
| [Method 2 — Train and run from the notebook](#7-method-2--train-the-model-and-run-the-website) | Reproduce the approved model, evaluation, explainability and website from the included datasets. |

### Step 1 — Download the project

1. At the top of this GitHub repository, click the green **Code** button.
2. Select **Download ZIP** and extract the downloaded ZIP using **Extract All**.
3. Open the extracted project folder. You should see `PPD_Prediction.ipynb`, `Data/`, `models/`, `requirements.txt` and `launch_website_xai.py` together. If there is an extra outer folder, open the inner folder containing these files.

### Step 2 — Prepare Python

The tested environment uses **Python 3.14.6**. If you already have that exact version in Anaconda, you can use its activated environment. Otherwise, obtain the matching Windows Python release from [python.org/downloads](https://www.python.org/downloads/) and make Python available in your terminal. Other Python versions are not supported by the current bundle's runtime checks.

### Step 3 — Open a terminal in the project folder

In Windows File Explorer, open the folder containing `PPD_Prediction.ipynb`. Click the address bar, type `cmd` and press Enter. Alternatively, open Anaconda Prompt and use `cd /d "<your extracted project folder>"` with your actual folder path.

Check the Python version:

```cmd
python --version
```

It must report `Python 3.14.6`. If it does not, select the correct Python installation or activate the matching Anaconda environment before continuing.

### Step 4 — Create an isolated environment (recommended)

From the same terminal, with the correct Python version active:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python --version
```

This keeps project packages separate from other Python projects. If you already have a dedicated compatible Anaconda environment, you may use it instead of creating `.venv`. Keep this environment active while following either method. No administrator access should be needed for a writable project folder. Internet access is required to download missing packages.

## 6. Method 1 — Run the website without training

The trained model, input schema and model metadata are already included in `models/`. Do not run the notebook for this method.

**Step 1 — Install website dependencies** (first time only):

```cmd
python -m pip install -r requirements.txt
```

**Step 2 — Check the model bundle and launch:**

```cmd
python launch_website_xai.py --check
python launch_website_xai.py
```

On Windows, you can also run `Launch_XAI_Website.bat` from the compatible activated environment after installing dependencies. If `.venv` exists in the project folder, the batch launcher can use it directly.

**Step 3 — Test a prediction.** The browser should open automatically. If not, visit [http://127.0.0.1:8501](http://127.0.0.1:8501). Complete all 15 input fields and select **Predict Risk** to view the predicted category, class scores and local XAI explanation. Use fictional inputs for demonstration.

**Step 4 — Stop the website.** Return to the terminal and press `Ctrl+C`. To use the website again, activate the same environment and repeat Step 2. There is no need to reinstall packages each time.

## 7. Method 2 — Train the model and run the website

Use this method to reproduce the approved training workflow from the original datasets. **Use a separate extracted copy if you want to preserve the supplied model and generated results**, because the notebook regenerates and may overwrite them. Stop any running website before training.

**Step 1 — Install Jupyter in the active Python 3.14.6 environment:**

```cmd
python -m pip install notebook==7.5.7 ipykernel==6.31.0
python -m ipykernel install --user --name ppd-3146 --display-name "Python 3.14.6 (PPD)"
```

**Step 2 — Start Jupyter from the project folder:**

```cmd
python -m notebook
```

Open `PPD_Prediction.ipynb` in the browser. Select **Python 3.14.6 (PPD)** as the notebook kernel (Kernel → Change Kernel).

**Step 3 — Run the complete notebook.** Select **Kernel → Restart Kernel and Run All Cells** (menu wording may vary).

Section 0 checks the Python version and all 16 pinned packages before importing the ML libraries. It automatically installs missing or incompatible packages into the active kernel environment. If installation changes any packages, Section 0 deliberately stops execution and asks you to restart the kernel. Select **Restart Kernel and Run All Cells** again. When everything is compatible, training continues without further setup.

Alternatively, install all training dependencies in advance using `python -m pip install -r requirements-training.txt` in the active environment.

**Step 4 — Wait for completion.** The notebook automatically:

- Reads both original CSVs from `Data/` and performs preprocessing and group-aware splitting.
- Trains the approved 15-feature stacking model and evaluates the holdout.
- Generates research tables, figures and explainability results (full SHAP can take time).
- Exports the trained model, schema, metadata, website code and launcher.
- Verifies prediction parity and starts the local website in its final code cell.

No separate dataset download, saved model or previous notebook state is required for training. The original feature orders and model configuration are embedded for reproducibility; `RECOMPUTE_FEATURE_RANKING=True` optionally reruns feature ranking. The full historical model-selection search is not repeated.

**Step 5 — Use the website.** Open [http://127.0.0.1:8501](http://127.0.0.1:8501) if it does not open automatically. To stop the server created by the notebook, execute `website_process.terminate()` in a new code cell in the same running kernel. To skip automatic launch in a future run, set `AUTO_LAUNCH = False` in Section 1 before executing it. After training, you can also use Method 1 with the newly generated bundle.

## 8. Troubleshooting

| Problem | What to do |
|---|---|
| `python` or `jupyter` is not recognized | Use the correct activated Python/Anaconda environment and the `python -m notebook` command. |
| Python version mismatch | Select Python 3.14.6 and the matching Jupyter kernel. |
| Section 0 installed packages and stopped | Restart the kernel and Run All again. This is intentional. |
| Dependency installation fails | Check internet access, environment write permissions and availability of compatible package wheels. Do not silently change the pinned versions. |
| Dataset file not found | Start Jupyter from the extracted project root and keep both CSVs inside `Data/`. |
| Port 8501 is occupied | Stop the previous website instance before launching another. |
| Model checksum or preflight error | Use a fresh extracted copy of the trusted bundle, or regenerate the complete bundle with Method 2. Do not bypass the checks. |

## 9. Project files

| File or folder | Purpose |
|---|---|
| `PPD_Prediction.ipynb` | Complete approved-model training and website generation workflow |
| `Data/` | Original datasets, dictionaries and attribution |
| `models/` | Trained model, input schema and metadata |
| `app_xai.py` | Streamlit website |
| `ppd_inference.py` / `ppd_explainability_v2.py` | Prediction and local explanation engines |
| `launch_website_xai.py` / `Launch_XAI_Website.bat` | Local website launchers |
| `requirements.txt` / `requirements-training.txt` | Pinned website and training dependencies |
| `assets/` / `results/` | Research figures and aggregate results |

## 10. Limitations and verification status

- This is an academic demonstration, not a diagnostic, treatment or clinical screening service. Class scores are not validated individual clinical risk probabilities.
- The holdout was previously accessed in the original study. External/prospective validation and fairness certification are not established.
- SHAP and permutation importance are descriptive; masking may create unrealistic feature combinations.
- The prior clean notebook and standalone website were tested on the authors' Windows environment. The added Section 0 passed its installed-version check. A fresh installation, a full rerun after adding Section 0, and cloud/Linux deployment have not yet been verified.
- Load only the trusted supplied or self-generated joblib bundle; deserializing untrusted models can execute code. No public hosted clinical service is provided.

## 11. Research team and dataset references

**East West University — EEE 436, Group 11**  
Course instructor: Dr. Fakir Mashuque Alamgir

Maruf Mahmud Khan · Saidul Islam · Saydul Islam Sanjid

The original dataset attribution file documents both datasets under CC BY 4.0. See [dataset citations and license](Data/README.md) for full authorship and source DOIs. Respect participant privacy; do not attempt re-identification. The dataset license does not automatically license all project code or model artifacts.
