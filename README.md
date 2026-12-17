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

Choose one of the following methods.

| Method | Purpose |
|---|---|
| [Method 1 — Run the website](#6-method-1--run-the-website-without-training) | Use the supplied trained model without training or Jupyter Notebook. |
| [Method 2 — Train and run from the notebook](#7-method-2--train-the-model-and-run-the-website) | Train the approved model from the original datasets and generate the website. |

### Download the project

1. Click the green **Code** button at the top of this repository.
2. Select **Download ZIP**.
3. Right-click the downloaded ZIP file and select **Extract All**.
4. Open the extracted project folder.

### Downloaded project structure

![Downloaded project structure](assets/setup/File_contain.png)

The complete downloaded project supports both methods.
You do not need to delete any files.

The smaller folder structures shown below illustrate the
minimum project files intended for each method.

### Python requirement

This project requires **Python 3.14.6**.

If you already have this exact version in Anaconda,
you may use its compatible activated environment.

Otherwise, obtain the matching Windows Python release from
[python.org/downloads](https://www.python.org/downloads/).

Make sure Python is available in your terminal.

Internet access is required when installing missing packages.

### Recommended: isolated Python environment

After opening your chosen project folder in a terminal
and confirming the correct Python version, you may create
a dedicated environment:

~~~cmd
python -m venv .venv
.venv\Scripts\activate.bat
python --version
~~~

Alternatively, use an existing dedicated Anaconda
environment with Python 3.14.6.

Keep the compatible environment active while following
either method.

## 6. Method 1 — Run the website without training

Use this method to test predictions using the supplied
trained model.

No dataset, model training or Jupyter Notebook is required.

### Required files and folder structure

You may use the complete downloaded project directly.

Alternatively, create a folder named `PPD_Website` and
copy the following nine files into it, preserving
the folder structure.

![Method 1 required files](assets/setup/Method_1.png)

### Running the website for the first time

**Step 1:** Open the `PPD_Website` folder or the complete
extracted project folder.

**Step 2:** Type `cmd` in the File Explorer address bar
and press Enter.

Alternatively, open Anaconda Prompt, activate the compatible
environment and navigate to the project folder.

**Step 3:** Check the Python version.

~~~cmd
python --version
~~~

This project requires **Python 3.14.6**.

Activate the compatible environment before continuing.
You may use the isolated environment described in Section 5.

**Step 4:** Install the required packages.

~~~cmd
python -m pip install -r requirements.txt
~~~

**Step 5:** Run the website.

~~~cmd
python launch_website_xai.py
~~~

Alternatively, run `Launch_XAI_Website.bat` from the
compatible Python environment.

The website should open automatically in your browser.

If it does not open automatically, visit:

[http://127.0.0.1:8501](http://127.0.0.1:8501)

Complete all 15 input fields and click **Predict Risk**
to view the predicted category, class scores and
local explainability graph.

Use fictional inputs for demonstration.

### Running the website again

Once the Python environment and required packages have
been set up successfully, there is no need to install
them again.

Simply double-click `Launch_XAI_Website.bat` if it can
locate the compatible Python environment.

Otherwise, activate the same environment and run:

~~~cmd
python launch_website_xai.py
~~~

### Stopping the website

Return to the terminal running the website and press
`Ctrl+C`.

## 7. Method 2 — Train the model and run the website

Use this method to train the approved machine learning
model from the original datasets and automatically
generate the website.

### Required files and folder structure

You may use the complete downloaded project.

Alternatively, create a folder named `PPD_Training` and
arrange the notebook and two original CSV files as
shown below.

![Method 2 required files](assets/setup/Method_2.png)

The two CSV files must remain inside the `Data` folder.

Retain the dataset attribution and license documentation
when copying or redistributing the datasets.

No pre-trained model or existing website files are
required for the intended notebook training workflow.

**Important:** Use a separate extracted copy if you want
to preserve the supplied model and generated results.
Notebook execution may overwrite generated files.

Stop any running website before training.

### Running the notebook for the first time

**Step 1:** Open the `PPD_Training` folder or your separate
extracted project folder.

**Step 2:** Type `cmd` in the File Explorer address bar
and press Enter.

Alternatively, open Anaconda Prompt, activate the compatible
environment and navigate to the project folder.

**Step 3:** Check the Python version.

~~~cmd
python --version
~~~

This project requires **Python 3.14.6**.

Activate the compatible environment before continuing.
You may use the isolated environment described in Section 5.

**Step 4:** Install Jupyter Notebook and IPython Kernel.

~~~cmd
python -m pip install notebook==7.5.7 ipykernel==6.31.0
~~~

Register the Python environment as a Jupyter kernel.

~~~cmd
python -m ipykernel install --user --name ppd-3146 --display-name "Python 3.14.6 (PPD)"
~~~

**Step 5:** Launch Jupyter Notebook.

~~~cmd
python -m notebook
~~~

Jupyter Notebook should open in your browser.

**Step 6:** Open `PPD_Prediction.ipynb` and select
**Python 3.14.6 (PPD)** as the notebook kernel.

**Step 7:** Run the entire notebook.

Select:

**Kernel → Restart Kernel and Run All Cells**

Menu wording may vary depending on the Jupyter version.

Section 0 automatically checks all 16 pinned packages
and installs missing or incompatible packages into
the active kernel environment.

If Section 0 installs or updates any packages, restart
the kernel and run all cells again.

When the environment is compatible, execution continues
without further package setup.

**Step 8:** Wait for the notebook to complete.

The notebook automatically performs:

- Dataset loading and preprocessing.
- Group-aware data splitting.
- Approved 15-feature stacking model training.
- Model performance evaluation.
- Research graph and result generation.
- Explainable AI analysis.
- Trained model and website file generation.
- Prediction verification and local website launch.

Full training and SHAP analysis may take some time.

The approved feature order and model configuration are
embedded for reproducibility. The full historical
model-selection search is not repeated.

Setting `RECOMPUTE_FEATURE_RANKING = True` optionally
repeats feature ranking.

**Step 9:** Once execution is complete, the website
should open automatically in your browser.

If it does not open automatically, visit:

[http://127.0.0.1:8501](http://127.0.0.1:8501)

### Stopping the website

Run the following command in a new notebook code cell
while the same kernel is running:

~~~python
website_process.terminate()
~~~

To disable automatic website launch in a future run,
set `AUTO_LAUNCH = False` in Section 1 before executing it.

### Running the generated website again

After successful training and website generation,
there is no need to train the model again.

Use the generated `Launch_XAI_Website.bat` file if it
can locate the compatible Python environment.

Alternatively, activate the compatible environment and run:

~~~cmd
python launch_website_xai.py
~~~

### Method 1 vs Method 2

| Feature | Method 1 | Method 2 |
|---|---|---|
| Original datasets required | No | Yes |
| Jupyter Notebook required | No | Yes |
| Model training required | No | Yes |
| Pre-trained model required | Yes | No |
| Research results regenerated | No | Yes |
| Local website available | Yes | Yes |
| Explainable AI available | Yes | Yes |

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
