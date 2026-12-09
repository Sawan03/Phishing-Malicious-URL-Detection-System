# PhishGuard AI

PhishGuard AI is a phased machine-learning project for exploring phishing and
malicious URL detection. **Phase 1 covers data collection and exploratory data
analysis only.** It does not train a model or implement the planned FastAPI,
React.js, or PostgreSQL components.

## Phase 1 setup

Use Python 3.11 and install the Phase 1 dependencies:

```powershell
python -m pip install -r ml/requirements.txt
```

The loader downloads UCI dataset 967 through `ucimlrepo` if no local CSV path is
provided. To use a manual download instead, place the CSV in `data/raw/` as
`PhiUSIIL_Phishing_URL_Dataset.csv`; the notebooks will use that local copy
when it exists. Raw CSV files are ignored by Git and are never edited by the
loader.

## Run the notebooks

From the project root:

```powershell
python -m notebook ml/notebooks/01_data_collection.ipynb
```

Run the notebooks in order:

1. `ml/notebooks/01_data_collection.ipynb` — fetch/load the dataset, inspect
   features and target separately, and save a write-once raw CSV copy.
2. `ml/notebooks/02_data_understanding.ipynb` — inspect dimensions, schema,
   missing values, duplicates, descriptive statistics, and class distribution.
3. `ml/notebooks/03_exploratory_data_analysis.ipynb` — generate figures and the
   Markdown report.

Notebook imports resolve from the `ml/` project directory. When launching
Jupyter from another directory, open the notebook and use its working directory
as `ml/`.

## Phase 1 outputs

- Reusable modules: `ml/src/`
- EDA figures: `ml/reports/figures/`
- EDA report: `ml/reports/phase_1_eda_report.md`
- Optional local raw CSV: `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`

The source dataset documents `label=1` as legitimate and `label=0` as phishing.
The loader preserves the numeric target and adds readable labels only as a
separate analysis column. See [the data dictionary](docs/data_dictionary.md)
and [project architecture](docs/project_architecture.md) for feature and
prediction-time cautions.

## Phase 2: train and try the URL-only model

Phase 2 trains a baseline classifier from URL-string features and provides a
local Streamlit interface for held-out metrics and URL-text predictions. It
does not visit, resolve, or fetch submitted URLs. Predictions are estimates,
not a guarantee that a URL is safe or malicious.

From the project root in PowerShell:

```powershell
Set-Location D:\ML_Project
.\.venv\Scripts\python.exe -m pip install -r ml\requirements.txt
Set-Location D:\ML_Project\ml
& ..\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501
```

The training command creates `ml/artifacts/url_model.json`; the app
automatically trains a new model if the dataset has changed or no current
artifact exists. Open `http://127.0.0.1:8501` in your browser after the server
starts. The command uses the project's virtual environment directly and does
not require PowerShell script activation.
Model artifacts are local and ignored by Git. The app displays metrics from a
grouped held-out test split and lets you enter a URL to see the model's
estimated class and probabilities.

If Windows Application Control blocks Streamlit or Python execution, ask your
administrator to approve the tool; do not bypass the policy.

