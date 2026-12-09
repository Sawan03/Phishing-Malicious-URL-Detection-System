# PhishGuard AI

**PhishGuard AI** is an offline, URL-only machine-learning system and interactive Streamlit web application for detecting phishing and malicious URLs. Built on the [UCI PhiUSIIL Phishing URL Dataset (ID 967)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (`235,795` records), it combines exploratory data analysis (EDA), lexical/structural URL feature extraction, a custom NumPy logistic-regression classifier, and a local UI—without ever visiting, resolving, or fetching submitted URLs.

---

## Key Features

- **Strict Offline Analysis:** Parses URL text locally (`urllib.parse.urlsplit` and `ipaddress`). No DNS lookup, HTTP request, redirect follow, or page execution ever occurs.
- **22 URL-Only Features (`ml/src/url_features.py`):** Extracts length, host/subdomain structure, HTTPS/IP/punycode indicators, character counts and ratios, symbol counts, query parameter counts, and fragment presence.
- **Leakage-Free Grouped Split (`ml/src/modeling.py`):** Splits `80%` train / `20%` held-out test grouped by normalized URL (`url.strip().casefold()`) so repeated URLs never appear in both sets.
- **Automatic Artifact Caching:** Saves trained weights, scaling parameters, held-out metrics, and dataset file signature to `ml/artifacts/url_model.json`, automatically retraining if the dataset changes.
- **Interactive Streamlit UI (`ml/app.py`):** Displays held-out evaluation KPIs, confusion matrix, ROC-AUC, and real-time URL phishing probability estimates.
- **Full EDA Pipeline:** Includes Jupyter notebooks (`01`–`03`), visualization scripts, and a generated Markdown report (`ml/reports/phase_1_eda_report.md`).

---

## Held-Out Model Performance

Evaluated on `47,158` held-out test URLs (`188,637` training rows; threshold `0.5`):

| Metric | Score |
| --- | --- |
| **Accuracy** | `94.3%` |
| **Phishing Precision** | `98.0%` |
| **Phishing Recall** | `88.5%` |
| **Phishing F1** | `93.0%` |
| **ROC-AUC** | `0.989` |

**Confusion Matrix (Held-Out Test Set):**

| Actual \ Predicted | Phishing | Legitimate |
| --- | --- | --- |
| **Phishing** | `17,844` | `2,315` |
| **Legitimate** | `360` | `26,639` |

---

## Quick Start

### 1. Install Dependencies (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ml\requirements.txt
```

### 2. Provide the Dataset

Raw CSV files are excluded from Git (`.gitignore`). Place `PhiUSIIL_Phishing_URL_Dataset.csv` in `data/raw/` before training or launching the app, or fetch it from UCI dataset `967` using `ml/notebooks/01_data_collection.ipynb` (which uses `ucimlrepo`).

> Source target mapping: `label=1` = Legitimate (`134,850` rows, `57.19%`), `label=0` = Phishing (`100,945` rows, `42.81%`).

### 3. Train & Evaluate the Model (Optional)

```powershell
Set-Location ml
& ..\.venv\Scripts\python.exe -m src.modeling
```

This writes `ml/artifacts/url_model.json` and prints dataset counts and held-out metrics. (`app.py` also trains automatically on startup if no up-to-date artifact exists.)

### 4. Launch the Streamlit UI

```powershell
Set-Location ml
& ..\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501
```

Open `http://127.0.0.1:8501` in your browser. If a URL is entered without a scheme (e.g., `example.com/login`), the parser assumes `https://`; enter `http://` explicitly when needed.

### 5. Run Unit Tests

```powershell
Set-Location ml
& ..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Exploratory Data Analysis (Notebooks)

Run the notebooks in order from the `ml/` working directory:

1. `ml/notebooks/01_data_collection.ipynb` — fetch/load the UCI PhiUSIIL dataset and save a write-once raw CSV snapshot.
2. `ml/notebooks/02_data_understanding.ipynb` — inspect dimensions, schema, missing values, duplicates, and class balance.
3. `ml/notebooks/03_exploratory_data_analysis.ipynb` — generate EDA figures in `ml/reports/figures/` and `ml/reports/phase_1_eda_report.md`.

---

## Project Structure

```text
Phishing-Malicious-URL-Detection-System/
├── data/
│   ├── raw/                     # Place PhiUSIIL_Phishing_URL_Dataset.csv here (gitignored)
│   └── processed/
├── docs/
│   ├── data_dictionary.md       # Feature availability & leakage safeguards
│   └── project_architecture.md  # Data flow & design boundaries
└── ml/
    ├── app.py                   # Streamlit web interface
    ├── requirements.txt
    ├── artifacts/               # Saved url_model.json (gitignored)
    ├── notebooks/               # EDA notebooks (01–03)
    ├── reports/                 # EDA report & generated figures
    ├── src/
    │   ├── data_loader.py       # UCI / local CSV loader
    │   ├── preprocessing.py     # Non-destructive inspection helpers
    │   ├── visualization.py     # EDA chart generation
    │   ├── eda_report.py        # Markdown EDA report builder
    │   ├── url_features.py      # 22 offline URL-string features
    │   └── modeling.py          # Grouped split, NumPy logistic regression & inference
    └── tests/                   # Unit tests for feature extraction & modeling
```

---

## Documentation & Limitations

- See [docs/data_dictionary.md](docs/data_dictionary.md) and [docs/project_architecture.md](docs/project_architecture.md) for feature provenance and leakage boundaries.
- **Baseline limitations:** Model predictions are probability estimates derived solely from URL text patterns in the PhiUSIIL dataset (for example, HTTPS prevalence is `100.0%` among legitimate URLs vs. `49.22%` among phishing URLs in the dataset) and are not a security guarantee.
- If Windows Application Control blocks Streamlit or Python execution, request administrator approval rather than bypassing policy.
