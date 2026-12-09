# Project architecture

## Phase 1 boundaries

Phase 1 collects the UCI PhiUSIIL dataset and performs data understanding and
exploratory analysis. It deliberately does not train a model, open submitted
URLs, or implement an API, frontend, or database.

## Data flow

1. `ml/src/data_loader.py` reads a manually downloaded CSV or fetches dataset
   967 through `ucimlrepo`.
2. Feature columns and the original `label` target are returned separately
   and together for analysis.
3. `ml/src/preprocessing.py` provides non-destructive inspection helpers and
   adds readable target labels in a derived column.
4. `ml/src/visualization.py` creates analysis plots in
   `ml/reports/figures/`.
5. `ml/src/eda_report.py` writes observed dataset summaries to
   `ml/reports/phase_1_eda_report.md`.

The optional raw CSV snapshot is written only if it does not already exist.
Manual source CSVs are read without being changed. Processed data is not
silently substituted for the source.

## Phase 2 URL-only baseline

1. `ml/src/url_features.py` parses URL strings and extracts numeric features;
   it makes no network requests.
2. `ml/src/modeling.py` loads only the `URL` and `label` columns, creates a
   grouped train/test split so repeated URLs cannot cross the split, and fits
   a scaled logistic-regression baseline. The `label` is used only as the
   target.
3. Held-out accuracy, phishing precision/recall/F1, ROC-AUC, and a confusion
   matrix are saved with the local model under `ml/artifacts/`.
4. `ml/app.py` provides a local Streamlit interface for the real held-out
   metrics and interactive URL-string predictions. It never opens or resolves
   a submitted URL.

When a user enters a URL without a scheme, the interface assumes HTTPS; an
explicit `http://` scheme is preserved.

This is an experimental baseline, not a production security product. Dataset
labels and learned patterns may not generalize to new URLs. UI probabilities
are model estimates, not safety guarantees. Model artifact files are ignored
by Git and should be regenerated from the documented dataset.

## Future prediction boundary

The dataset includes URL-string, domain/DNS, webpage-content, and derived
features. A production predictor must use only fields available at the time
and in the environment where prediction occurs. Page-dependent fields cannot
be assumed available from the URL string alone. See
`docs/data_dictionary.md`; feature categories there are conservative and
should be refined against the paper's feature-generation details before any
model is designed.

