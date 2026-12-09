"""Create a fact-based Markdown summary of the PhiUSIIL EDA."""

from pathlib import Path
from textwrap import fill
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .preprocessing import (
    TARGET_LABELS,
    add_readable_target_label,
    duplicate_summary,
    missing_value_summary,
)


DATASET_URL = (
    "https://archive.ics.uci.edu/dataset/967/"
    "phiusiil+phishing+url+dataset"
)


def _format_table(data: pd.DataFrame) -> str:
    """Format a small DataFrame as a Markdown table."""
    headers = [str(column) for column in data.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in data.itertuples(index=False, name=None):
        values = [str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def generate_eda_report(
    data: pd.DataFrame,
    output_path: Path,
    figure_paths: Dict[str, Path],
) -> Path:
    """Write observed dataset summaries and visualization references."""
    if "label" not in data.columns:
        raise KeyError("The dataset must contain the 'label' target column.")
    labeled = add_readable_target_label(data)
    rows, columns = data.shape
    feature_count = columns - 1
    missing = missing_value_summary(data)
    duplicates = duplicate_summary(data)
    class_counts = (
        labeled["target_label"].value_counts()
        .reindex(["Legitimate", "Phishing"], fill_value=0)
        .rename_axis("class")
        .reset_index(name="records")
    )
    class_counts["percent"] = (
        class_counts["records"] / rows * 100
    ).round(2)

    statistics = []
    for column in [
        "URLLength",
        "DomainLength",
        "NoOfSubDomain",
        "NoOfOtherSpecialCharsInURL",
    ]:
        if column in data.columns:
            values = pd.to_numeric(data[column], errors="coerce")
            statistics.append(
                {
                    "feature": column,
                    "mean": f"{values.mean():.2f}",
                    "median": f"{values.median():.2f}",
                    "min": f"{values.min():.2f}",
                    "max": f"{values.max():.2f}",
                }
            )
    statistics_table = pd.DataFrame(statistics)

    comparison_columns = [
        column for column in [
            "URLLength", "DomainLength", "NoOfSubDomain",
            "NoOfOtherSpecialCharsInURL",
        ]
        if column in labeled.columns
    ]
    if comparison_columns:
        class_medians = (
            labeled.groupby("target_label")[comparison_columns]
            .median()
            .reindex(["Legitimate", "Phishing"])
            .transpose()
            .reset_index(names="feature")
            .rename_axis(columns=None)
            .round(2)
        )
    else:
        class_medians = pd.DataFrame()

    rate_rows = []
    for column in ["IsHTTPS", "IsDomainIP"]:
        if column in data.columns:
            numeric = pd.to_numeric(data[column], errors="coerce")
            for class_name in ["Legitimate", "Phishing"]:
                mask = labeled["target_label"].eq(class_name)
                rate_rows.append(
                    {
                        "feature": column,
                        "class": class_name,
                        "dataset value 1 (%)": (
                            numeric[mask].eq(1).mean() * 100
                        ).round(2),
                    }
                )
    rate_table = pd.DataFrame(rate_rows)

    numeric_features = data.select_dtypes(include=np.number).drop(
        columns=["label"], errors="ignore"
    )
    correlation_pairs = []
    if numeric_features.shape[1] > 1:
        correlations = numeric_features.corr()
        upper_triangle = correlations.where(
            np.triu(np.ones(correlations.shape, dtype=bool), k=1)
        )
        strongest = (
            upper_triangle.stack()
            .sort_values(key=lambda values: values.abs(), ascending=False)
            .head(5)
        )
        correlation_pairs = [
            {
                "feature pair": f"{first} / {second}",
                "correlation": f"{value:.3f}",
            }
            for (first, second), value in strongest.items()
        ]
    strongest_correlations = pd.DataFrame(correlation_pairs)

    url_duplicates = "Not assessed (URL column not found)."
    if "URL" in data.columns:
        per_url_labels = (
            labeled.groupby("URL", dropna=False)["label"].nunique()
        )
        url_duplicates = (
            f"{int(data['URL'].duplicated().sum())} repeated URL rows; "
            f"{int((per_url_labels > 1).sum())} URL groups have "
            "conflicting labels."
        )

    missing_table = missing.reset_index(names="column").rename(
        columns={"index": "column"}
    )
    missing_table = missing_table[missing_table["missing_count"] > 0]
    if missing_table.empty:
        missing_text = "No missing values were observed in the loaded data."
    else:
        missing_text = _format_table(missing_table)

    figure_names: Iterable[str] = [
        "class_count", "class_distribution", "url_length", "domain_length",
        "subdomain_count", "special_characters", "https_comparison",
        "ip_comparison", "correlation", "characteristic_boxplots",
    ]
    figure_lines = []
    for name in figure_names:
        if name in figure_paths:
            relative_path = Path("figures") / figure_paths[name].name
            figure_lines.append(
                f"- **{name.replace('_', ' ').title()}:** "
                f"`{relative_path.as_posix()}`"
            )

    target_map = ", ".join(
        f"`{value}` = **{meaning}**"
        for value, meaning in TARGET_LABELS.items()
    )
    column_listing = fill(
        ", ".join(f"`{column}`" for column in data.columns),
        width=88,
        subsequent_indent="  ",
    )
    zero_missing_columns = int((missing["missing_count"] == 0).sum())
    total_columns = len(data.columns)
    numeric_facts = [
        f"- **Dataset dimensions:** {rows:,} records x {columns:,} loaded "
        f"columns ({feature_count:,} feature columns, plus the target).",
        "- **Data types:** "
        f"{int(data.select_dtypes(include=np.number).shape[1])} numeric and "
        f"{int(data.select_dtypes(exclude=np.number).shape[1])} "
        "non-numeric columns.",
        f"- **Missing values:** {int(data.isna().sum().sum()):,} total across "
        f"{total_columns:,} columns; "
        f"{zero_missing_columns:,} columns have none.",
        f"- **Exact duplicate rows:** {duplicates['duplicate_rows']:,}; "
        f"duplicate feature groups with conflicting target values: "
        f"{duplicates['duplicate_groups_with_conflicting_labels']:,}.",
        f"- **Repeated URLs:** {url_duplicates}",
    ]
    if "URLLength" in data.columns:
        stats = data["URLLength"].describe()
        numeric_facts.append(
            f"- **URL length:** median {stats['50%']:.2f}, mean "
            f"{stats['mean']:.2f}, range {stats['min']:.2f} to "
            f"{stats['max']:.2f}."
        )
    statistics_section = (
        _format_table(statistics_table)
        if not statistics_table.empty
        else "No requested numeric features were available."
    )
    rates_section = (
        _format_table(rate_table)
        if not rate_table.empty
        else "No requested binary features were available."
    )
    class_medians_section = (
        _format_table(class_medians)
        if not class_medians.empty
        else "No selected numeric comparison features were available."
    )
    correlations_section = (
        _format_table(strongest_correlations)
        if not strongest_correlations.empty
        else "Not enough numerical features were available."
    )

    report = f"""# Phase 1: Data Collection and EDA Report

## Dataset source

PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, dataset 967:
[{DATASET_URL}]({DATASET_URL}). UCI documentation says records represent URLs
and their corresponding webpages; feature construction includes both URL and
webpage source-code signals. Dataset authors: Arvind Prasad and Shalini
Chandra (2024); UCI lists the dataset under CC BY 4.0. No submitted URL was
visited by this workflow.

## Dataset dimensions and structure

{chr(10).join(numeric_facts)}

Observed columns (in loaded order):
{column_listing}

## Target column and label mapping

Target column: **`label`**. Dataset-documented mapping: {target_map}. The
original numeric `label` values are preserved; visualizations use the derived
`target_label` column only.

{_format_table(class_counts)}

## Missing values

{missing_text}

## Duplicate summary

No rows were removed. Duplicate counts are evidence for follow-up review, not
an instruction to deduplicate. Conflicting target values are explicitly
reported above.

## Statistical observations

{statistics_section}

### Binary feature comparison

Percentages below are the observed rate where the source feature equals `1`;
they are not interpreted as causality.

{rates_section}

## Visualization findings

Generated figure files:

{chr(10).join(figure_lines)}

Observed results from the generated plots:

- The class-count and class-distribution plots show
  {class_counts.iloc[0]['records']:,} legitimate
  ({class_counts.iloc[0]['percent']:.2f}%) and
  {class_counts.iloc[1]['records']:,} phishing
  ({class_counts.iloc[1]['percent']:.2f}%) records.
- URL length has mean {data['URLLength'].mean():.2f} and median
  {data['URLLength'].median():.2f}; the mean being larger than the median and
  the observed maximum indicate a long upper tail. Review the histogram and
  boxplots before choosing any future transformations.
- Class-specific medians for selected boxplot/distribution features:

{class_medians_section}

- The HTTPS and IP-address indicator plots compare the value-1 percentages
  shown in the binary feature table above.
- The numerical correlation heatmap's strongest observed pairwise
  correlations (excluding the diagonal and target) are:

{correlations_section}

These are descriptive associations in this dataset, not causal relationships
or evidence that a feature is safe or available at prediction time. Interpret
them alongside the feature definitions and collection process.

## Potential data quality and leakage issues

- The UCI page reports no missing values; the summary above verifies the
  loaded copy rather than assuming that claim.
- Exact duplicate rows and repeated URLs should be investigated with their
  labels before any future split or deduplication.
- `FILENAME` is an identifier/other field and must not be used as a model
  input. `label` is the target, not a feature.
- The dataset mixes URL-derived variables with page-content variables.
  Content-dependent variables are unavailable from a URL string alone and
  require a separately designed, safe acquisition pipeline. Do not treat all
  listed features as available at prediction time.
- Similarity/probability/derived fields may depend on reference corpora or
  dataset construction; verify their calculation and temporal availability
  before considering them for future modeling.
- URL and domain strings may contain sensitive or live indicators. This phase
  does not open, resolve, or execute any supplied URL.

## Initial conclusions

This dataset contains both URL-only and webpage-dependent evidence. Its class
distribution and observed feature summaries are shown above; no model has
been trained and no model metrics are claimed. Before modeling, define an
inference-time feature set, inspect duplicate URL/label conflicts, and prevent
identifiers or post-analysis information from entering the inputs.
"""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    return destination

