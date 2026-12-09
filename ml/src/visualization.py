"""Generate Phase 1 exploratory plots without modifying the input data."""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .preprocessing import add_readable_target_label


FIGURES = {
    "class_count": "01_class_count.png",
    "class_distribution": "02_class_distribution.png",
    "url_length": "03_url_length_distribution.png",
    "domain_length": "04_domain_length_distribution.png",
    "subdomain_count": "05_subdomain_distribution.png",
    "special_characters": "06_special_character_distribution.png",
    "https_comparison": "07_https_usage_by_class.png",
    "ip_comparison": "08_ip_address_usage_by_class.png",
    "correlation": "09_numerical_feature_correlation.png",
    "characteristic_boxplots": "10_url_characteristic_boxplots.png",
}


def _require_columns(data: pd.DataFrame, columns: List[str]) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise KeyError(
            "The dataset is missing columns required for plotting: "
            f"{missing!r}"
        )


def generate_eda_figures(data: pd.DataFrame,
                         output_dir: Path) -> Dict[str, Path]:
    """Create the requested EDA figures and return their output paths."""
    required = [
        "label", "URLLength", "DomainLength", "NoOfSubDomain",
        "NoOfOtherSpecialCharsInURL", "IsHTTPS", "IsDomainIP",
    ]
    _require_columns(data, required)
    labeled = add_readable_target_label(data)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    outputs = {}

    def save(name: str, figure: plt.Figure) -> None:
        path = destination / FIGURES[name]
        figure.tight_layout()
        figure.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        outputs[name] = path

    figure, axis = plt.subplots(figsize=(7, 5))
    sns.countplot(
        data=labeled,
        x="target_label",
        order=["Legitimate", "Phishing"],
        ax=axis,
    )
    axis.set(
        title="URL counts by target class",
        xlabel="Class",
        ylabel="Records",
    )
    save("class_count", figure)

    percentages = (
        labeled["target_label"]
        .value_counts(normalize=True)
        .mul(100)
        .reindex(
            ["Legitimate", "Phishing"],
            fill_value=0,
        )
    )
    figure, axis = plt.subplots(figsize=(7, 5))
    sns.barplot(x=percentages.index, y=percentages.values, ax=axis)
    axis.set(
        title="Target class distribution",
        xlabel="Class",
        ylabel="Records (%)",
    )
    save("class_distribution", figure)

    for key, column, title, xlabel in [
        ("url_length", "URLLength", "URL length distribution", "URL length"),
        ("domain_length", "DomainLength", "Domain length distribution",
         "Domain length"),
        ("subdomain_count", "NoOfSubDomain", "Subdomain count distribution",
         "Number of subdomains"),
        ("special_characters", "NoOfOtherSpecialCharsInURL",
         "Special characters in URL", "Other special-character count"),
    ]:
        figure, axis = plt.subplots(figsize=(8, 5))
        sns.histplot(
            data=labeled,
            x=column,
            hue="target_label",
            bins=40,
            element="step",
            stat="count",
            common_norm=False,
            ax=axis,
        )
        axis.set(title=title, xlabel=xlabel, ylabel="Records")
        save(key, figure)

    for key, column, title, xlabel in [
        ("https_comparison", "IsHTTPS", "HTTPS usage by target class",
         "HTTPS indicator (dataset value)"),
        ("ip_comparison", "IsDomainIP", "IP-address usage by target class",
         "IP-address indicator (dataset value)"),
    ]:
        figure, axis = plt.subplots(figsize=(7, 5))
        sns.countplot(
            data=labeled,
            x=column,
            hue="target_label",
            ax=axis,
        )
        axis.set(title=title, xlabel=xlabel, ylabel="Records")
        save(key, figure)

    numeric = labeled.select_dtypes(include="number").drop(
        columns=["label"], errors="ignore"
    )
    correlation = numeric.corr()
    figure, axis = plt.subplots(figsize=(18, 14))
    sns.heatmap(correlation, cmap="coolwarm", center=0, ax=axis)
    axis.set(title="Correlation heatmap of numerical features")
    save("correlation", figure)

    box_columns = ["URLLength", "DomainLength", "NoOfSubDomain"]
    figure, axes = plt.subplots(1, len(box_columns), figsize=(15, 5))
    for axis, column in zip(axes, box_columns):
        sns.boxplot(
            data=labeled,
            x="target_label",
            y=column,
            ax=axis,
            order=["Legitimate", "Phishing"],
        )
        axis.set_title(column)
        axis.set_xlabel("Class")
    save("characteristic_boxplots", figure)

    return outputs

