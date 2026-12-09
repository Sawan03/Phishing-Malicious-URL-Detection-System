"""Label-safe helpers for dataset inspection and derived analysis columns."""

from typing import Dict, Iterable

import numpy as np
import pandas as pd


TARGET_COLUMN = "label"
LABEL_COLUMN = "target_label"
TARGET_LABELS = {0: "Phishing", 1: "Legitimate"}


def add_readable_target_label(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> pd.DataFrame:
    """Add human-readable labels while retaining the original target values."""
    if target_column not in data.columns:
        raise KeyError(f"Target column {target_column!r} is missing.")

    values = set(data[target_column].dropna().unique())
    unexpected = values.difference(TARGET_LABELS)
    if unexpected:
        raise ValueError(
            "Unexpected target values "
            f"{sorted(unexpected, key=str)!r}; expected only "
            f"{list(TARGET_LABELS)}."
        )
    if data[target_column].isna().any():
        raise ValueError("Target column contains missing values.")

    result = data.copy()
    result[label_column] = result[target_column].map(TARGET_LABELS)
    return result


def missing_value_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing counts and percentages."""
    counts = data.isna().sum()
    return pd.DataFrame(
        {
            "missing_count": counts,
            "missing_percent": (counts / len(data) * 100).round(4)
            if len(data)
            else np.nan,
        }
    ).sort_values("missing_count", ascending=False)


def duplicate_summary(data: pd.DataFrame,
                      target_column: str = TARGET_COLUMN) -> Dict[str, int]:
    """Summarize duplicates without removing any records."""
    duplicate_rows = int(data.duplicated().sum())
    result = {
        "duplicate_rows": duplicate_rows,
        "duplicate_groups_with_conflicting_labels": 0,
    }

    if target_column in data.columns:
        comparison_columns = [
            column for column in data.columns if column != target_column
        ]
        if comparison_columns:
            label_counts = (
                data.groupby(comparison_columns, dropna=False)[target_column]
                .nunique(dropna=False)
            )
            result["duplicate_groups_with_conflicting_labels"] = int(
                (label_counts > 1).sum()
            )
    return result


def column_type_summary(data: pd.DataFrame) -> Dict[str, Iterable[str]]:
    """Return numeric and non-numeric column names."""
    numeric = data.select_dtypes(include=np.number).columns.tolist()
    categorical = [
        column for column in data.columns if column not in numeric
    ]
    return {"numerical": numeric, "categorical": categorical}

