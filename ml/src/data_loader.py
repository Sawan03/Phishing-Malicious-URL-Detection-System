"""Load the PhiUSIIL dataset from UCI or a local CSV file."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd


DATASET_ID = 967
TARGET_COLUMN = "label"
RAW_DATA_FILENAME = "PhiUSIIL_Phishing_URL_Dataset.csv"


def _combine_features_and_target(
    features: pd.DataFrame,
    targets: pd.DataFrame,
) -> pd.DataFrame:
    """Combine UCI's separate feature and target tables without relabeling."""
    if len(features) != len(targets):
        raise ValueError(
            "Feature and target row counts differ: "
            f"{len(features)} != {len(targets)}."
        )
    if TARGET_COLUMN not in targets.columns:
        raise ValueError(
            f"Expected target column {TARGET_COLUMN!r}; "
            f"received {list(targets.columns)!r}."
        )
    if TARGET_COLUMN in features.columns:
        raise ValueError(
            f"The feature table already contains {TARGET_COLUMN!r}."
        )

    return pd.concat(
        [features.reset_index(drop=True), targets.reset_index(drop=True)],
        axis=1,
    )


def load_local_csv(
    csv_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load a local CSV and return features, target, and combined data.

    The CSV is read-only from this function's perspective. The target column
    and its values are preserved as they appear in the file.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset CSV was not found: {path}")

    combined = pd.read_csv(path)
    if TARGET_COLUMN not in combined.columns:
        raise ValueError(
            f"Local CSV must contain target column {TARGET_COLUMN!r}. "
            f"Available columns: {list(combined.columns)!r}"
        )

    target = combined[[TARGET_COLUMN]].copy()
    features = combined.drop(columns=[TARGET_COLUMN]).copy()
    return features, target, combined


def save_raw_copy(
    combined: pd.DataFrame,
    raw_data_dir: Path,
    overwrite: bool = False,
) -> Path:
    """Save a CSV snapshot without replacing an existing file by default."""
    directory = Path(raw_data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / RAW_DATA_FILENAME

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing raw dataset: {destination}"
        )

    combined.to_csv(destination, index=False)
    return destination


def load_phiusiil_dataset(
    csv_path: Optional[Path] = None,
    raw_data_dir: Optional[Path] = None,
    save_copy: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch UCI dataset 967 or load a manually downloaded CSV.

    Returns ``(features, target, combined)``. Set ``csv_path`` to use a local
    CSV; otherwise the dataset is fetched with ``ucimlrepo``. When
    ``save_copy`` is true for a UCI fetch, a CSV snapshot is written only when
    its destination does not already exist. Existing raw files are never
    silently replaced.
    """
    if csv_path is not None:
        return load_local_csv(csv_path)

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError(
            "Fetching from UCI requires ucimlrepo. Install it with "
            "`pip install -r ml/requirements.txt`."
        ) from exc

    dataset = fetch_ucirepo(id=DATASET_ID)
    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()
    combined = _combine_features_and_target(features, target)

    if save_copy:
        if raw_data_dir is None:
            raise ValueError(
                "raw_data_dir is required when save_copy=True."
            )
        save_raw_copy(combined, raw_data_dir)

    return features, target, combined

