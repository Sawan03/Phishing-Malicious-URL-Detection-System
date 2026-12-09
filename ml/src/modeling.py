"""Train, persist, and run the URL-only Phase 2 classifier."""

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .url_features import FEATURE_COLUMNS, extract_url_features


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)
DEFAULT_ARTIFACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "url_model.json"
)


@dataclass(frozen=True)
class ModelBundle:
    coefficients: np.ndarray
    intercept: float
    feature_means: np.ndarray
    feature_scales: np.ndarray
    metrics: Dict[str, Any]
    dataset_rows: int
    train_rows: int
    test_rows: int
    dataset_signature: Dict[str, int]


@dataclass(frozen=True)
class _Split:
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass(frozen=True)
class UrlPrediction:
    label: str
    phishing_probability: float
    legitimate_probability: float


def _dataset_signature(path: Path) -> Dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "modified_ns": stat.st_mtime_ns}


def _features_for_dataset(urls: List[str]) -> pd.DataFrame:
    records = []
    for row_number, url in enumerate(urls, start=2):
        try:
            records.append(extract_url_features(url))
        except ValueError as exc:
            raise ValueError(
                f"Invalid URL in the dataset at CSV row {row_number}: {exc}"
            ) from exc
    return pd.DataFrame.from_records(records, columns=FEATURE_COLUMNS)


def _read_dataset(csv_path: Path) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset CSV was not found: {csv_path}. "
            "Place the dataset at data/raw/PhiUSIIL_Phishing_URL_Dataset.csv."
        )

    data = pd.read_csv(
        csv_path,
        usecols=["URL", "label"],
        dtype={"URL": "string"},
    )
    if data.empty:
        raise ValueError("The dataset CSV contains no records.")
    if data["URL"].isna().any() or data["label"].isna().any():
        raise ValueError("The dataset has missing URL or label values.")

    try:
        numeric_labels = pd.to_numeric(data["label"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Dataset labels must be numeric 0 or 1.") from exc

    unexpected_labels = set(numeric_labels.unique()).difference({0, 1})
    if unexpected_labels:
        raise ValueError(
            f"Expected dataset labels 0 and 1; found "
            f"{sorted(unexpected_labels)!r}."
        )
    labels = numeric_labels.to_numpy(dtype=int)

    urls = data["URL"].astype(str).tolist()
    return _features_for_dataset(urls), labels, urls


def _grouped_split(labels: np.ndarray, urls: List[str]) -> _Split:
    groups = [url.strip().casefold() for url in urls]
    group_labels: Dict[str, int] = {}
    for group, label in zip(groups, labels):
        previous = group_labels.setdefault(group, int(label))
        if previous != label:
            raise ValueError(
                "The dataset contains identical URLs with conflicting labels; "
                "review duplicates before training."
            )

    unique_groups = list(group_labels)
    random.Random(42).shuffle(unique_groups)
    test_group_count = max(1, int(np.ceil(len(unique_groups) * 0.2)))
    test_groups = set(unique_groups[:test_group_count])
    test_mask = np.fromiter(
        (group in test_groups for group in groups),
        dtype=bool,
        count=len(groups),
    )
    train_indices = np.flatnonzero(~test_mask)
    test_indices = np.flatnonzero(test_mask)

    if (
        set(np.unique(labels[train_indices])) != {0, 1}
        or set(np.unique(labels[test_indices])) != {0, 1}
    ):
        raise ValueError(
            "The grouped train/test split must contain both target classes. "
            "Check the dataset labels and repeated URLs."
        )
    return _Split(train_indices, test_indices)


def _fit_logistic_regression(
    features: np.ndarray,
    targets: np.ndarray,
) -> Tuple[np.ndarray, float]:
    coefficients = np.zeros(features.shape[1], dtype=np.float64)
    intercept = 0.0
    generator = np.random.default_rng(42)
    learning_rate = 0.05
    regularization = 1e-4
    batch_size = 4096

    for _ in range(35):
        order = generator.permutation(len(targets))
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch = features[batch_indices]
            expected = targets[batch_indices]
            logits = np.clip(batch @ coefficients + intercept, -30, 30)
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            errors = probabilities - expected
            coefficients -= learning_rate * (
                batch.T @ errors / len(batch)
                + regularization * coefficients
            )
            intercept -= learning_rate * float(errors.mean())

    return coefficients, intercept


def _predict_phishing_probabilities(
    features: np.ndarray,
    bundle: ModelBundle,
) -> np.ndarray:
    scaled = (features - bundle.feature_means) / bundle.feature_scales
    logits = np.clip(scaled @ bundle.coefficients + bundle.intercept, -30, 30)
    return 1.0 / (1.0 + np.exp(-logits))


def _roc_auc(targets: np.ndarray, scores: np.ndarray) -> float:
    positive_count = int(targets.sum())
    negative_count = len(targets) - positive_count
    if not positive_count or not negative_count:
        raise ValueError("ROC-AUC requires examples from both target classes.")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end

    positive_rank_sum = float(ranks[targets == 1].sum())
    return (
        positive_rank_sum - positive_count * (positive_count + 1) / 2
    ) / (positive_count * negative_count)


def _train(csv_path: Path, artifact_path: Path) -> ModelBundle:
    features, labels, urls = _read_dataset(csv_path)
    split = _grouped_split(labels, urls)
    all_features = features.to_numpy(dtype=np.float64)
    training_features = all_features[split.train_indices]
    feature_means = training_features.mean(axis=0)
    feature_scales = training_features.std(axis=0)
    feature_scales[feature_scales == 0] = 1.0
    scaled_training = (training_features - feature_means) / feature_scales
    y_train = (labels[split.train_indices] == 0).astype(np.float64)
    coefficients, intercept = _fit_logistic_regression(
        scaled_training,
        y_train,
    )

    test_features = all_features[split.test_indices]
    y_test = (labels[split.test_indices] == 0).astype(np.int8)
    phishing_scores = _predict_phishing_probabilities(
        test_features,
        ModelBundle(
            coefficients=coefficients,
            intercept=intercept,
            feature_means=feature_means,
            feature_scales=feature_scales,
            metrics={},
            dataset_rows=len(features),
            train_rows=len(split.train_indices),
            test_rows=len(split.test_indices),
            dataset_signature={},
        ),
    )
    predictions = (phishing_scores >= 0.5).astype(np.int8)
    true_positives = int(np.sum((y_test == 1) & (predictions == 1)))
    false_positives = int(np.sum((y_test == 0) & (predictions == 1)))
    false_negatives = int(np.sum((y_test == 1) & (predictions == 0)))
    phishing_precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    phishing_recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    phishing_f1 = (
        2 * phishing_precision * phishing_recall
        / (phishing_precision + phishing_recall)
        if phishing_precision + phishing_recall
        else 0.0
    )
    confusion = [
        [
            int(np.sum((y_test == 1) & (predictions == 1))),
            int(np.sum((y_test == 1) & (predictions == 0))),
        ],
        [
            int(np.sum((y_test == 0) & (predictions == 1))),
            int(np.sum((y_test == 0) & (predictions == 0))),
        ],
    ]

    metrics: Dict[str, Any] = {
        "accuracy": float(np.mean(y_test == predictions)),
        "phishing_precision": float(phishing_precision),
        "phishing_recall": float(phishing_recall),
        "phishing_f1": float(phishing_f1),
        "roc_auc": _roc_auc(y_test, phishing_scores),
        "confusion_matrix": confusion,
        "confusion_matrix_labels": ["Phishing", "Legitimate"],
        "phishing_threshold": 0.5,
    }
    bundle = ModelBundle(
        coefficients=coefficients,
        intercept=intercept,
        feature_means=feature_means,
        feature_scales=feature_scales,
        metrics=metrics,
        dataset_rows=len(features),
        train_rows=len(split.train_indices),
        test_rows=len(split.test_indices),
        dataset_signature=_dataset_signature(csv_path),
    )

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = artifact_path.with_name(
        artifact_path.name + f".{os.getpid()}.tmp"
    )
    try:
        payload = {
            "format_version": 1,
            "features": list(FEATURE_COLUMNS),
            "coefficients": bundle.coefficients.tolist(),
            "intercept": bundle.intercept,
            "feature_means": bundle.feature_means.tolist(),
            "feature_scales": bundle.feature_scales.tolist(),
            "metrics": bundle.metrics,
            "dataset_rows": bundle.dataset_rows,
            "train_rows": bundle.train_rows,
            "test_rows": bundle.test_rows,
            "dataset_signature": bundle.dataset_signature,
        }
        temporary_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_path, artifact_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return bundle


def load_or_train_model(
    csv_path: Path = DEFAULT_DATASET_PATH,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
) -> ModelBundle:
    """Load a current local model, or train and save one from the CSV."""
    dataset = Path(csv_path)
    artifact = Path(artifact_path)
    if not dataset.is_file():
        raise FileNotFoundError(
            f"Dataset CSV was not found: {dataset}. "
            "Place the dataset at data/raw/PhiUSIIL_Phishing_URL_Dataset.csv."
        )
    signature = _dataset_signature(dataset)

    if artifact.is_file():
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        if (
            payload.get("format_version") == 1
            and tuple(payload.get("features", ())) == FEATURE_COLUMNS
            and payload.get("dataset_signature") == signature
        ):
            return ModelBundle(
                coefficients=np.asarray(payload["coefficients"], dtype=float),
                intercept=float(payload["intercept"]),
                feature_means=np.asarray(payload["feature_means"], dtype=float),
                feature_scales=np.asarray(payload["feature_scales"], dtype=float),
                metrics=payload["metrics"],
                dataset_rows=int(payload["dataset_rows"]),
                train_rows=int(payload["train_rows"]),
                test_rows=int(payload["test_rows"]),
                dataset_signature=payload["dataset_signature"],
            )
    return _train(dataset, artifact)


def predict_url(url: str, bundle: ModelBundle) -> UrlPrediction:
    """Predict from a URL string; this function never performs network I/O."""
    row = np.asarray(
        [[extract_url_features(url)[column] for column in FEATURE_COLUMNS]],
        dtype=np.float64,
    )
    phishing_probability = float(
        _predict_phishing_probabilities(row, bundle)[0]
    )
    legitimate_probability = 1.0 - phishing_probability
    label = (
        "Phishing"
        if phishing_probability >= bundle.metrics["phishing_threshold"]
        else "Legitimate"
    )
    return UrlPrediction(
        label=label,
        phishing_probability=phishing_probability,
        legitimate_probability=legitimate_probability,
    )


def main() -> None:
    bundle = load_or_train_model()
    print(f"Dataset records: {bundle.dataset_rows:,}")
    print(f"Training records: {bundle.train_rows:,}")
    print(f"Held-out test records: {bundle.test_rows:,}")
    print(json.dumps(bundle.metrics, indent=2))
    print(f"Model saved to: {DEFAULT_ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
