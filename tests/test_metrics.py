import numpy as np
import pytest

from src.metrics import compute_token_classification_metrics


def test_compute_metrics_returns_entity_level_scores():
    predictions = np.array([[1, 2, 0, 0]])
    labels = np.array([[1, 2, 0, -100]])

    metrics = compute_token_classification_metrics(
        predictions=predictions,
        labels=labels,
        label_names=["O", "B-PESSOA", "I-PESSOA"],
    )

    assert metrics == {
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }


def test_compute_metrics_ignores_negative_labels():
    predictions = np.array([[1, 2, 0]])
    labels = np.array([[1, -100, 0]])

    metrics = compute_token_classification_metrics(
        predictions=predictions,
        labels=labels,
        label_names=["O", "B-PESSOA", "I-PESSOA"],
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0


def test_compute_metrics_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="different shapes"):
        compute_token_classification_metrics(
            predictions=np.array([[1, 2]]),
            labels=np.array([[1]]),
            label_names=["O", "B-PESSOA", "I-PESSOA"],
        )
