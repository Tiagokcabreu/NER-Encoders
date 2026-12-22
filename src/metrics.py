from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from seqeval.metrics import accuracy_score, f1_score, precision_score, recall_score


IGNORE_INDEX = -100


def compute_token_classification_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    label_names: Sequence[str],
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, float]:
    if predictions.ndim != 2 or labels.ndim != 2:
        raise ValueError("predictions and labels must be two-dimensional")
    if predictions.shape != labels.shape:
        raise ValueError(
            f"predictions and labels have different shapes: "
            f"{predictions.shape} != {labels.shape}"
        )

    true_labels: list[list[str]] = []
    predicted_labels: list[list[str]] = []

    for prediction_row, label_row in zip(predictions, labels):
        true_sequence: list[str] = []
        predicted_sequence: list[str] = []

        for prediction_id, label_id in zip(prediction_row, label_row):
            if label_id == ignore_index:
                continue
            if label_id < 0 or label_id >= len(label_names):
                raise ValueError(f"Invalid label ID: {label_id}")
            if prediction_id < 0 or prediction_id >= len(label_names):
                raise ValueError(f"Invalid prediction ID: {prediction_id}")

            true_sequence.append(label_names[label_id])
            predicted_sequence.append(label_names[prediction_id])

        true_labels.append(true_sequence)
        predicted_labels.append(predicted_sequence)

    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(precision_score(true_labels, predicted_labels)),
        "recall": float(recall_score(true_labels, predicted_labels)),
        "f1": float(f1_score(true_labels, predicted_labels)),
    }


def create_compute_metrics(
    label_names: Sequence[str],
) -> Any:
    def compute_metrics(eval_prediction: Any) -> dict[str, float]:
        predictions = np.asarray(eval_prediction.predictions)
        labels = np.asarray(eval_prediction.label_ids)

        if predictions.ndim != 3:
            raise ValueError(
                "Token-classification predictions must be three-dimensional"
            )

        prediction_ids = predictions.argmax(axis=-1)
        return compute_token_classification_metrics(
            predictions=prediction_ids,
            labels=labels,
            label_names=label_names,
        )

    return compute_metrics
