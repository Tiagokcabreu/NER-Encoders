from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from transformers import AutoModelForTokenClassification

from .dataset import LENER_LABELS, build_label_mapping


MODEL_ID = "unb-labia/BERTomelo-ModernBERT-Large-v1"


def validate_label_names(label_names: Sequence[str]) -> None:
    if not label_names:
        raise ValueError("label_names must contain at least one label")
    if any(not isinstance(label, str) or not label for label in label_names):
        raise ValueError("label_names must contain non-empty strings")
    if len(set(label_names)) != len(label_names):
        raise ValueError("label_names must not contain duplicates")


def create_token_classifier(
    model_id: str,
    label_names: Sequence[str],
    **model_kwargs: Any,
) -> Any:
    validate_label_names(label_names)
    label_to_id, id_to_label = build_label_mapping(label_names)

    return AutoModelForTokenClassification.from_pretrained(
        model_id,
        num_labels=len(label_names),
        label2id=label_to_id,
        id2label=id_to_label,
        **model_kwargs,
    )


def create_lener_token_classifier(
    model_id: str = MODEL_ID,
    **model_kwargs: Any,
) -> Any:
    return create_token_classifier(
        model_id=model_id,
        label_names=LENER_LABELS,
        **model_kwargs,
    )
