from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from datasets import DatasetDict, load_dataset


LENER_DATASET_ID = "peluz/lener_br"
LENER_CONFIG = "lener_br"
LENER_LABELS = (
    "O",
    "B-ORGANIZACAO",
    "I-ORGANIZACAO",
    "B-PESSOA",
    "I-PESSOA",
    "B-TEMPO",
    "I-TEMPO",
    "B-LOCAL",
    "I-LOCAL",
    "B-LEGISLACAO",
    "I-LEGISLACAO",
    "B-JURISPRUDENCIA",
    "I-JURISPRUDENCIA",
)
REQUIRED_SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = ("tokens", "ner_tags")


@dataclass(frozen=True)
class DatasetSummary:
    num_examples: int
    num_words: int
    num_entities: int
    min_words: int
    max_words: int
    mean_words: float
    label_counts: Mapping[str, int]


def build_label_mapping(
    label_names: Sequence[str] = LENER_LABELS,
) -> tuple[dict[str, int], dict[int, str]]:
    label_to_id = {label: index for index, label in enumerate(label_names)}
    id_to_label = {index: label for index, label in enumerate(label_names)}
    return label_to_id, id_to_label


def load_lener_br() -> DatasetDict:
    dataset = load_dataset(
        LENER_DATASET_ID,
        LENER_CONFIG,
        trust_remote_code=True,
    )
    if not isinstance(dataset, DatasetDict):
        raise TypeError("LeNER-BR loading must return a DatasetDict")

    dataset = dataset.filter(lambda example: bool(example["tokens"]))
    validate_lener_dataset(dataset)
    return dataset


def validate_lener_dataset(
    dataset: DatasetDict,
    label_names: Sequence[str] = LENER_LABELS,
) -> None:
    missing_splits = set(REQUIRED_SPLITS).difference(dataset.keys())
    if missing_splits:
        raise ValueError(
            f"Missing required splits: {', '.join(sorted(missing_splits))}"
        )

    for split in REQUIRED_SPLITS:
        split_dataset = dataset[split]
        missing_columns = set(REQUIRED_COLUMNS).difference(split_dataset.column_names)
        if missing_columns:
            raise ValueError(
                f"Split '{split}' is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        feature = split_dataset.features.get("ner_tags")
        feature_names = _get_class_label_names(feature)
        if feature_names is not None and tuple(feature_names) != tuple(label_names):
            raise ValueError(
                f"Split '{split}' has unexpected label names: {feature_names}"
            )

        for example_index, example in enumerate(split_dataset):
            _validate_example(
                example=example,
                split=split,
                example_index=example_index,
                label_names=label_names,
            )


def summarize_dataset(
    dataset: DatasetDict,
    label_names: Sequence[str] = LENER_LABELS,
) -> dict[str, DatasetSummary]:
    validate_lener_dataset(dataset, label_names)
    summaries: dict[str, DatasetSummary] = {}

    for split in REQUIRED_SPLITS:
        lengths: list[int] = []
        label_counts: Counter[str] = Counter()
        num_entities = 0

        for example in dataset[split]:
            tokens = example["tokens"]
            ner_tags = example["ner_tags"]
            lengths.append(len(tokens))

            for label_id in ner_tags:
                label_counts[label_names[label_id]] += 1
                if label_names[label_id].startswith("B-"):
                    num_entities += 1

        summaries[split] = DatasetSummary(
            num_examples=len(dataset[split]),
            num_words=sum(lengths),
            num_entities=num_entities,
            min_words=min(lengths, default=0),
            max_words=max(lengths, default=0),
            mean_words=(sum(lengths) / len(lengths)) if lengths else 0.0,
            label_counts=dict(sorted(label_counts.items())),
        )

    return summaries


def _validate_example(
    example: Mapping[str, Any],
    split: str,
    example_index: int,
    label_names: Sequence[str],
) -> None:
    tokens = example["tokens"]
    ner_tags = example["ner_tags"]

    if not isinstance(tokens, list) or not isinstance(ner_tags, list):
        raise TypeError(
            f"Split '{split}' example {example_index} must contain list fields"
        )
    if len(tokens) != len(ner_tags):
        raise ValueError(
            f"Split '{split}' example {example_index} has "
            f"{len(tokens)} tokens but {len(ner_tags)} labels"
        )
    if not tokens:
        raise ValueError(f"Split '{split}' example {example_index} is empty")

    for label_index, label_id in enumerate(ner_tags):
        if isinstance(label_id, bool) or not isinstance(label_id, int):
            raise TypeError(
                f"Split '{split}' example {example_index} label "
                f"{label_index} is not an integer"
            )
        if label_id < 0 or label_id >= len(label_names):
            raise ValueError(
                f"Split '{split}' example {example_index} has invalid "
                f"label ID {label_id}"
            )


def _get_class_label_names(feature: Any) -> list[str] | None:
    feature_sequence = getattr(feature, "feature", None)
    names = getattr(feature_sequence, "names", None)
    return list(names) if names is not None else None
