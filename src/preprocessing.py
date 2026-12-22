from __future__ import annotations

from typing import Any, Mapping, Sequence

from datasets import DatasetDict

from .dataset import LENER_LABELS, validate_lener_dataset


IGNORE_INDEX = -100


def tokenize_and_align_labels(
    tokens: Sequence[str],
    ner_tags: Sequence[int],
    tokenizer: Any,
    num_labels: int,
    max_length: int = 1024,
) -> dict[str, list[int]]:
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError("A fast tokenizer is required for word-to-subword alignment")
    if max_length <= 0:
        raise ValueError("max_length must be greater than zero")
    if num_labels <= 0:
        raise ValueError("num_labels must be greater than zero")
    if len(tokens) != len(ner_tags):
        raise ValueError(
            f"Got {len(tokens)} tokens but {len(ner_tags)} labels"
        )

    for label_id in ner_tags:
        if isinstance(label_id, bool) or not isinstance(label_id, int):
            raise TypeError("Label IDs must be integers")
        if label_id < 0 or label_id >= num_labels:
            raise ValueError(
                f"Label ID {label_id} is outside the range [0, {num_labels})"
            )

    encoding = tokenizer(
        list(tokens),
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
    )
    word_ids = encoding.word_ids(batch_index=0)
    if word_ids is None:
        raise RuntimeError("Tokenizer did not return word IDs")

    aligned_labels: list[int] = []
    previous_word_id: int | None = None
    for word_id in word_ids:
        if word_id is None:
            aligned_labels.append(IGNORE_INDEX)
        elif word_id != previous_word_id:
            aligned_labels.append(ner_tags[word_id])
        else:
            aligned_labels.append(IGNORE_INDEX)
        previous_word_id = word_id

    input_ids = encoding["input_ids"]
    if len(input_ids) != len(aligned_labels):
        raise RuntimeError(
            "Tokenizer returned different input and label sequence lengths"
        )

    output = {
        "input_ids": list(input_ids),
        "attention_mask": list(encoding["attention_mask"]),
        "labels": aligned_labels,
    }
    return output


def preprocess_dataset(
    dataset: DatasetDict,
    tokenizer: Any,
    num_labels: int,
    max_length: int = 1024,
    num_proc: int | None = None,
    tokens_column: str = "tokens",
    labels_column: str = "ner_tags",
) -> DatasetDict:
    if len(dataset) == 0:
        raise ValueError("dataset must contain at least one split")
    if num_labels <= 0:
        raise ValueError("num_labels must be greater than zero")
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError("A fast tokenizer is required for word-to-subword alignment")
    if max_length <= 0:
        raise ValueError("max_length must be greater than zero")

    for split_name, split_dataset in dataset.items():
        missing_columns = {
            tokens_column,
            labels_column,
        }.difference(split_dataset.column_names)
        if missing_columns:
            raise ValueError(
                f"Split '{split_name}' is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

    def process_example(example: Mapping[str, Any]) -> dict[str, list[int]]:
        return tokenize_and_align_labels(
            tokens=example[tokens_column],
            ner_tags=example[labels_column],
            tokenizer=tokenizer,
            num_labels=num_labels,
            max_length=max_length,
        )

    first_split = next(iter(dataset.keys()))
    return dataset.map(
        process_example,
        remove_columns=dataset[first_split].column_names,
        num_proc=num_proc,
        desc="Aligning token labels",
    )


def preprocess_lener_dataset(
    dataset: DatasetDict,
    tokenizer: Any,
    max_length: int = 1024,
    num_proc: int | None = None,
) -> DatasetDict:
    validate_lener_dataset(dataset)
    return preprocess_dataset(
        dataset=dataset,
        tokenizer=tokenizer,
        num_labels=len(LENER_LABELS),
        max_length=max_length,
        num_proc=num_proc,
        tokens_column="tokens",
        labels_column="ner_tags",
    )
