from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from datasets import DatasetDict
from transformers import (
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from .metrics import create_compute_metrics


def create_token_classifier_trainer(
    *,
    model: Any,
    tokenizer: Any,
    dataset: DatasetDict,
    label_names: Sequence[str],
    training_arguments: TrainingArguments,
) -> Trainer:
    if "train" not in dataset or "validation" not in dataset:
        raise ValueError("dataset must contain train and validation splits")

    required_columns = {"input_ids", "attention_mask", "labels"}
    for split_name, split_dataset in dataset.items():
        missing_columns = required_columns.difference(split_dataset.column_names)
        if missing_columns:
            raise ValueError(
                f"Split '{split_name}' is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        label_pad_token_id=-100,
    )

    return Trainer(
        model=model,
        args=training_arguments,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=create_compute_metrics(label_names),
    )
