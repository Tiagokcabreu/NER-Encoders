from datasets import Dataset, DatasetDict
import pytest

from src.dataset import (
    LENER_LABELS,
    DatasetSummary,
    build_label_mapping,
    summarize_dataset,
    validate_lener_dataset,
)


def make_dataset() -> DatasetDict:
    rows = {
        "id": ["0"],
        "tokens": [["São", "Paulo"]],
        "ner_tags": [[7, 8]],
    }
    return DatasetDict(
        {
            split: Dataset.from_dict(rows)
            for split in ("train", "validation", "test")
        }
    )


def test_label_mapping_matches_lener_br_order():
    label_to_id, id_to_label = build_label_mapping()

    assert label_to_id["O"] == 0
    assert label_to_id["B-JURISPRUDENCIA"] == 11
    assert id_to_label[12] == "I-JURISPRUDENCIA"
    assert len(label_to_id) == len(LENER_LABELS)


def test_validate_lener_dataset_accepts_valid_dataset():
    validate_lener_dataset(make_dataset())


def test_validate_lener_dataset_rejects_mismatched_lengths():
    dataset = make_dataset()
    dataset["train"] = Dataset.from_dict(
        {
            "id": ["0"],
            "tokens": [["São", "Paulo"]],
            "ner_tags": [[7]],
        }
    )

    with pytest.raises(ValueError, match="2 tokens but 1 labels"):
        validate_lener_dataset(dataset)


def test_summarize_dataset_returns_original_word_and_entity_counts():
    summary = summarize_dataset(make_dataset())["train"]

    assert summary == DatasetSummary(
        num_examples=1,
        num_words=2,
        num_entities=1,
        min_words=2,
        max_words=2,
        mean_words=2.0,
        label_counts={"B-LOCAL": 1, "I-LOCAL": 1},
    )
