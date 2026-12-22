from datasets import Dataset, DatasetDict
import pytest

from src.preprocessing import (
    preprocess_dataset,
    preprocess_lener_dataset,
    tokenize_and_align_labels,
)


class FakeEncoding(dict):
    def __init__(self, data, word_ids):
        super().__init__(data)
        self._word_ids = word_ids

    def word_ids(self, batch_index):
        assert batch_index == 0
        return self._word_ids


class FakeTokenizer:
    is_fast = True

    def __call__(
        self,
        tokens,
        is_split_into_words,
        truncation,
        max_length,
        return_attention_mask,
    ):
        assert is_split_into_words
        assert truncation
        assert return_attention_mask

        input_ids = [2]
        word_ids = [None]
        for word_id, token in enumerate(tokens):
            pieces = ["São", "##paulo"] if token == "São" else [token]
            for piece in pieces:
                input_ids.append(10 + word_id)
                word_ids.append(word_id)
        input_ids.append(3)
        word_ids.append(None)

        if len(input_ids) > max_length:
            input_ids = input_ids[: max_length - 1] + [3]
            word_ids = word_ids[: max_length - 1] + [None]

        return FakeEncoding(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
            },
            word_ids,
        )


class FakeTokenizerWithTokenTypeIds(FakeTokenizer):
    def __call__(self, *args, **kwargs):
        encoding = super().__call__(*args, **kwargs)
        encoding["token_type_ids"] = [0] * len(encoding["input_ids"])
        return encoding


def test_aligns_bio_labels_to_first_subtoken():
    output = tokenize_and_align_labels(
        tokens=["São", "Paulo"],
        ner_tags=[7, 8],
        tokenizer=FakeTokenizer(),
        num_labels=13,
    )

    assert output["input_ids"] == [2, 10, 10, 11, 3]
    assert output["attention_mask"] == [1, 1, 1, 1, 1]
    assert output["labels"] == [-100, 7, -100, 8, -100]


def test_truncation_keeps_special_tokens_and_ignores_truncated_words():
    output = tokenize_and_align_labels(
        tokens=["São", "Paulo"],
        ner_tags=[7, 8],
        tokenizer=FakeTokenizer(),
        num_labels=13,
        max_length=4,
    )

    assert output["input_ids"] == [2, 10, 10, 3]
    assert output["labels"] == [-100, 7, -100, -100]


def test_rejects_invalid_label_ids():
    with pytest.raises(ValueError, match="outside the range"):
        tokenize_and_align_labels(
            tokens=["São"],
            ner_tags=[13],
            tokenizer=FakeTokenizer(),
            num_labels=13,
        )


def test_drops_token_type_ids_for_modernbert():
    output = tokenize_and_align_labels(
        tokens=["São", "Paulo"],
        ner_tags=[7, 8],
        tokenizer=FakeTokenizerWithTokenTypeIds(),
        num_labels=13,
    )

    assert "token_type_ids" not in output


def test_core_processor_supports_custom_label_names_and_columns():
    dataset = DatasetDict(
        {
            "dev": Dataset.from_dict(
                {
                    "words": [["São", "Paulo"]],
                    "tags": [[1, 0]],
                }
            )
        }
    )

    processed = preprocess_dataset(
        dataset,
        FakeTokenizer(),
        num_labels=2,
        tokens_column="words",
        labels_column="tags",
    )

    assert processed["dev"].column_names == [
        "input_ids",
        "attention_mask",
        "labels",
    ]
    assert processed["dev"][0]["labels"] == [-100, 1, -100, 0, -100]


def test_preprocess_lener_dataset_returns_model_ready_columns():
    rows = {
        "id": ["0"],
        "tokens": [["São", "Paulo"]],
        "ner_tags": [[7, 8]],
    }
    dataset = DatasetDict(
        {
            split: Dataset.from_dict(rows)
            for split in ("train", "validation", "test")
        }
    )

    processed = preprocess_lener_dataset(dataset, FakeTokenizer())

    assert processed["train"].column_names == [
        "input_ids",
        "attention_mask",
        "labels",
    ]
    assert processed["train"][0]["labels"] == [-100, 7, -100, 8, -100]
