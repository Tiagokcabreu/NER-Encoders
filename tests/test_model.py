from unittest.mock import patch

import pytest

from src.model import create_lener_token_classifier, create_token_classifier


def test_create_token_classifier_passes_generic_label_mapping():
    labels = ["O", "B-CUSTOM", "I-CUSTOM"]

    with patch("src.model.AutoModelForTokenClassification") as model_class:
        create_token_classifier("example/model", labels)

    model_class.from_pretrained.assert_called_once_with(
        "example/model",
        num_labels=3,
        label2id={"O": 0, "B-CUSTOM": 1, "I-CUSTOM": 2},
        id2label={0: "O", 1: "B-CUSTOM", 2: "I-CUSTOM"},
    )


def test_create_lener_token_classifier_uses_lener_mapping():
    with patch("src.model.AutoModelForTokenClassification") as model_class:
        create_lener_token_classifier("example/model")

    call_kwargs = model_class.from_pretrained.call_args.kwargs
    assert call_kwargs["num_labels"] == 13
    assert call_kwargs["label2id"]["B-JURISPRUDENCIA"] == 11
    assert call_kwargs["id2label"][12] == "I-JURISPRUDENCIA"


@pytest.mark.parametrize(
    "labels",
    [
        [],
        ["O", ""],
        ["O", "O"],
    ],
)
def test_create_token_classifier_rejects_invalid_labels(labels):
    with pytest.raises(ValueError):
        create_token_classifier("example/model", labels)
