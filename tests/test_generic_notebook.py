import json
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value


NOTEBOOK_PATH = (
    Path(__file__).parents[1] / "notebooks" / "generic_ner_finetuning.ipynb"
)


def test_generic_notebook_data_helpers_run_on_tiny_dataset():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]

    for source in code_cells:
        executable_source = "\n".join(
            "pass" if line.lstrip().startswith("%") else line
            for line in source.splitlines()
        )
        compile(executable_source, str(NOTEBOOK_PATH), "exec")

    namespace = {}
    exec(code_cells[1], namespace)
    exec(code_cells[2], namespace)

    features = Features(
        {
            "tokens": Sequence(Value("string")),
            "ner_tags": Sequence(ClassLabel(names=["O", "B-X", "I-X"])),
        }
    )
    fake_dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "tokens": [["A", "B"], ["C", "D"], ["E", "F"], ["G", "H"]],
                    "ner_tags": [[0, 1], [1, 2], [0, 2], [2, 0]],
                },
                features=features,
            ),
            "test": Dataset.from_dict(
                {"tokens": [["I", "J"]], "ner_tags": [[0, 1]]},
                features=features,
            ),
        }
    )

    namespace.update(
        {
            "DATASET_SOURCE": "disk",
            "DATASET_ID": "fake",
            "DATASET_SPLITS": {
                "train": "train",
                "validation": "validation",
                "test": "test",
            },
            "FILTER_EMPTY_EXAMPLES": False,
            "VALIDATION_FRACTION": 0.5,
            "LABEL_NAMES": None,
            "load_from_disk": lambda _: fake_dataset,
        }
    )
    exec(code_cells[3], namespace)

    assert namespace["label_names"] == ("O", "B-X", "I-X")
    assert set(namespace["dataset"]) == {"train", "validation", "test"}
    assert len(namespace["dataset"]["train"]) == 2
    assert len(namespace["dataset"]["validation"]) == 2
    assert len(namespace["dataset"]["test"]) == 1
