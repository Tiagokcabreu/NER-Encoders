from __future__ import annotations

import torch
from transformers import AutoTokenizer

from src.model import MODEL_ID, create_lener_token_classifier
from src.preprocessing import tokenize_and_align_labels


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = create_lener_token_classifier()
    model.eval()

    encoded = tokenize_and_align_labels(
        tokens=["São", "Paulo"],
        ner_tags=[7, 8],
        tokenizer=tokenizer,
        num_labels=13,
        max_length=1024,
    )
    model_inputs = {
        key: torch.tensor([value], dtype=torch.long)
        for key, value in encoded.items()
    }

    with torch.inference_mode():
        outputs = model(**model_inputs)

    print(f"Model: {type(model).__name__}")
    print(f"Labels: {model.config.num_labels}")
    print(f"Logits shape: {tuple(outputs.logits.shape)}")


if __name__ == "__main__":
    main()
