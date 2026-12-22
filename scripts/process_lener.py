from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from src.dataset import load_lener_br, summarize_dataset
from src.preprocessing import preprocess_lener_dataset


MODEL_ID = "unb-labia/BERTomelo-ModernBERT-Large-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load, validate, and tokenize LeNER-BR for BERTomelo."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/lener_br_processed"),
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--num-proc", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_lener_br()

    for split, summary in summarize_dataset(dataset).items():
        print(
            f"{split}: {summary.num_examples} examples, "
            f"{summary.num_words} words, {summary.num_entities} entities"
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    processed = preprocess_lener_dataset(
        dataset,
        tokenizer,
        max_length=args.max_length,
        num_proc=args.num_proc,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    processed.save_to_disk(str(args.output_dir))
    print(f"Saved processed dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
