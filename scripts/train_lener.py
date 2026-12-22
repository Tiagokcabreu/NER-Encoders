from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer, TrainingArguments

from src.dataset import LENER_LABELS
from src.model import MODEL_ID, create_lener_token_classifier
from src.training import create_token_classifier_trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune BERTomelo on processed LeNER-BR."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/lener_bertomelo"),
    )
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--num-train-epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_from_disk(str(args.dataset_dir))
    if "token_type_ids" in dataset["train"].column_names:
        dataset = dataset.remove_columns("token_type_ids")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = create_lener_token_classifier()

    if args.max_train_samples is not None:
        dataset["train"] = dataset["train"].select(
            range(min(args.max_train_samples, len(dataset["train"])))
        )
    if args.max_eval_samples is not None:
        dataset["validation"] = dataset["validation"].select(
            range(min(args.max_eval_samples, len(dataset["validation"])))
        )

    smoke_test = args.max_steps > 0
    training_arguments = TrainingArguments(
        output_dir=str(args.output_dir),
        eval_strategy="steps" if smoke_test else "epoch",
        save_strategy="steps" if smoke_test else "epoch",
        eval_steps=1 if smoke_test else None,
        save_steps=1 if smoke_test else None,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        seed=args.seed,
        fp16=args.fp16,
        report_to=[],
        save_total_limit=2,
    )

    trainer = create_token_classifier_trainer(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        label_names=LENER_LABELS,
        training_arguments=training_arguments,
    )
    trainer.train()
    validation_metrics = trainer.evaluate()
    print("Validation metrics:", validation_metrics)

    if args.evaluate_test:
        test_metrics = trainer.evaluate(dataset["test"], metric_key_prefix="test")
        print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()
