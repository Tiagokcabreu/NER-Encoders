# BERTomelo NER dataset processing

This first implementation loads and validates LeNER-BR, then aligns its BIO labels
to the subword tokens produced by BERTomelo's tokenizer.

## Setup

Use Python 3.9 because this environment's current Python 3.14 is not supported
by the pinned processing dependencies.

```powershell
py -3.9 -m pip install -r requirements.txt
```

## Run the processing pipeline

```powershell
py -3.9 -m scripts.process_lener `
  --output-dir data/lener_br_processed `
  --max-length 1024
```

The script:

1. Loads `peluz/lener_br` using its legacy dataset script.
2. Removes the empty example emitted by the script's final-record handling.
3. Validates the train, validation, and test splits.
4. Reports dataset counts and sequence lengths.
5. Loads `unb-labia/BERTomelo-ModernBERT-Large-v1`'s fast tokenizer.
6. Truncates to 1,024 tokens and aligns labels to the first subtoken.
7. Saves `input_ids`, `attention_mask`, and `labels`.

The resulting `labels` use `-100` for special tokens and continuation subtokens,
so the later training loss ignores them.

## Tests

```powershell
py -3.9 -m pytest -q
```

## Model construction check

```powershell
py -3.9 -m scripts.check_model
```

This loads BERTomelo as `ModernBertForTokenClassification`, attaches the 13
LeNER-BR labels, and runs one forward pass with a processed Portuguese example.

## Google Colab notebook

Open [bertomelo_lener_finetuning.ipynb](notebooks/bertomelo_lener_finetuning.ipynb)
in Google Colab. It is self-contained and includes a one-step smoke test,
full LeNER-BR training, validation, test evaluation, and model saving.

For a reusable notebook that can be adapted to another model or word-level NER
dataset, open [generic_ner_finetuning.ipynb](notebooks/generic_ner_finetuning.ipynb).
Edit the configuration cell to choose the dataset source, split names, token and
label columns, label names, model checkpoint, sequence length, and training
parameters.

## Training smoke test

```powershell
py -3.9 -m scripts.train_lener `
  --dataset-dir data/lener_br_processed `
  --output-dir outputs/lener_smoke `
  --max-steps 1 `
  --max-train-samples 2 `
  --max-eval-samples 2 `
  --per-device-train-batch-size 1 `
  --per-device-eval-batch-size 1 `
  --gradient-accumulation-steps 1
```

The smoke test performs one training step and one validation pass. The full
pipeline uses validation entity-level F1 for checkpoint selection and restores
the best checkpoint after training.
