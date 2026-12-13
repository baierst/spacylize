# Product Classification Example

This example demonstrates how to use spacylize to generate training data for classifying products into 3 categories: Electronics, Clothing, and Home_Goods.

## Categories

- **Electronics**: Tech devices, computers, phones, gadgets
- **Clothing**: Apparel, shoes, fashion, accessories
- **Home_Goods**: Furniture, kitchenware, decor, household items

## Prerequisites

- Ollama running with `gemma4` pulled (`ollama pull gemma4`), see the main README
- For `--topic-check`: `ollama pull nimble`
- Alternatively, switch `llm_generate.yaml` to a cloud model (e.g. Anthropic with `ANTHROPIC_API_KEY`)

## Generate, validate, clean, split and train

See the [main README](../../README.md#usage) for all options and their defaults.

```bash
spacylize generate \
  --llm-config-path examples/textcat/llm_generate.yaml \
  --prompt-config-path examples/textcat/prompt.yaml \
  --n-samples 100 \
  --output-path examples/textcat/data/data.spacy \
  --topic-check \
  --append
```

```bash
spacylize validate \
  --dataset examples/textcat/data/data.spacy \
  --output-folder examples/textcat/reports \
  --prompt-config examples/textcat/prompt.yaml \
  --open
```

The HTML report (`examples/textcat/reports/data_report.html`) shows the issues found and all documents. Select the
ones to remove and copy the `spacylize clean` command at the bottom of the report, e.g.:

```bash
spacylize clean \
  --dataset examples/textcat/data/data.spacy \
  --remove 3,7,12 \
  --output examples/textcat/data/clean.spacy
```

Split the cleaned data and train a model; `examples/textcat/model/` then holds the model, its `config.cfg` and
`run.json`:

```bash
spacylize split \
  --input examples/textcat/data/clean.spacy \
  --output-folder examples/textcat/data/splits \
  --split train=0.8 --split dev=0.1 --split test=0.1

spacylize train \
  --train examples/textcat/data/splits/train.spacy \
  --dev examples/textcat/data/splits/dev.spacy \
  --output examples/textcat/model

spacylize evaluate \
  --model examples/textcat/model/model-best \
  --data examples/textcat/data/splits/test.spacy \
  --output-folder examples/textcat/reports
```

## Expected Output Format

Each generated sample follows this delimiter-based format:

```
This stylish leather jacket features a modern slim fit design with
premium quality materials, perfect for both casual and formal occasions.

---
LABEL: Clothing
```

The parser extracts the category label and creates SpaCy training data with document-level category annotations (stored in `doc.cats`).
