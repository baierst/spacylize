# E-commerce Product NER Example

This example demonstrates how to use spacylize to generate training data for Named Entity Recognition (NER) to extract product attributes from e-commerce product descriptions.

## Entity Types

This example extracts the following entities:
- **PRODUCT_TYPE**: Type of product (e.g., Smartphone, Laptop, Smartwatch)
- **BRAND**: Brand name (e.g., Apple, Samsung, Google)
- **MODEL**: Product model (e.g., iPhone 15, Galaxy S24)
- **COLOR**: Product color (e.g., Space Gray, Midnight Blue)
- **STORAGE_CAPACITY**: Storage size (e.g., 256GB, 1TB)
- **SIZE**: Product dimensions (e.g., 6.1 inches, 14-inch)
- **MATERIAL**: Product material (e.g., Aluminum, Titanium)

## Prerequisites

- Ollama running with `gemma4` pulled (`ollama pull gemma4`), see the main README
- For `--topic-check`: `ollama pull nimble`
- Alternatively, switch `llm.yaml` to a cloud model (e.g. Anthropic with `ANTHROPIC_API_KEY`)

## Generate, validate, clean, split and train

See the [main README](../../README.md#usage) for all options and their defaults.

```bash
spacylize generate \
  --llm-config-path examples/ner/llm.yaml \
  --prompt-config-path examples/ner/prompt.yaml \
  --n-samples 100 \
  --output-path examples/ner/data/data.spacy \
  --topic-check \
  --append
```

```bash
spacylize validate \
  --dataset examples/ner/data/data.spacy \
  --output-folder examples/ner/reports \
  --prompt-config examples/ner/prompt.yaml \
  --open
```

The HTML report (`examples/ner/reports/data_report.html`) shows the issues found and all documents. Select the
ones to remove and copy the `spacylize clean` command at the bottom of the report, e.g.:

```bash
spacylize clean \
  --dataset examples/ner/data/data.spacy \
  --remove 3,7,12 \
  --output examples/ner/data/clean.spacy
```

Split the cleaned data and train a model; `examples/ner/model/` then holds the model, its `config.cfg` and
`run.json`:

```bash
spacylize split \
  --input examples/ner/data/clean.spacy \
  --output-folder examples/ner/data/splits \
  --split train=0.8 --split dev=0.1 --split test=0.1

spacylize train \
  --train examples/ner/data/splits/train.spacy \
  --dev examples/ner/data/splits/dev.spacy \
  --output examples/ner/model \
  --base-model en_core_web_sm

spacylize evaluate \
  --model examples/ner/model/model-best \
  --data examples/ner/data/splits/test.spacy \
  --output-folder examples/ner/reports
```

`--base-model en_core_web_sm` fine-tunes spaCy's small English pipeline (spacylize offers to download it);
leave it out to train a new pipeline from scratch.

## Expected Output Format

Each sample asks for a random subset of the entity types and uses this inline annotation format:

```
The new [iPhone 15 Pro](MODEL) by [Apple](BRAND) features a stunning [6.7 inch](SIZE) display
and comes in [Deep Purple](COLOR).
```

The parser extracts entities and their positions to create SpaCy training data with character-level span annotations.
