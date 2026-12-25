# Changelog

## Unreleased

- `annotate`: an LLM labels texts you provide (a `.txt` file, one per line), e.g. for a reference set

## 0.1.0

First release on PyPI.

- Install with `pip install spacylize`; transformer models with `pip install "spacylize[transformers]"`
- `spacylize --version`
- Python 3.13 is supported
- Acknowledgement of the funding through the NGI0 Commons Fund

## 0.0.2

Training, evaluation and iteration.

- `split`: shuffle and split a dataset into any number of named sets
- `train`: train or fine-tune a spaCy pipeline, with the config and a run record saved for reproducible runs
- `train --transformer`: transformer models (optional extra), trained on a GPU if available
- `evaluate`: scores, errors and weak labels per label on a reference set, to improve the prompt config
- Python API: every command is a class with a `run()` method; documented, with an example script
- `validate`: with `--prompt-config`, too short and too long texts are reported as issues, compared with the
  `length` in `prompt.yaml`
- NER example: a reference set of realistic texts, labelled and checked by hand
- Removed the `language` option of the prompt config: only English is supported

## 0.0.1

Data creation and validation.

- `generate`: annotated training data for NER and text classification from an LLM (local via Ollama, or a
  cloud model via LiteLLM), configured in `prompt.yaml`: labels with descriptions, domains, tones,
  constraints and few-shot examples
- Each sample gets a varied prompt, for more diverse data; the rendered prompts are saved for review
- `generate --topic-check`: scores each sample against the configured domain with a local model
- `validate`: JSON, PNG and HTML reports with charts, entity values and the issues found (duplicates,
  off-topic texts, label conflicts, unknown labels, leftover markup)
- `clean`: remove the documents selected in the report
- Examples: NER and text classification
