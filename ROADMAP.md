# Spacylize Roadmap

Spacylize distills the capabilities of large language models into compact, efficient spaCy models:
an LLM generates annotated training data, spacylize validates it, and a small standard spaCy
pipeline is trained on it.

**Guiding principles**

- **Local first** – local models (e.g. Ollama) are a first-class citizen, API-based providers are supported too.
- **Small footprint** – reuse what spaCy already provides wherever possible.
- **Simple CLI** – every step of the workflow is a single `spacylize` command.
- **Python API** – every CLI step is also available as a public function, so the full workflow can be scripted with spacylize as a library.

**Legend:** ✅ done · 🚧 in progress / partial · 📋 planned

---

## Phase 1 — Data Creation & Validation

- ✅ LLM client for API-based providers (OpenAI, Anthropic, …) with YAML config
- ✅ Local models (Ollama) as the default: `gemma4` with thinking off, tested end to end and documented
- ✅ Structured prompt templates; rendered prompts saved for review
- ✅ Training data generation for NER and text classification
- ✅ Sample diversity: vary the prompt for each sample
- ✅ Validation report (JSON and PNG): document length and label distribution
- ✅ Interactive validation report: issue overview, entity values, filterable list of all documents
- ✅ Topic check against the configured domain (local `nimble` decision model)
- ✅ Browse generated samples (in the validation report)
- ✅ Dataset cleaning: remove samples based on validator findings (duplicates, off-topic, etc.)

## Phase 2 — Training, Evaluation & Iteration

- ✅ Train/dev/test split (any number of named sets)
- ✅ Training interface, with saved hyperparameters so runs can be reproduced
- ✅ Evaluation with per-label metrics
- ✅ Feedback loop: evaluation on a reference set points to weak labels and their errors, to improve the prompt config
- ✅ Annotate provided texts with an LLM, e.g. real texts for a reference set; datasets as editable text files
- ✅ Reference set of realistic texts for the NER example (labelled, checked by hand)
- 📋 Documentation for the CLI and the Python library, with a realistic end-to-end example
- 📋 Release on PyPI
