Spacylize Documentation
=======================

Spacylize distills large language models into compact spaCy models: an LLM generates annotated training
data, spacylize validates and cleans it, and a small spaCy pipeline is trained on it.

Installation
------------

Requires Python 3.10+ and `uv <https://docs.astral.sh/uv/>`_.

.. code-block:: bash

   uv sync
   source .venv/bin/activate
   spacylize --help

The examples use the local model ``gemma4`` via `Ollama <https://ollama.com>`_: start Ollama (the app, or
``ollama serve``) and run ``ollama pull gemma4``. To use a cloud model instead, comment out the Ollama
block in ``llm.yaml``, uncomment a cloud model and set its API key (e.g. ``ANTHROPIC_API_KEY``) in your environment or
a ``.env`` file.

.. code-block:: yaml

   # llm.yaml
   model: ollama_chat/gemma4  # any Ollama model: ollama_chat/<name>
   api_base: http://localhost:11434
   max_tokens: 1024           # optional, default: 1024
   think: false               # optional; false makes gemma4 much faster

For development: ``uv sync --group dev``, then ``uv run ruff format --check .``, ``uv run ruff check .``, ``uv run mypy`` and ``uv run pytest``.

Prompt configuration
--------------------

A ``prompt.yaml`` describes what to generate; templates turn it into the prompts. The prompt is rendered for
every sample, so samples vary. NER example:

.. code-block:: yaml

   task: ner
   entities: [PRODUCT_TYPE, BRAND, MODEL, COLOR]
   min_entities: 1   # optional, default: 1 (random subset per sample)
   domain: "tech product descriptions"
   tone:             # text or list (one picked per sample)
     - "professional marketing copy"
     - "concise and factual"
   length: "2-3 sentences"
   language: "en"    # optional, default: "en"
   temperature: 0.7  # optional, default: provider default
   constraints:      # optional
     - "Use realistic, coherent values"
   examples:         # optional, few-shot examples
     - text: "The [iPhone 15](MODEL) by [Apple](BRAND) in [Black](COLOR)."

For text classification, use ``task: textcat`` and ``categories`` (each with ``name`` and ``description``, at
least 2) instead of ``entities``; samples rotate through the categories, so the dataset is balanced. Full
examples: ``examples/ner/input/prompt.yaml`` and ``examples/textcat/input/prompt.yaml``.

Usage
-----

**1. Generate** training data. The rendered prompts of one sample are saved next to the output for review.

.. code-block:: bash

   spacylize generate \
     --llm-config-path examples/ner/input/llm.yaml \
     --prompt-config-path examples/ner/input/prompt.yaml \
     --task ner \
     --n-samples 100 \
     --output-path examples/ner/output/data.spacy \
     --topic-check \
     --append

Optional: ``--n-samples`` (default 10), ``--output-path`` (default ``data/output.spacy``),
``--topic-check`` (scores each sample against the domain; needs ``ollama pull nimble``), ``--append``
(adds to an existing file; by default it is overwritten after asking).

**2. Validate** the data. This writes a JSON report, a PNG and an HTML report: charts, entity values,
the issues found (duplicates, off-topic texts, label conflicts, unknown labels, leftover markup) and a
list of all documents to filter and select for removal.

.. code-block:: bash

   spacylize validate \
     --dataset examples/ner/output/data.spacy \
     --output-folder examples/ner/output \
     --prompt-config examples/ner/input/prompt.yaml \
     --task ner \
     --open

Optional: ``--prompt-config`` (flags labels that are not configured), ``--task`` (default: from the
prompt config, or detected), ``--open`` (opens the report in the browser).

**3. Clean**: remove the documents selected in the report (the report shows this command).

.. code-block:: bash

   spacylize clean \
     --dataset examples/ner/output/data.spacy \
     --remove 3,7,12 \
     --output examples/ner/output/clean.spacy

Optional: ``--output`` (writes a new file; by default the dataset is overwritten after asking).

The numbers refer to the validated dataset, so run ``validate`` again before selecting more.

**4. Split**: shuffle the dataset and split it into named sets.

.. code-block:: bash

   spacylize split \
     --input examples/ner/output/clean.spacy \
     --output-folder examples/ner/output/splits \
     --split train=0.8 --split dev=0.1 --split test=0.1 \
     --seed 42

Each ``--split NAME=FRACTION`` writes ``<output-folder>/<NAME>.spacy``; use as many as you need, the
fractions must sum to 1. Default: ``train=0.8``, ``dev=0.2``.

**5. Train and evaluate** (planned, not implemented yet):

.. code-block:: bash

   spacylize train \
     --train-data examples/ner/output/splits/train.spacy \
     --base-model en_core_web_sm \
     --output-model examples/ner/output/model \
     --n-iter 100 \
     --dropout 0.3

   spacylize evaluate \
     --model examples/ner/output/model \
     --data examples/ner/output/splits/test.spacy

More examples
-------------

- `NER: product attributes from e-commerce descriptions <https://github.com/baierst/spacylize/tree/main/examples/ner>`_
- `Text classification: product categories <https://github.com/baierst/spacylize/tree/main/examples/textcat>`_

API Reference
=============

.. toctree::
   :maxdepth: 2
   :caption: API Modules

   api/cli
   api/generator
   api/validator
   api/cleaner
   api/analysis
   api/dashboard
   api/llm
   api/llm_config
   api/prompt_config
   api/splitter
   api/trainer
   api/evaluator
