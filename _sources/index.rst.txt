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
examples: ``examples/ner/prompt.yaml`` and ``examples/textcat/prompt.yaml``.

Project layout
--------------

Keep everything for one model in one folder (the examples use this layout):

.. code-block:: text

   my-project/
     llm.yaml          # LLM settings
     prompt.yaml       # task, labels, domain, ...
     train.cfg         # optional spaCy training config
     data/             # data.spacy, clean.spacy, splits/{train,dev,test}.spacy
     reports/          # validation reports
     model/            # training output

The task (``ner`` or ``textcat``) is set once, in ``prompt.yaml``. ``generate`` reads it from there; the
other commands detect it from the data.

Usage
-----

**1. Generate** training data. The rendered prompts of one sample are saved next to the output for review.

.. code-block:: bash

   spacylize generate \
     --llm-config-path examples/ner/llm.yaml \
     --prompt-config-path examples/ner/prompt.yaml \
     --n-samples 100 \
     --output-path examples/ner/data/data.spacy \
     --topic-check \
     --append

Optional: ``--n-samples`` (default 10), ``--output-path`` (default ``data/output.spacy``), ``--topic-check``
(scores each sample against the domain; needs ``ollama pull nimble``), ``--append`` (adds to an existing
file; by default it is overwritten after asking).

**2. Validate** the data. This writes a JSON report, a PNG and an HTML report: charts, entity values,
the issues found (duplicates, off-topic texts, label conflicts, unknown labels, leftover markup) and a
list of all documents to filter and select for removal.

.. code-block:: bash

   spacylize validate \
     --dataset examples/ner/data/data.spacy \
     --output-folder examples/ner/reports \
     --prompt-config examples/ner/prompt.yaml \
     --open

Optional: ``--prompt-config`` (flags labels that are not configured), ``--open`` (opens the report in the
browser).

**3. Clean**: remove the documents selected in the report (the report shows this command).

.. code-block:: bash

   spacylize clean \
     --dataset examples/ner/data/data.spacy \
     --remove 3,7,12 \
     --output examples/ner/data/clean.spacy

Optional: ``--output`` (writes a new file; by default the dataset is overwritten after asking).

The numbers refer to the validated dataset, so run ``validate`` again before selecting more.

**4. Split**: shuffle the dataset and split it into named sets.

.. code-block:: bash

   spacylize split \
     --input examples/ner/data/clean.spacy \
     --output-folder examples/ner/data/splits \
     --split train=0.8 --split dev=0.1 --split test=0.1 \
     --seed 42

Each ``--split NAME=FRACTION`` writes ``<output-folder>/<NAME>.spacy``; use as many as you need, the
fractions must sum to 1. Default: ``train=0.8``, ``dev=0.2``.

**5. Train** a spaCy pipeline with spaCy's own trainer. The dev set picks the best model.

.. code-block:: bash

   spacylize train \
     --train examples/ner/data/splits/train.spacy \
     --dev examples/ner/data/splits/dev.spacy \
     --output examples/ner/model

The output folder holds ``model-best/`` and ``model-last/``, the full spaCy config used (``config.cfg``) and
a run record (``run.json``: versions, data hashes, scores). To rerun a training or tune it, edit the config
and pass it back with ``--config examples/ner/model/config.cfg``; the seed is in the config.

Optional: ``--config`` (a spaCy training config; by default one is generated for the task),
``--base-model`` (fine-tune a spaCy model, e.g. ``en_core_web_sm``, or a model folder; if the model is not
installed, spacylize offers to download it; it keeps its own labels), ``--gpu-id`` (default -1, the CPU).

**6. Evaluate** the model on the test set, which training has not seen. This prints precision, recall and
F1 per label and overall, and writes them to ``<output-folder>/<data>_eval.json``.

.. code-block:: bash

   spacylize evaluate \
     --model examples/ner/model/model-best \
     --data examples/ner/data/splits/test.spacy \
     --output-folder examples/ner/reports

Optional: ``--output-folder`` (default ``reports``).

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
