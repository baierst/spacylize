Spacylize Documentation
=======================

Spacylize distills large language models into compact spaCy models: an LLM generates annotated training
data, spacylize validates and cleans it, and a small spaCy pipeline is trained on it.

Installation
------------

Requires Python 3.10+.

.. code-block:: bash

   pip install spacylize
   spacylize --help

For transformer models (``train --transformer``), install the extra, which adds PyTorch:
``pip install "spacylize[transformers]"``.

The examples are in the `GitHub repository <https://github.com/baierst/spacylize/tree/main/examples>`_; clone it
to run them. The examples use the local model ``gemma4`` via `Ollama <https://ollama.com>`_: start Ollama (the app, or
``ollama serve``) and run ``ollama pull gemma4``. To use a cloud model instead, comment out the Ollama
block in ``llm.yaml``, uncomment a cloud model and set its API key (e.g. ``ANTHROPIC_API_KEY``) in your environment or
a ``.env`` file.

.. code-block:: yaml

   # llm.yaml
   model: ollama_chat/gemma4  # any Ollama model: ollama_chat/<name>
   api_base: http://localhost:11434
   max_tokens: 1024           # optional, default: 1024
   think: false               # optional; false makes gemma4 much faster

For development, clone the repository and run ``uv sync --group dev``, then ``uv run ruff format --check .``, ``uv run ruff check .``, ``uv run mypy`` and ``uv run pytest``.

Prompt configuration
--------------------

A ``prompt.yaml`` describes the task and its labels, and what to generate; templates turn it into the
prompts. The prompt is rendered for every sample, so samples vary. Only English is supported for
now. NER example:

.. code-block:: yaml

   task: ner
   entities:         # a name, or a name with a description (what it covers, and what not)
     - name: BRAND
       description: "the manufacturer, e.g. Sony; never includes the model name"
     - name: MODEL
       description: "the model name without the brand, e.g. WH-1000XM5"
     - COLOR
   min_entities: 1   # optional, default: 1 (each sample mentions a random subset)
   domain:           # text or list (one picked per sample), also for tone and length
     - "smartphone listings in an online shop"
     - "headphone product descriptions"
   tone: "concise and factual"
   length: "2-3 sentences"
   temperature: 0.7  # optional, default: provider default
   constraints:      # optional
     - "Use real, existing brands and model names"
   examples:         # optional, few-shot examples
     - text: "The [Sony](BRAND) [WH-1000XM5](MODEL) in [Black](COLOR)."

For text classification, use ``task: textcat`` and ``categories`` (each with ``name`` and ``description``, at least
2) instead of ``entities``; samples rotate through the categories, so the dataset is balanced. Full examples:
``examples/ner/prompt.yaml`` and ``examples/textcat/prompt.yaml``.

Project layout
--------------

Keep everything for one model in one folder (the examples use this layout):

.. code-block:: text

   my-project/
     llm.yaml          # LLM settings
     prompt.yaml       # task, labels, domain, ...
     reference.spacy   # realistic texts to evaluate on
     train.cfg         # optional spaCy training config
     data/             # data.spacy, clean.spacy, splits/{train,dev}.spacy
     reports/          # validation and evaluation reports
     model/            # training output

The task (``ner`` or ``textcat``) is set once, in ``prompt.yaml``. ``generate`` and ``annotate`` read it from
there; the other commands detect it from the data.

Usage
-----

The model is trained on generated data and evaluated on a **reference set** of realistic texts:
generated test data comes from the same LLM as the training data and hides how the model does on
realistic texts.

**1. Reference set**: annotate 50-100 realistic texts and save them as a ``.spacy`` file. Never train on it.
The NER example comes with one, ``examples/ner/reference.spacy``. To let an LLM do the labelling, put the
texts in a ``.txt`` file, one per line:

.. code-block:: bash

   spacylize annotate \
     --input my_texts.txt \
     --llm-config-path examples/ner/llm.yaml \
     --prompt-config-path examples/ner/prompt.yaml \
     --output-path my_reference.spacy

Texts the LLM could not annotate are skipped and listed. Check the labels with ``validate`` and remove wrong
documents with ``clean``. Ideally use a stronger model than for ``generate``.

Optional: ``--output-path`` (default ``data/annotated.spacy``).

**2. Generate** training data. The rendered prompts of one sample are saved next to the output for review.

.. code-block:: bash

   spacylize generate \
     --llm-config-path examples/ner/llm.yaml \
     --prompt-config-path examples/ner/prompt.yaml \
     --n-samples 200 \
     --output-path examples/ner/data/data.spacy \
     --topic-check

Optional: ``--n-samples`` (default 10), ``--output-path`` (default ``data/output.spacy``), ``--topic-check``
(scores each sample against the domain; needs ``ollama pull nimble``), ``--append`` (adds to an existing
file; by default it is overwritten after asking).

**3. Validate** the data. This writes a JSON report, a PNG and an HTML report: charts, entity values,
the issues found (duplicates, off-topic texts, label conflicts, unknown labels, leftover markup, too short
or too long texts) and a
list of all documents to filter and select for removal.

.. code-block:: bash

   spacylize validate \
     --dataset examples/ner/data/data.spacy \
     --output-folder examples/ner/reports \
     --prompt-config examples/ner/prompt.yaml \
     --open

Optional: ``--prompt-config`` (flags labels that are not configured and texts that do not have the configured
``length``, given in sentences, paragraphs or words), ``--open`` (opens the report in the
browser).

**4. Clean**: remove the documents selected in the report (the report shows this command).

.. code-block:: bash

   spacylize clean \
     --dataset examples/ner/data/data.spacy \
     --remove 3,7,12 \
     --output examples/ner/data/clean.spacy

Optional: ``--output`` (writes a new file; by default the dataset is overwritten after asking).

The numbers refer to the validated dataset, so run ``validate`` again before selecting more.

**5. Split**: shuffle the dataset and split it into named sets.

.. code-block:: bash

   spacylize split \
     --input examples/ner/data/clean.spacy \
     --output-folder examples/ner/data/splits \
     --split train=0.8 --split dev=0.2 \
     --seed 42

Each ``--split NAME=FRACTION`` writes ``<output-folder>/<NAME>.spacy``; use as many as you need, the
fractions must sum to 1. Default: ``train=0.8``, ``dev=0.2``.

**6. Train** a spaCy pipeline with spaCy's own trainer. The dev set picks the best model.

.. code-block:: bash

   spacylize train \
     --train examples/ner/data/splits/train.spacy \
     --dev examples/ner/data/splits/dev.spacy \
     --output examples/ner/model \
     --base-model en_core_web_sm

The output folder holds ``model-best/`` and ``model-last/``, the full spaCy config used (``config.cfg``) and a
run record (``run.json``: versions, data hashes, scores). To rerun a training or tune it, edit the config
and pass it back with ``--config examples/ner/model/config.cfg``; the seed is in the config.

Optional: ``--config`` (a spaCy training config; by default one is generated for the task),
``--base-model`` (fine-tune a spaCy model, e.g. ``en_core_web_sm``, or a model folder; if the model is not
installed, spacylize offers to download it; it keeps its own labels), ``--transformer`` (roberta-base: more
accurate, much slower without a GPU; needs the ``transformers`` extra), ``--gpu-id`` (default -1, the CPU; with
``--transformer``, a GPU is used if available).

**7. Evaluate** the model on the reference set. This prints the scores and errors per label and the weak
labels, and writes them to ``<output-folder>/<data>_eval.json``.

.. code-block:: bash

   spacylize evaluate \
     --model examples/ner/model/model-best \
     --data examples/ner/reference.spacy \
     --output-folder examples/ner/reports

Optional: ``--output-folder`` (default ``reports``).

**8. Improve**: for a weak label, sharpen its description or add examples in ``prompt.yaml``; the errors
show what to fix. Then generate, train and evaluate again. Do only a few rounds, so the model is not tuned
to the reference set.

Python API
----------

Every command is a class you can use from Python. Configure it when creating it, call ``run()``, which returns
the files it wrote, and read the results from the object afterwards:

.. code-block:: python

   from pathlib import Path

   from spacylize import (
       DataCleaner,
       DataGenerator,
       DataSplitter,
       DataValidator,
       ModelEvaluator,
       ModelTrainer,
   )

   project = Path("my-project")
   prompt = project / "prompt.yaml"

   data = DataGenerator(
       project / "llm.yaml", prompt, 200, project / "data/data.spacy"
   ).run()

   validator = DataValidator(data, project / "reports", prompt)
   validator.run()
   clean = DataCleaner(
       data, validator.documents_with_issues(), project / "data/clean.spacy"
   ).run()

   splits = DataSplitter(clean, {"train": 0.8, "dev": 0.2}, project / "data/splits").run()
   model = ModelTrainer(splits["train"], splits["dev"], project / "model").run()

   evaluator = ModelEvaluator(model, project / "reference.spacy", project / "reports")
   evaluator.run()
   print(evaluator.weak_labels, evaluator.errors)

.. list-table::
   :header-rows: 1

   * - Class
     - ``run()`` returns
     - Results on the object
   * - ``DataGenerator``
     - the dataset
     -
   * - ``DataAnnotator``
     - the annotated dataset
     - ``skipped``
   * - ``DataValidator``
     - the reports (``json``, ``png``, ``html``)
     - ``issues``, ``documents_with_issues()``
   * - ``DataCleaner``
     - the cleaned dataset
     - ``removed``, ``total``
   * - ``DataSplitter``
     - a dataset per set name
     - ``counts``
   * - ``ModelTrainer``
     - the best model
     - ``scores``, ``main_score``, ``task``
   * - ``ModelEvaluator``
     - the report
     - ``scores``, ``support``, ``errors``, ``weak_labels``

``documents_with_issues()`` without arguments selects every document with an issue; pass issue names to select
only some, e.g. ``{"duplicate", "off-topic"}``. A complete script: `Python API example <https://github.com/baierst/spacylize/tree/main/examples/python_api>`_.

More examples
-------------

- `NER: product attributes from e-commerce descriptions <https://github.com/baierst/spacylize/tree/main/examples/ner>`_
- `Text classification: product categories <https://github.com/baierst/spacylize/tree/main/examples/textcat>`_
- `Python API: the NER example in one script <https://github.com/baierst/spacylize/tree/main/examples/python_api>`_

Model licenses
--------------

Spacylize is MIT licensed, but this does not cover the models you use with it. A model trained with spacylize
is built from the output of an LLM, and possibly from a spaCy base model or a transformer model. Before you
use or publish a trained model, check the licenses and terms of use of:

- the LLM that generated the training data: some model licenses and provider terms restrict what the output
  may be used for, e.g. training other models or commercial use
- the base model or transformer model you trained on, if any

You are responsible for complying with these terms.

Acknowledgements
----------------

This project was funded through the `NGI0 Commons Fund <https://nlnet.nl/commonsfund>`_, a fund established by
`NLnet <https://nlnet.nl>`_ with financial support from the European Commission's
`Next Generation Internet <https://ngi.eu>`_ programme, under the aegis of DG Communications Networks, Content
and Technology under grant agreement No 101092990.

API Reference
=============

.. toctree::
   :maxdepth: 2
   :caption: API Modules

   api/cli
   api/generator
   api/annotator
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
