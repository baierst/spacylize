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

The examples generate training data with the local model ``gemma4`` via `Ollama <https://ollama.com>`_: start
Ollama (the app, or ``ollama serve``) and run ``ollama pull gemma4``. Each LLM task has its own config, so
you can use different models: ``llm_generate.yaml`` for ``generate`` and ``llm_annotate.yaml`` for ``annotate``
(the NER example uses OpenAI there). For a cloud model, set its API key (e.g. ``OPENAI_API_KEY``) in your
environment or a ``.env`` file.

.. code-block:: yaml

   # llm_generate.yaml
   model: ollama_chat/gemma4  # any Ollama model: ollama_chat/<name>; or e.g. gpt-6.1-terra
   api_base: http://localhost:11434
   max_tokens: 1024           # optional, default: 1024
   think: false               # optional; false makes gemma4 much faster
   topic_model: ollama/nimble # optional, model for generate --topic-check

For transformer models (``train --transformer``): ``uv sync --extra transformers`` (or
``pip install 'spacylize[transformers]'``), which adds PyTorch.

For development: ``uv sync --group dev``, then ``uv run ruff format --check .``, ``uv run ruff check .``, ``uv run mypy`` and ``uv run pytest``.

Prompt configuration
--------------------

A ``prompt.yaml`` describes the task and its labels, and what to generate; templates turn it into the
prompts. The prompt is rendered for every sample, so samples vary. NER example:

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
   language: "en"    # optional, default: "en"
   temperature: 0.7  # optional, default: provider default
   constraints:      # optional
     - "Use real, existing brands and model names"
   examples:         # optional, few-shot examples
     - text: "The [Sony](BRAND) [WH-1000XM5](MODEL) in [Black](COLOR)."

Every mention of a label is annotated, also of labels a sample was not asked to mention. Clear label
descriptions and varied domains, tones and examples matter most for a model that works on real texts.

For text classification, use ``task: textcat`` and ``categories`` (each with ``name`` and ``description``, at least
2) instead of ``entities``; samples rotate through the categories, so the dataset is balanced. Full examples:
``examples/ner/prompt.yaml`` and ``examples/textcat/prompt.yaml``.

Data files
----------

Every command reads and writes spaCy's binary format (``.spacy``) or a text file (``.txt``) with one document
per line, to read and correct by hand. Lines starting with ``#`` are comments.

.. code-block:: text

   # NER: inline annotations
   The [Sony](BRAND) [WH-1000XM5](MODEL) in [Black](COLOR).
   # textcat: the text and its category, separated by a tab
   A fast laptop with 16GB RAM.	Electronics

The file suffix decides the format, so you can mix them (e.g. ``clean --dataset data.spacy --output clean.txt``).
Use ``.spacy`` for generated data and ``.txt`` for data you check by hand: a ``.txt`` line holds no line breaks and
only the top category, so multi-line texts and multi-label data need ``.spacy``.

So you can use your own annotated data anywhere: for the reference set only, or also for dev and train.

Project layout
--------------

Keep everything for one model in one folder (the examples use this layout):

.. code-block:: text

   my-project/
     llm_generate.yaml # LLM for generate
     llm_annotate.yaml # LLM for annotate
     prompt.yaml       # task, labels, domain, ...
     reference.txt     # real texts, annotated and checked: the reference set to evaluate on
     train.cfg         # optional spaCy training config
     data/             # data.spacy, clean.spacy, splits/{train,dev}.spacy
     reports/          # validation and evaluation reports
     model/            # training output

The task (``ner`` or ``textcat``) is set once, in ``prompt.yaml``. ``generate`` and ``annotate`` read it from there;
the other commands detect it from the data.

Usage
-----

The model is trained on generated data and evaluated on a **reference set**: real texts that were not
generated. Generated dev and test data come from the same LLM as the training data, so they hide whether the
model works on real texts; in the NER example, a model scored 0.78 F1 on its generated dev data but 0.27 on
real listings.

**1. Reference set**: collect real texts (50-100 are enough, one per line), let an LLM annotate them, and
check and correct the result by hand. Never train on it.

.. code-block:: bash

   spacylize annotate \
     --input examples/ner/reference_texts.txt \
     --llm-config-path examples/ner/llm_annotate.yaml \
     --prompt-config-path examples/ner/prompt.yaml \
     --output-path examples/ner/data/reference.txt

Texts the LLM changed, or could not label, are marked with a ``# CHECK`` comment. A strong model, ideally
another one than for ``generate``, gives the best start. The NER example comes with a checked reference set,
``examples/ner/reference.txt``, so you can skip this step there.

**2. Generate** training data. The rendered prompts of one sample are saved next to the output for review.

.. code-block:: bash

   spacylize generate \
     --llm-config-path examples/ner/llm_generate.yaml \
     --prompt-config-path examples/ner/prompt.yaml \
     --n-samples 200 \
     --output-path examples/ner/data/data.spacy \
     --topic-check

Optional: ``--n-samples`` (default 10), ``--output-path`` (default ``data/output.spacy``, or a ``.txt`` file),
``--topic-check`` (scores each sample against the domain; needs ``ollama pull nimble``), ``--append`` (adds to an
existing file; by default it is overwritten after asking). The samples are saved every 10 samples, so a
stopped run keeps them.

**3. Validate** the data. This writes a JSON report, a PNG and an HTML report: charts, entity values,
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

Each ``--split NAME=FRACTION`` writes ``<output-folder>/<NAME>.spacy`` (``.txt`` for a ``.txt`` input); use as many
as you need, the fractions must sum to 1. Default: ``train=0.8``, ``dev=0.2``. The reference set replaces a
generated test set.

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
installed, spacylize offers to download it; it keeps its own labels), ``--transformer`` (train a
transformer model, roberta-base; needs the ``transformers`` extra, see Installation), ``--gpu-id`` (default -1,
the CPU; with ``--transformer``, a GPU is used if available, also Apple Silicon).

Which model to train: a transformer is by far the most accurate on real texts, but training takes minutes to
an hour on a GPU and much longer without one. Without a GPU, fine-tune ``en_core_web_lg`` (word vectors) or,
for the fastest training, ``en_core_web_sm``. In the NER example (200 generated samples), the reference F1 was
0.72 with ``en_core_web_sm``, 0.75 with ``en_core_web_lg`` and 0.83 with ``--transformer``.

**7. Evaluate** the model on the reference set. This prints precision, recall, F1 and the number of examples
per label and overall, the errors per label (NER: missed, wrong boundaries, wrong label, spurious) and the weak
labels, and writes them to ``<output-folder>/<data>_eval.json``.

.. code-block:: bash

   spacylize evaluate \
     --model examples/ner/model/model-best \
     --data examples/ner/reference.txt \
     --output-folder examples/ner/reports

Optional: ``--output-folder`` (default ``reports``).

**8. Improve**: a weak label (at least 10 examples, F1 at least 0.1 below overall) usually needs a clearer
description or better examples in ``prompt.yaml``, not just more data. The errors show what to fix, e.g.
wrong boundaries of MODEL: say what belongs to a model name and add an example in that format. Then
generate more data (``--append`` to the train split), train and evaluate again. Stop when the reference F1
stops improving; with a small reference set, do only a few rounds, so the model is not tuned to it.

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
   api/annotator
   api/data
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
