# Python API Example

[`train_ner.py`](train_ner.py) runs the [NER example](../ner/README.md) with spacylize's Python API
instead of the CLI: generate, validate, clean, split, train and evaluate in one script. It uses
the configs and the reference set in `examples/ner`.

```bash
python examples/python_api/train_ner.py                 # 200 samples
python examples/python_api/train_ner.py --n-samples 20  # quick try
```

Prerequisites as for the [NER example](../ner/README.md#prerequisites) (Ollama with `gemma4` and `nimble`).
The data, reports and model are written to `examples/python_api/`.

Each step is a class: configure it when creating it, then call `run()`, which returns the files it wrote.
Results are available on the object afterwards, e.g. `cleaner.removed` or `evaluator.weak_labels`:

```python
from pathlib import Path

from spacylize import DataGenerator, DataValidator, ModelEvaluator

project = Path("my-project")
data = DataGenerator(
    project / "llm.yaml",
    project / "prompt.yaml",
    n_samples=200,
    output_path=project / "data.spacy",
).run()
reports = DataValidator(
    data, project / "reports", project / "prompt.yaml"
).run()  # json, png, html
...
evaluator = ModelEvaluator(model_path, project / "reference.spacy", project / "reports")
evaluator.run()
print(evaluator.scores, evaluator.errors, evaluator.weak_labels)
```

Instead of selecting documents in the HTML report, the script removes every document with an issue:
`validator.documents_with_issues()` returns their numbers for `DataCleaner`. To remove only some issues,
pass them, e.g. `validator.documents_with_issues({"duplicate", "off-topic"})`.
