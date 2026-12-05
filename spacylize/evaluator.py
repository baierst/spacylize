"""Model evaluation module.

Scores a trained spaCy pipeline on annotated data, overall and per label.
"""

import json
from pathlib import Path

import spacy
from spacy.tokens import DocBin
from spacy.training import Example

from spacylize.analysis import detect_task


class ModelEvaluator:
    """Evaluate a trained spaCy model on annotated data, e.g. the test split.

    Attributes:
        task: The detected task, 'ner' or 'textcat', filled by :meth:`run`.
        scores: Overall and per-label precision, recall and F1, filled by
            :meth:`run`.
    """

    def __init__(self, model_path: Path, data_path: Path, output_folder: Path) -> None:
        """Initialize the ModelEvaluator.

        Args:
            model_path: Path to the trained model, e.g. ``model/model-best``.
            data_path: Annotated data to evaluate on (.spacy).
            output_folder: Folder for the report ``<data>_eval.json``.
        """
        self.model_path = model_path
        self.data_path = data_path
        self.output_folder = output_folder
        self.task = ""
        self.scores: dict = {}

    def run(self) -> Path:
        """Evaluate the model and write the report.

        Returns:
            Path of the JSON report.
        """
        nlp = spacy.load(self.model_path)
        docs = list(DocBin().from_disk(self.data_path).get_docs(nlp.vocab))
        self.task = detect_task(docs)

        # The model gets the plain text, the annotated doc is the reference
        examples = [Example(nlp.make_doc(doc.text), doc) for doc in docs]
        scores = nlp.evaluate(examples)

        if self.task == "ner":
            overall = {k: scores[f"ents_{k}"] for k in "prf"}
            per_label = scores["ents_per_type"]
        else:
            overall = {k: scores[f"cats_macro_{k}"] for k in "prf"}
            per_label = scores["cats_f_per_type"]
        self.scores = {"overall": overall, "labels": per_label}

        report = {
            "model": str(self.model_path),
            "data": str(self.data_path),
            "docs": len(docs),
            "task": self.task,
            **self.scores,
        }
        self.output_folder.mkdir(parents=True, exist_ok=True)
        path = self.output_folder / f"{self.data_path.stem}_eval.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
        return path
