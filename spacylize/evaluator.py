"""Model evaluation module.

Scores a trained spaCy pipeline on annotated data, overall and per label, and
points to the weak labels. Evaluated on a realistic reference set, this is where
the feedback loop decides what to improve.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import spacy
from spacy.scorer import Scorer
from spacy.tokens import Doc
from spacy.training import Example

from spacylize.analysis import detect_task
from spacylize.data import load_docs, top_category

# A label is weak if it has at least MIN_SUPPORT examples in the data and an F1
# at least WEAK_MARGIN below the overall F1. Fewer examples give unreliable scores.
MIN_SUPPORT = 10
WEAK_MARGIN = 0.1

# NER error types, counted per label
ERROR_TYPES = ("missed", "boundary", "wrong_label", "spurious")


class ModelEvaluator:
    """Evaluate a trained spaCy model on annotated data, e.g. a reference set.

    Attributes:
        task: The detected task, 'ner' or 'textcat', filled by :meth:`run`.
        scores: Overall and per-label precision, recall and F1, filled by
            :meth:`run`.
        support: Number of examples per label in the data, filled by :meth:`run`.
        errors: NER errors per label and type (see ``ERROR_TYPES``), filled by
            :meth:`run`; empty for textcat.
        weak_labels: Weak labels, weakest first (see ``MIN_SUPPORT`` and
            ``WEAK_MARGIN``), filled by :meth:`run`.
    """

    def __init__(self, model_path: Path, data_path: Path, output_folder: Path) -> None:
        """Initialize the ModelEvaluator.

        Args:
            model_path: Path to the trained model, e.g. ``model/model-best``.
            data_path: Annotated data to evaluate on (.spacy or .txt).
            output_folder: Folder for the report ``<data>_eval.json``.
        """
        self.model_path = model_path
        self.data_path = data_path
        self.output_folder = output_folder
        self.task = ""
        self.scores: dict = {}
        self.support: dict[str, int] = {}
        self.errors: dict[str, dict[str, int]] = {}
        self.weak_labels: list[str] = []

    def run(self) -> Path:
        """Evaluate the model and write the report.

        Returns:
            Path of the JSON report.
        """
        nlp = spacy.load(self.model_path)
        docs = load_docs(self.data_path, nlp)
        self.task = detect_task(docs)

        # The model's prediction on the plain text, the annotated doc is the reference
        predicted = nlp.pipe(doc.text for doc in docs)
        examples = [Example(pred, doc) for pred, doc in zip(predicted, docs)]
        self.scores = label_scores(Scorer(nlp).score(examples), self.task)
        if self.task == "ner":
            self.support = dict(Counter(e.label_ for doc in docs for e in doc.ents))
            self.errors = ner_errors(examples)
        else:
            self.support = dict(Counter(top_category(doc) for doc in docs if doc.cats))
        self.weak_labels = weak_labels(self.scores, self.support)

        report = {
            "model": str(self.model_path),
            "data": str(self.data_path),
            "docs": len(docs),
            "task": self.task,
            **self.scores,
            "support": self.support,
            "errors": self.errors,
            "weak_labels": self.weak_labels,
        }
        self.output_folder.mkdir(parents=True, exist_ok=True)
        path = self.output_folder / f"{self.data_path.stem}_eval.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
        return path


def label_scores(scores: dict, task: str) -> dict:
    """Overall and per-label precision, recall and F1 from spaCy's scores.

    Args:
        scores: Scores from ``nlp.evaluate`` or the ``performance`` of a
            trained model's meta.json.
        task: 'ner' or 'textcat'.

    Returns:
        ``{"overall": {"p", "r", "f"}, "labels": {label: {"p", "r", "f"}}}``.
    """
    if task == "ner":
        overall = {k: scores[f"ents_{k}"] for k in "prf"}
        per_label = scores["ents_per_type"]
    else:
        overall = {k: scores[f"cats_macro_{k}"] for k in "prf"}
        per_label = scores["cats_f_per_type"]
    return {"overall": overall, "labels": per_label}


def weak_labels(
    scores: dict,
    support: dict[str, int],
    min_support: int = MIN_SUPPORT,
    margin: float = WEAK_MARGIN,
) -> list[str]:
    """Labels clearly below the overall F1, weakest first.

    Args:
        scores: Scores as returned by :func:`label_scores`.
        support: Number of examples per label in the evaluated data.
        min_support: Labels with fewer examples are never weak (unreliable F1).
        margin: How far below the overall F1 a label must be.
    """
    overall = scores["overall"]["f"]
    labels = scores["labels"]
    return sorted(
        (
            label
            for label, s in labels.items()
            if support.get(label, 0) >= min_support and s["f"] <= overall - margin
        ),
        key=lambda label: labels[label]["f"],
    )


def ner_errors(examples: list[Example]) -> dict[str, dict[str, int]]:
    """Count NER errors per label and type.

    For each reference entity: ``missed`` (no overlapping prediction),
    ``boundary`` (an overlapping prediction with the same label but other
    boundaries) or ``wrong_label`` (an overlapping prediction with another
    label). Predictions that overlap no reference entity count as ``spurious``
    for the predicted label.

    Args:
        examples: Examples with the prediction and the reference doc.

    Returns:
        dict: ``{label: {error type: count}}`` for the labels with errors.
    """
    errors: dict[str, Counter] = defaultdict(Counter)
    for example in examples:
        predicted: Doc = example.predicted
        reference: Doc = example.reference
        pred = [(e.start_char, e.end_char, e.label_) for e in predicted.ents]
        gold = [(e.start_char, e.end_char, e.label_) for e in reference.ents]
        for start, end, label in gold:
            overlap = [p for p in pred if p[0] < end and start < p[1]]
            if not overlap:
                errors[label]["missed"] += 1
            elif (start, end, label) in overlap:
                continue
            elif any(p[2] == label for p in overlap):
                errors[label]["boundary"] += 1
            else:
                errors[label]["wrong_label"] += 1
        for start, end, label in pred:
            if not any(g[0] < end and start < g[1] for g in gold):
                errors[label]["spurious"] += 1
    return {label: dict(counts) for label, counts in errors.items()}
