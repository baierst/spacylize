"""Dataset validation module for SpaCy training data quality assurance.

This module provides functionality to validate SpaCy NER and text classification
datasets, generate quality reports with statistics, and create visualizations
of dataset characteristics.
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import spacy
from loguru import logger
from spacy.tokens import Doc, DocBin

from spacylize import analysis
from spacylize.dashboard import write_dashboard
from spacylize.prompt_config import load_structured_config


class DataValidator:
    """Validator for SpaCy datasets that generates quality reports and visualizations.

    Analyzes datasets to compute statistics about document lengths, entity/category
    distributions, and other quality metrics. Supports both NER and text classification
    tasks. Outputs both JSON reports and visualization plots.

    Attributes:
        dataset_path: Path to the SpaCy dataset file (.spacy).
        output_folder: Folder where reports will be saved.
        task: The SpaCy task type ('ner' or 'textcat').
        nlp: Blank SpaCy language model for processing.
        json_path: Path where JSON report will be saved.
        png_path: Path where visualization plots will be saved.
        html_path: Path where the HTML dashboard will be saved.
        issues: Issues per document index (see ``analysis.ISSUES``), only for
            documents with issues, filled by :meth:`run`.
    """

    def __init__(
        self,
        dataset_path: Path | str,
        output_folder: Path | str,
        prompt_config_path: Path | str | None = None,
    ) -> None:
        """Initialize the DataValidator.

        The task ('ner' or 'textcat') is detected from the annotations in the data.

        Args:
            dataset_path: Path to the SpaCy dataset file (.spacy) to validate.
            output_folder: Directory where validation reports will be saved.
            prompt_config_path: Optional prompt config. If given, the dataset labels
                are checked against the configured labels, and the document
                lengths against the configured length.

        Raises:
            ValueError: If the task cannot be detected.
        """
        self.dataset_path = Path(dataset_path)
        self.output_folder = Path(output_folder)
        self.nlp = spacy.blank("en")

        self.labels = None
        self.lengths = None
        if prompt_config_path is not None:
            config = load_structured_config(prompt_config_path)
            self.labels = config.labels
            length = config.length
            self.lengths = [length] if isinstance(length, str) else length

        self.task = analysis.detect_task(self._load_docs())
        logger.info(f"Detected task type: {self.task}")

        dataset_name = self.dataset_path.stem
        self.json_path = self.output_folder / f"{dataset_name}_report.json"
        self.png_path = self.output_folder / f"{dataset_name}_report.png"
        self.html_path = self.output_folder / f"{dataset_name}_report.html"
        self.issues: dict[int, list[str]] = {}
        self._validated = False

    def run(self) -> dict[str, Path]:
        """Run the validation process and generate reports.

        Analyzes the dataset using task-specific validation logic,
        computes statistics, and generates a JSON report, visualization plots
        and the HTML dashboard.

        Returns:
            dict: Path of each written report, under "json", "png" and "html".
        """
        docs = self._load_docs()

        if self.task == "ner":
            self._validate_ner(docs)
        else:
            self._validate_textcat(docs)
        self._validated = True
        return {"json": self.json_path, "png": self.png_path, "html": self.html_path}

    def documents_with_issues(self, issues: set[str] | None = None) -> set[int]:
        """Indices of the documents with any of the given issues, after :meth:`run`.

        The indices can be passed to ``DataCleaner`` to remove these documents.

        Args:
            issues: Issue names, see ``analysis.ISSUES``. All documents with any
                issue if None.

        Raises:
            RuntimeError: If :meth:`run` was not called yet.
            ValueError: If an issue name is unknown.
        """
        if not self._validated:
            raise RuntimeError("Call run() first: the issues are found by run().")
        if issues is None:
            return set(self.issues)
        unknown = set(issues) - set(analysis.ISSUES)
        if unknown:
            raise ValueError(
                f"Unknown issues: {', '.join(sorted(unknown))}. "
                f"Possible issues: {', '.join(analysis.ISSUES)}."
            )
        return {i for i, found in self.issues.items() if set(found) & set(issues)}

    def _validate_ner(self, docs: list[Doc]) -> None:
        """Validate NER dataset and generate reports.

        Args:
            docs: List of SpaCy Doc objects with NER annotations.
        """
        doc_lengths = []
        ents_per_doc = []
        entity_lengths = []
        entity_label_counts: dict[str, int] = {}

        total_tokens = 0
        total_entities = 0

        for doc in docs:
            doc_len = len(doc)
            num_ents = len(doc.ents)

            doc_lengths.append(doc_len)
            ents_per_doc.append(num_ents)

            total_tokens += doc_len
            total_entities += num_ents

            for ent in doc.ents:
                entity_lengths.append(len(ent))
                entity_label_counts[ent.label_] = (
                    entity_label_counts.get(ent.label_, 0) + 1
                )

        report = {
            "dataset": {
                "path": str(self.dataset_path),
                "num_documents": len(docs),
                "num_tokens": total_tokens,
                "num_entities": total_entities,
            },
            "documents": {
                "tokens_per_doc": self._summary(doc_lengths),
                "entities_per_doc": self._summary(ents_per_doc),
            },
            "entities": {
                "total": total_entities,
                "by_label": dict(sorted(entity_label_counts.items())),
                "entity_length_tokens": self._summary(entity_lengths),
            },
        }

        self._write_reports(
            docs,
            report,
            {
                "Tokens per Document": doc_lengths,
                "Entities per Document": ents_per_doc,
                "Entity Label Distribution": entity_label_counts,
            },
        )
        self._write_plots(
            doc_lengths,
            ents_per_doc,
            entity_label_counts,
            entity_lengths,
        )

    def _validate_textcat(self, docs: list[Doc]) -> None:
        """Validate text classification dataset and generate reports.

        Args:
            docs: List of SpaCy Doc objects with category annotations.
        """
        doc_lengths = []
        label_counts: dict[str, int] = {}

        for doc in docs:
            doc_lengths.append(len(doc))

            # Count positive labels (score > 0.5)
            for label, score in doc.cats.items():
                if score > 0.5:
                    label_counts[label] = label_counts.get(label, 0) + 1

        report = {
            "dataset": {
                "path": str(self.dataset_path),
                "num_documents": len(docs),
                "num_tokens": sum(doc_lengths),
            },
            "documents": {
                "tokens_per_doc": self._summary(doc_lengths),
            },
            "labels": {
                "total_unique": len(label_counts),
                "distribution": dict(sorted(label_counts.items())),
            },
        }

        self._write_reports(
            docs,
            report,
            {"Tokens per Document": doc_lengths, "Label Distribution": label_counts},
        )
        self._write_textcat_plots(doc_lengths, label_counts)

    def _load_docs(self) -> list[Doc]:
        """Load documents from the SpaCy binary dataset.

        Returns:
            list: List of SpaCy Doc objects from the dataset.
        """
        doc_bin = DocBin().from_disk(self.dataset_path)
        return list(doc_bin.get_docs(self.nlp.vocab))

    def _summary(self, values: list[int]) -> dict:
        """Compute summary statistics for a list of values.

        Args:
            values: List of numeric values.

        Returns:
            dict: Dictionary with 'min', 'max', and 'mean' keys.
        """
        if not values:
            return {"min": 0, "max": 0, "mean": 0}

        return {
            "min": min(values),
            "max": max(values),
            "mean": round(statistics.mean(values), 2),
        }

    def _write_reports(
        self, docs: list[Doc], report: dict, distributions: dict
    ) -> None:
        """Add quality checks to the report, then write the JSON report and the dashboard.

        Args:
            docs: List of SpaCy Doc objects.
            report: Dictionary containing validation statistics.
            distributions: Charts for the dashboard, as title -> list (histogram)
                or dict (bar chart).
        """
        report["quality"] = {
            "diversity": analysis.diversity(docs),
            "labels": analysis.label_quality(docs, self.task),
        }
        if self.labels is not None:
            report["quality"]["label_check"] = analysis.check_labels(
                docs, self.task, self.labels
            )
        if self.lengths is not None:
            length_check = analysis.check_length(docs, self.lengths)
            report["quality"]["length_check"] = length_check
            if length_check["not_understood"]:
                logger.warning(
                    "Length not checked, cannot read: "
                    f"{', '.join(length_check['not_understood'])}. "
                    'Use e.g. "2-3 sentences", "1 paragraph" or "20-40 words".'
                )
        self.issues = analysis.find_issues(docs, self.task, self.labels, self.lengths)
        report["issues"] = self.issues

        self._write_json(report)
        write_dashboard(report, distributions, docs, self.html_path)

    def _write_json(self, report: dict) -> None:
        """Write the validation report to a JSON file.

        Args:
            report: Dictionary containing validation statistics.
        """
        self.output_folder.mkdir(parents=True, exist_ok=True)
        with self.json_path.open("w", encoding="utf8") as f:
            json.dump(report, f, indent=2)

    def _write_plots(
        self,
        doc_lengths: list[int],
        ents_per_doc: list[int],
        entity_label_counts: dict[str, int],
        entity_lengths: list[int],
    ) -> None:
        """Generate and save visualization plots for the dataset.

        Args:
            doc_lengths: List of document lengths in tokens.
            ents_per_doc: List of entity counts per document.
            entity_label_counts: Dictionary mapping entity labels to counts.
            entity_lengths: List of entity lengths in tokens.
        """
        self.output_folder.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("NER Dataset Validation Report", fontsize=16)

        # Tokens per document
        axes[0, 0].hist(doc_lengths, bins=30)
        axes[0, 0].set_title("Tokens per Document")
        axes[0, 0].set_xlabel("Tokens")
        axes[0, 0].set_ylabel("Documents")

        # Entities per document
        axes[0, 1].hist(ents_per_doc, bins=30)
        axes[0, 1].set_title("Entities per Document")
        axes[0, 1].set_xlabel("Entities")
        axes[0, 1].set_ylabel("Documents")

        # Entity label distribution
        labels = list(entity_label_counts.keys())
        counts = list(entity_label_counts.values())

        axes[1, 0].bar(labels, counts)
        axes[1, 0].set_title("Entity Label Distribution")
        axes[1, 0].set_xlabel("Entity Label")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].tick_params(axis="x", rotation=45)

        # Entity length distribution
        bins = list(range(1, max(entity_lengths) + 2)) if entity_lengths else [1]

        axes[1, 1].hist(entity_lengths, bins=bins)
        axes[1, 1].set_title("Entity Length (Tokens)")
        axes[1, 1].set_xlabel("Tokens")
        axes[1, 1].set_ylabel("Entities")

        plt.tight_layout(rect=(0, 0, 1, 0.95))
        plt.savefig(self.png_path)
        plt.close(fig)

    def _write_textcat_plots(
        self, doc_lengths: list[int], label_counts: dict[str, int]
    ) -> None:
        """Generate and save visualization plots for text classification dataset.

        Args:
            doc_lengths: List of document lengths in tokens.
            label_counts: Dictionary mapping category labels to counts.
        """
        self.output_folder.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Text Classification Dataset Validation", fontsize=16)

        # Tokens per document
        axes[0].hist(doc_lengths, bins=30, color="skyblue", edgecolor="black")
        axes[0].set_title("Tokens per Document")
        axes[0].set_xlabel("Tokens")
        axes[0].set_ylabel("Count")

        # Label distribution
        if label_counts:
            labels = list(label_counts.keys())
            counts = list(label_counts.values())
            axes[1].bar(labels, counts, color="lightcoral", edgecolor="black")
            axes[1].set_title("Label Distribution")
            axes[1].set_xlabel("Category")
            axes[1].set_ylabel("Count")
            axes[1].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        plt.savefig(self.png_path)
        plt.close(fig)
