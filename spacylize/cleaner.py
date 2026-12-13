"""Dataset cleaning module.

Removes selected documents from a SpaCy dataset, e.g. the ones flagged in the
validation report.
"""

from pathlib import Path

from spacylize.data import load_docs, save_docs


class DataCleaner:
    """Remove the given documents from a dataset.

    Attributes:
        removed: Number of removed documents, filled by :meth:`run`.
        total: Number of documents before cleaning, filled by :meth:`run`.
    """

    def __init__(
        self,
        dataset_path: Path | str,
        remove: set[int],
        output_path: Path | str | None = None,
    ) -> None:
        """Initialize the DataCleaner.

        Args:
            dataset_path: Path to the dataset file (.spacy or .txt).
            remove: Indices of the documents to remove, as shown in the report.
            output_path: Where to write the cleaned dataset. Overwrites the
                dataset if None.
        """
        self.dataset_path = Path(dataset_path)
        self.remove = remove
        self.output_path = Path(output_path or dataset_path)
        self.removed = 0
        self.total = 0

    def run(self) -> Path:
        """Write the cleaned dataset.

        Returns:
            Path: Path of the cleaned dataset.
        """
        docs = load_docs(self.dataset_path)
        kept = [doc for i, doc in enumerate(docs) if i not in self.remove]
        save_docs(kept, self.output_path)
        self.removed, self.total = len(docs) - len(kept), len(docs)
        return self.output_path
