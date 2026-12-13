"""Dataset cleaning module.

Removes selected documents from a SpaCy dataset, e.g. the ones flagged in the
validation report.
"""

from pathlib import Path

import spacy
from spacy.tokens import DocBin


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
            dataset_path: Path to the SpaCy dataset file (.spacy).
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
        vocab = spacy.blank("en").vocab
        docs = list(DocBin().from_disk(self.dataset_path).get_docs(vocab))
        kept = [doc for i, doc in enumerate(docs) if i not in self.remove]
        DocBin(docs=kept, store_user_data=True).to_disk(self.output_path)
        self.removed, self.total = len(docs) - len(kept), len(docs)
        return self.output_path
