from pathlib import Path

import spacy
from spacy.tokens import DocBin

from spacylize.cleaner import DataCleaner


def test_cleaner_removes_selected_documents(tmp_path: Path):
    nlp = spacy.blank("en")
    texts = ["A red laptop.", "A red laptop.", "A blue phone.", "Bake the bread."]
    path = tmp_path / "train.spacy"
    DocBin(docs=[nlp.make_doc(text) for text in texts]).to_disk(path)

    cleaner = DataCleaner(path, {1, 3})
    assert cleaner.run() == path
    assert (cleaner.removed, cleaner.total) == (2, 4)

    kept = list(DocBin().from_disk(path).get_docs(nlp.vocab))
    assert [doc.text for doc in kept] == ["A red laptop.", "A blue phone."]
