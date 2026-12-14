import json
from pathlib import Path

import pytest
import spacy
from spacy.tokens import DocBin

from spacylize.validator import DataValidator


def create_dummy_docbin(tmp_path: Path, n_docs=5):
    """Create a dummy .spacy dataset with NER annotations for testing."""
    nlp = spacy.blank("en")
    doc_bin = DocBin()
    for i in range(n_docs):
        text = f"Document {i} with entity TEST{i}"
        doc = nlp.make_doc(text)

        # Find character indices of "TEST{i}"
        start = text.find(f"TEST{i}")
        end = start + len(f"TEST{i}")

        span = doc.char_span(start, end, label="TEST")
        if span is not None:
            doc.ents = (span,)
        else:
            doc.ents = ()  # fallback if alignment fails

        doc_bin.add(doc)

    file_path = tmp_path / "dummy.spacy"
    doc_bin.to_disk(file_path)
    return file_path


def test_validator_creates_reports(tmp_path: Path):
    dataset_path = create_dummy_docbin(tmp_path)
    output_folder = tmp_path / "reports"

    validator = DataValidator(dataset_path=dataset_path, output_folder=output_folder)
    paths = validator.run()

    # Check files exist
    dataset_name = dataset_path.stem
    json_file = output_folder / f"{dataset_name}_report.json"
    png_file = output_folder / f"{dataset_name}_report.png"
    html_file = output_folder / f"{dataset_name}_report.html"
    assert paths == {"json": json_file, "png": png_file, "html": html_file}

    assert json_file.exists(), "JSON report was not created"
    assert png_file.exists(), "PNG report was not created"

    # Check JSON structure
    with json_file.open() as f:
        report = json.load(f)

    assert "dataset" in report
    assert "documents" in report
    assert "entities" in report
    assert report["dataset"]["num_documents"] == 5
    assert report["entities"]["by_label"]["TEST"] == 5


def test_validator_handles_empty_dataset(tmp_path: Path):
    # Create an empty DocBin
    doc_bin = DocBin()
    empty_file = tmp_path / "empty.spacy"
    doc_bin.to_disk(empty_file)

    output_folder = tmp_path / "reports"

    # Empty dataset should raise ValueError since task cannot be auto-detected
    with pytest.raises(ValueError, match="Dataset is empty, cannot detect task type"):
        DataValidator(dataset_path=empty_file, output_folder=output_folder)


def create_textcat_docbin(tmp_path: Path, texts):
    """Create a .spacy dataset with one positive category per document."""
    nlp = spacy.blank("en")
    doc_bin = DocBin()
    for i, text in enumerate(texts):
        doc = nlp.make_doc(text)
        doc.cats = {"A": float(i % 2 == 0), "B": float(i % 2 == 1)}
        doc_bin.add(doc)

    file_path = tmp_path / "textcat.spacy"
    doc_bin.to_disk(file_path)
    return file_path


def test_validator_writes_dashboard_and_quality(tmp_path: Path):
    dataset_path = create_dummy_docbin(tmp_path, n_docs=12)
    output_folder = tmp_path / "reports"

    DataValidator(dataset_path=dataset_path, output_folder=output_folder).run()

    html = (output_folder / "dummy_report.html").read_text()
    # The clean command writes clean.spacy next to the dataset
    assert json.dumps(str(tmp_path / "clean.spacy")) in html
    report = json.loads((output_folder / "dummy_report.json").read_text())
    assert {"diversity", "labels"} <= report["quality"].keys()
    assert "issues" in report


def test_validator_textcat_dashboard_escapes_html(tmp_path: Path):
    texts = [f"Product description number {i}." for i in range(10)]
    texts.append("<script>alert('x')</script> injected text")
    dataset_path = create_textcat_docbin(tmp_path, texts)
    output_folder = tmp_path / "reports"

    DataValidator(dataset_path=dataset_path, output_folder=output_folder).run()

    html = (output_folder / "textcat_report.html").read_text()
    assert "<script>alert" not in html
    report = json.loads((output_folder / "textcat_report.json").read_text())
    assert report["quality"]["labels"] == {"no_category": 0, "multiple_categories": 0}


def test_documents_with_selects_documents_by_issue(tmp_path: Path):
    texts = [
        "A fast laptop.",
        "A fast laptop!",  # duplicate of the first
        "Fresh [bread](FOOD) daily.",  # leftover markup
        "A warm coat.",
    ]
    validator = DataValidator(create_textcat_docbin(tmp_path, texts), tmp_path)
    with pytest.raises(RuntimeError, match="Call run"):
        validator.documents_with_issues()
    validator.run()

    assert validator.issues == {1: ["duplicate"], 2: ["leftover markup"]}
    assert validator.documents_with_issues({"duplicate"}) == {1}
    assert validator.documents_with_issues({"duplicate", "leftover markup"}) == {1, 2}
    assert validator.documents_with_issues({"off-topic"}) == set()
    assert validator.documents_with_issues() == {1, 2}

    with pytest.raises(ValueError, match="Unknown issues: offtopic"):
        validator.documents_with_issues({"offtopic"})


def test_validator_checks_length_from_prompt_config(tmp_path: Path):
    config = tmp_path / "prompt.yaml"
    config.write_text(
        """task: textcat
categories:
  - {name: A, description: first}
  - {name: B, description: second}
domain: products
tone: neutral
length: 1 sentence
"""
    )
    texts = ["A fast laptop.", "A warm coat. It is red. It is long."]
    validator = DataValidator(
        create_textcat_docbin(tmp_path, texts), tmp_path, prompt_config_path=config
    )
    validator.run()

    assert validator.documents_with_issues({"too long"}) == {1}
    report = json.loads(validator.json_path.read_text())
    assert report["quality"]["length_check"]["too_long"] == [1]
